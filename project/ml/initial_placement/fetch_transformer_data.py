"""Stream original FloorSet shards into a reproducible, scale-stratified subset."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import time

import requests
import torch

REVISION = "7dc7c1bec07bcae583a274f5ed95e5be399cb8db"
URL = f"https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/{REVISION}/LiteTensorData_v2.tar.gz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-per-scale", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/transformer")
    parser.add_argument("--mirror", action='store_true', help='Use the HF mirror with the same pinned dataset revision')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    records = json.loads(manifest_path.read_text())['shards'] if manifest_path.exists() else []
    for record in records:
        path = args.output / record['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f"Existing shard is missing or changed: {path}")
    members = {entry['member'] for entry in records}
    counts = {n: sum(entry['blocks'] == n for entry in records) for n in range(21, 121)}
    if all(count >= args.shards_per_scale for count in counts.values()):
        print(f"Verified {len(records)} original shards across all 100 scales", flush=True)
        return
    started = time.time()
    download_url = URL.replace('huggingface.co', 'hf-mirror.com') if args.mirror else URL
    for attempt in range(5):
        try:
            with requests.get(download_url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
                    for member in archive:
                        if not member.isfile() or not member.name.endswith('.th') or member.name in members:
                            continue
                        raw = archive.extractfile(member).read()
                        shard = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                        sizes = (shard[0][:, :, 0] > 0).sum(dim=1)
                        if not (sizes == sizes[0]).all():
                            raise ValueError(f"Mixed-size shard: {member.name}")
                        n = int(sizes[0])
                        if n not in counts or counts[n] >= args.shards_per_scale:
                            continue
                        relative = Path(member.name).relative_to('floorset_lite')
                        if '..' in relative.parts:
                            raise ValueError("Unsafe archive member")
                        path = args.output / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = path.with_suffix('.partial')
                        temporary.write_bytes(raw)
                        temporary.replace(path)
                        records.append(dict(member=member.name, path=relative.as_posix(), blocks=n,
                                            samples=len(sizes), sha256=hashlib.sha256(raw).hexdigest()))
                        members.add(member.name)
                        counts[n] += 1
                        manifest = dict(revision=REVISION, url=URL, download_url=download_url, shards=records,
                                        shards_per_scale=args.shards_per_scale, complete=all(
                                            count >= args.shards_per_scale for count in counts.values()))
                        pending = manifest_path.with_suffix('.partial')
                        pending.write_text(json.dumps(manifest, indent=2) + '\n')
                        pending.replace(manifest_path)
                        print(json.dumps(dict(shards=len(records), scales=sum(c > 0 for c in counts.values()),
                                              samples=sum(r['samples'] for r in records),
                                              elapsed_seconds=round(time.time()-started))), flush=True)
                        if manifest['complete']:
                            return
            raise RuntimeError(f"Archive exhausted before requested coverage: {counts}")
        except (requests.RequestException, OSError, EOFError) as error:
            print(f"Download attempt {attempt+1} interrupted: {error}", flush=True)
            time.sleep(5)
    raise RuntimeError("Download did not finish after five attempts")


if __name__ == '__main__':
    main()
