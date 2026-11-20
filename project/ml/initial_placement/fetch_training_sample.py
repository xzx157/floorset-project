"""Fetch one verified, unmodified shard of the official FloorSet-Lite v2 archive."""

import hashlib
from pathlib import Path
import tarfile

import requests

REVISION = "7dc7c1bec07bcae583a274f5ed95e5be399cb8db"
URL = f"https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/{REVISION}/LiteTensorData_v2.tar.gz"
MEMBER = "floorset_lite/worker_26/layouts_5488.th"
SHA256 = "c88462441d827fa93ddddd7667b807bf6bb99168eb2ad714e216faad332388fe"
SHARD = Path(__file__).resolve().parent / "data/worker_26/layouts_5488.th"


def fetch():
    if SHARD.is_file():
        if hashlib.sha256(SHARD.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Unexpected hash for {SHARD}")
        return SHARD
    with requests.get(URL, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                if member.name == MEMBER and member.isfile():
                    with archive.extractfile(member) as source:
                        data = source.read()
                    break
            else:
                raise FileNotFoundError(MEMBER)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected hash for {MEMBER}")
    SHARD.parent.mkdir(parents=True, exist_ok=True)
    with SHARD.open("xb") as target:
        target.write(data)
    return SHARD


if __name__ == "__main__":
    print(fetch())
