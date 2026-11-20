"""Train the selected graph optimizer on a small CPU-only smoke dataset."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.functional import smooth_l1_loss

from fetch_training_sample import MEMBER, REVISION, SHARD

STAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = STAGE_ROOT.parents[2]
VERSIONS = STAGE_ROOT / "experiments/versions"
sys.path.insert(0, str(REPO_ROOT))


def prepare_sample(shard, index, encode):
    # Same seven stored fields and tensor layout as FloorplanDatasetLite.
    block_data = shard[0][index]
    valid = block_data[:, 0] != -1
    areas, flags = block_data[valid, 0], block_data[valid, 1:]
    xywh = shard[5][index][valid][:, [2, 3, 0, 1]]
    anchored = flags[:, 1] > 0
    rigid = (flags[:, 0] > 0) | anchored
    known = torch.full_like(xywh, -1.0)
    known[anchored, :2] = xywh[anchored, :2]
    known[rigid, 2:] = xywh[rigid, 2:]
    features, adjacency, scale = encode(
        areas, shard[1][index], shard[2][index], shard[3][index], flags, known)
    target_centers = (xywh[:, :2] + xywh[:, 2:] / 2) / scale
    return features, adjacency, target_centers, ~anchored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v001_graph")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--output", type=Path, help="Save a separate checkpoint for a reproduction run")
    args = parser.parse_args()
    if min(args.samples, args.epochs, args.threads) < 1:
        parser.error("--samples, --epochs and --threads must be positive")
    version = (VERSIONS / args.version).resolve()
    if version.parent != VERSIONS or not (version / "DESIGN.md").is_file():
        parser.error("--version must name a version directory with DESIGN.md")
    package = f"project.ml.initial_placement.experiments.versions.{version.name}"
    graph_inputs = import_module(".input", package).graph_inputs
    center_model = import_module(".model", package).CenterModel
    output = args.output or version / "checkpoints/model.pt"
    summary_path = output.with_suffix(".training.json")
    if output.exists() or summary_path.exists():
        parser.error("Output already exists. Use --output for a repeat or create a new version.")
    if not SHARD.is_file():
        parser.error("Training shard missing. Run fetch_training_sample.py in the same directory first.")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    shard = torch.load(SHARD, map_location="cpu", weights_only=True)
    if args.samples > len(shard[0]):
        parser.error(f"The downloaded shard contains {len(shard[0])} layouts")
    samples = [prepare_sample(shard, i, graph_inputs)
               for i in range(args.samples)]
    if not all(movable.any() for _, _, _, movable in samples):
        raise ValueError("Every training layout must have a movable module")

    model = center_model()
    update = torch.optim.Adam(model.parameters(), lr=0.003)
    epoch_losses = []
    for epoch in range(args.epochs):
        total = 0.0
        for index in torch.randperm(len(samples)).tolist():
            features, adjacency, target, movable = samples[index]
            update.zero_grad(set_to_none=True)
            loss = smooth_l1_loss(model(features, adjacency)[movable], target[movable])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            update.step()
            total += loss.item()
        epoch_losses.append(total / len(samples))
        print(f"Epoch {epoch + 1}/{args.epochs}: {epoch_losses[-1]:.6f}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as checkpoint:
        torch.save(model.state_dict(), checkpoint)
    summary = {
        "source_revision": REVISION, "source_member": MEMBER,
        "shard_sha256": hashlib.sha256(SHARD.read_bytes()).hexdigest(),
        "sample_indices": list(range(args.samples)),
        "block_counts": sorted({len(features) for features, *_ in samples}),
        "device": "cpu", "torch": str(torch.__version__),
        "seed": args.seed, "threads": args.threads, "epochs": args.epochs,
        "updates": args.epochs * len(samples), "learning_rate": 0.003,
        "epoch_train_mean_smooth_l1": epoch_losses,
        "elapsed_seconds": time.perf_counter() - start,
        "source_sha256": {filename: hashlib.sha256((version / filename).read_bytes()).hexdigest()
                          for filename in ("input.py", "model.py")},
        "checkpoint_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    with summary_path.open("x", encoding="utf-8") as report:
        json.dump(summary, report, indent=2)
        report.write("\n")
    print(f"Saved {output} and {summary_path}")


if __name__ == "__main__":
    main()
