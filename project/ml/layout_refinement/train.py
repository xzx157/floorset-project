"""Train the CPU move scorer from precomputed candidate features and gains."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn.functional import smooth_l1_loss
from torch.utils.data import DataLoader, TensorDataset

from model import FEATURE_NAMES, MoveScorer

CHECKPOINT = Path(__file__).resolve().parent / "checkpoints/model.pt"


def load_examples(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("feature_names must match model.FEATURE_NAMES in order")
    features, gains = payload.get("features"), payload.get("gains")
    if not isinstance(features, torch.Tensor) or not isinstance(gains, torch.Tensor):
        raise ValueError("features and gains must be tensors")
    if (features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES)
            or gains.shape != (len(features),) or len(features) == 0):
        raise ValueError("Expected nonempty features [rows, feature_count] and gains [rows]")
    features, gains = features.float(), gains.float()
    if not torch.isfinite(features).all() or not torch.isfinite(gains).all():
        raise ValueError("features and gains must be finite")
    return features, gains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared candidate records (.pt)")
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--check-data", action="store_true",
                        help="Validate input and run a forward check without training or saving")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("--epochs, --batch-size, and --threads must be positive")
    try:
        features, gains = load_examples(args.data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = MoveScorer()
    if args.check_data:
        with torch.inference_mode():
            predictions = model(features[:args.batch_size])
        if not torch.isfinite(predictions).all():
            raise ValueError("Non-finite prediction in forward check")
        print(f"Input and forward check passed: {len(features)} candidate rows")
        return

    if args.output.exists():
        parser.error("Output already exists. Select a new --output path.")
    batches = DataLoader(TensorDataset(features, gains), batch_size=args.batch_size,
                         shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    for epoch in range(args.epochs):
        total = 0.0
        for batch, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = smooth_l1_loss(model(batch), target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(features))
        print(f"Epoch {epoch + 1}/{args.epochs}: {losses[-1]:.6f}")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "feature_names": list(FEATURE_NAMES),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "seed": args.seed,
        "rows": len(features),
        "epoch_losses": losses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(checkpoint, stream)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
