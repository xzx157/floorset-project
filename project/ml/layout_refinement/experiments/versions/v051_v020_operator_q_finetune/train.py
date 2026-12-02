"""Fine-tune the selected v048 operator-Q policy on v020 training starts."""

import argparse
from dataclasses import asdict
import json
import time
from pathlib import Path

import numpy as np
import torch

from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.runtime import load_reference_model
from ..v048_operator_q.moves import warmup
from ..v048_operator_q.policy import OperatorPolicy
from ..v048_operator_q.search import OPERATORS, OperatorConfig
from ..v048_operator_q.train import collect
from ..v049_axis_slack_q.cases import (
    DATA_ROOT,
    PROJECT,
    REFERENCE_MODEL,
    SCALES,
    V020Cases,
)


VERSIONS = Path(__file__).resolve().parent.parent
DEFAULT_PARENT = VERSIONS / "v048_operator_q/checkpoints/operator_q_20261125/model.pt"


def fine_tune(parent, batch, *, iterations, epochs, gamma, rate, seed):
    """Continue the parent network without reusing its optimizer state."""
    features, actions, reward, next_features, eligible = (
        torch.from_numpy(array) for array in batch
    )
    reward = reward.float()
    model = OperatorPolicy.load(parent)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    torch.manual_seed(seed)

    equation_target = reward
    logs = []
    for iteration in range(iterations):
        if iteration:
            with torch.no_grad():
                continuation = model(next_features).masked_fill(~eligible, -torch.inf).amax(dim=1)
                continuation = torch.where(
                    eligible.any(dim=1), continuation.clamp_min(0.), torch.zeros_like(continuation)
                )
                equation_target = reward + gamma * continuation

        model.train()
        losses = []
        for _ in range(epochs):
            for indices in torch.randperm(len(features)).split(256):
                output = model(features[indices]).gather(1, actions[indices, None])[:, 0]
                loss = torch.nn.functional.smooth_l1_loss(output, equation_target[indices], beta=.5)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            prediction = model(features).gather(1, actions[:, None])[:, 0]
            logs.append({
                "iteration": iteration + 1,
                "target_mean": float(equation_target.mean()),
                "fit_mae": float((prediction - equation_target).abs().mean()),
                "mean_batch_loss": float(np.mean(losses)),
            })
    return model.eval(), logs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026112508)
    parser.add_argument("--calls", type=int, default=OperatorConfig.calls)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=.8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    output = args.output.resolve()
    if (min(args.per_scale, args.calls, args.iterations, args.epochs) < 1
            or not 0 <= args.gamma < 1
            or args.learning_rate <= 0
            or not np.isfinite(args.learning_rate)
            or output.exists()
            or not output.is_relative_to(PROJECT)):
        parser.error("choose positive counts, finite values, and a new output inside project/")
    if not args.parent.is_file():
        parser.error(f"missing parent operator-Q checkpoint: {args.parent}")

    torch.set_num_threads(2)
    warmup()
    config = OperatorConfig(calls=args.calls)
    cases = V020Cases(args.data, "training", args.scales, args.per_scale, args.seed)
    reference = load_reference_model(args.reference_model)
    started = time.perf_counter()
    batch, records = collect(cases, reference, config, args.seed)
    collect_seconds = time.perf_counter() - started
    model, fit_trace = fine_tune(
        args.parent,
        batch,
        iterations=args.iterations,
        epochs=args.epochs,
        gamma=args.gamma,
        rate=args.learning_rate,
        seed=args.seed,
    )
    output.mkdir(parents=True)
    np.savez_compressed(
        output / "transitions.npz",
        features=batch[0],
        actions=batch[1],
        rewards=batch[2],
        next_features=batch[3],
        next_mask=batch[4],
    )

    source = dict(
        cases.source,
        parent_sha256=sha256(args.parent),
        reference_sha256=sha256(args.reference_model),
        reward="input_proxy",
    )
    metadata = dict(
        source=source,
        config=asdict(config),
        seed=args.seed,
        cases=len(records),
        transitions=len(batch[0]),
        iterations=args.iterations,
        epochs=args.epochs,
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        replay_sha256=sha256(output / "transitions.npz"),
    )
    model.save(output / "model.pt", dict(metadata, fit_trace=fit_trace))
    report = dict(
        metadata,
        collect_seconds=collect_seconds,
        fit_seconds=time.perf_counter() - started - collect_seconds,
        cases=records,
        positive_rate=float((batch[2] > 0.).mean()),
        negative_rate=float((batch[2] < 0.).mean()),
        by_operator={
            name: {
                "transitions": int((batch[1] == action).sum()),
                "positive": int(((batch[1] == action) & (batch[2] > 0.)).sum()),
                "negative": int(((batch[1] == action) & (batch[2] < 0.)).sum()),
            }
            for action, name in enumerate(OPERATORS)
        },
        fit=fit_trace,
        model_sha256=sha256(output / "model.pt"),
    )
    save_json(output / "summary.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}), flush=True)


if __name__ == "__main__":
    main()
