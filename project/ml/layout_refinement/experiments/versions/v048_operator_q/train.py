"""Collect all available operator transitions on audited training shards and fit Q."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from project.scripts.experiment_store import save_json, sha256

from ..v020_reference_graph_ppo.runtime import load_reference_model
from .cases import DATA_ROOT, PROJECT, REFERENCE_MODEL, SCALES, InternalCases
from .moves import warmup
from .policy import OperatorPolicy
from .rewards import relabel
from .search import OPERATORS, OperatorConfig, OperatorRefiner, control_action


def collect(cases, reference, config, seed):
    refiner = OperatorRefiner(reference)
    rng = np.random.default_rng(seed)
    examples, reports = [], []
    for case in cases:
        started = time.perf_counter()
        search, base, state, lp_calls = refiner.prepare(
            case.problem, case.initial, config, started + config.max_seconds, seed
        )
        before = len(examples)
        trials = 0
        while state.step < config.calls:
            observation = search.observe(state)
            if not observation.mask.any():
                break
            choices, rewards = {}, {}
            for action in np.flatnonzero(observation.mask):
                next_state, gain, used, _ = search.transition(state, observation, action)
                after = search.observe(next_state)
                valid = after.mask & (next_state.step < config.calls)
                examples.append((observation.features, action, gain, after.features, valid))
                choices[action], rewards[action] = next_state, gain
                trials += used
            draw = rng.random()
            if draw < .50:
                action = max(choices, key=rewards.get)
            elif draw < .75:
                action = control_action("adaptive", state, observation, config)
            else:
                action = rng.choice(list(choices))
            state = choices[action]
        record = dict(group=case.group, blocks=case.blocks, transitions=len(examples) - before,
                      states=state.step, lp_calls=lp_calls, trials=trials,
                      energy_gain=base.energy - state.energy, seconds=time.perf_counter() - started)
        reports.append(record)
        print(json.dumps(record), flush=True)
    if not examples:
        raise ValueError("no training transitions collected")
    return tuple(np.stack(column) for column in zip(*examples)), reports


def fit(batch, iterations, epochs, gamma, seed):
    x, actions, reward, x_next, eligible = map(torch.from_numpy, batch)
    reward = reward.float()
    torch.manual_seed(seed)
    model = OperatorPolicy()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    logs = []
    equation_target = reward
    one_step = None
    for iteration in range(iterations):
        if iteration:
            with torch.no_grad():
                # A frozen Bellman target for the entire fitted-Q sweep.
                continuation = model(x_next).masked_fill(~eligible, -torch.inf).amax(dim=1)
                continuation = torch.where(eligible.any(dim=1), continuation.clamp_min(0.), 0.)
                equation_target = reward + gamma * continuation
        for _ in range(epochs):
            for indices in torch.randperm(len(x)).split(256):
                output = model(x[indices]).gather(1, actions[indices, None])[:, 0]
                loss = smooth_l1_loss(output, equation_target[indices], beta=.5)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        if iteration == 0:
            one_step = OperatorPolicy()
            one_step.load_state_dict(model.state_dict())
        with torch.no_grad():
            prediction = model(x).gather(1, actions[:, None])[:, 0]
            logs.append({
                "iteration": iteration + 1,
                "target_mean": float(equation_target.mean()),
                "fit_mae": float((prediction - equation_target).abs().mean()),
            })
    return model.eval(), one_step.eval(), logs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--scales", type=int, nargs="+", default=SCALES)
    parser.add_argument("--per-scale", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026112501)
    parser.add_argument("--calls", type=int, default=OperatorConfig.calls)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--gamma", type=float, default=.8)
    parser.add_argument("--replay", type=Path,
                        help="Relabel a prior training replay with its true R=1 reference metrics")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.per_scale, args.calls, args.iterations, args.epochs) < 1 or not 0 <= args.gamma < 1:
        parser.error("invalid training counts or discount")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new output directory inside project/")
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    config = OperatorConfig(calls=args.calls)
    reference = load_reference_model(args.reference_model)
    started = time.perf_counter()
    if args.replay is None:
        warmup()
        train = InternalCases(args.data, "training", args.scales, args.per_scale, args.seed)
        source = dict(train.source, reference_sha256=sha256(args.reference_model), reward="input_proxy")
        batch, records = collect(train, reference, config, args.seed)
    else:
        batch, original = relabel(args.replay, args.data, args.reference_model, reference)
        config = OperatorConfig(**original["config"])
        records = original["cases"]
        source = dict(original["source"], reward="training_reference_r1",
                      original_replay_sha256=sha256(args.replay / "transitions.npz"))
    collect_seconds = time.perf_counter() - started
    report = dict(source=source, config=asdict(config), seed=args.seed, iterations=args.iterations,
                  epochs=args.epochs, gamma=args.gamma, examples=len(batch[0]), cases=records,
                  collect_seconds=collect_seconds)
    np.savez_compressed(output / "transitions.npz", features=batch[0], actions=batch[1],
                        rewards=batch[2], next_features=batch[3], next_mask=batch[4])
    model, myopic, losses = fit(batch, args.iterations, args.epochs, args.gamma, args.seed)
    metadata = dict(source=source, config=asdict(config), seed=args.seed,
                    cases=len(records), transitions=len(batch[0]),
                    replay_sha256=sha256(output / "transitions.npz"))
    model.save(output / "model.pt", dict(metadata, iterations=args.iterations, gamma=args.gamma))
    myopic.save(output / "myopic.pt", dict(metadata, iterations=1, gamma=0.))
    report.update(
        fit_seconds=time.perf_counter() - started - collect_seconds,
        models={name: sha256(output / name) for name in ("model.pt", "myopic.pt")},
        losses=losses,
        positive_rate=float((batch[2] > 0.).mean()),
        negative_rate=float((batch[2] < 0.).mean()),
        by_operator={
            name: dict(transitions=int((batch[1] == action).sum()),
                       positive=int(((batch[1] == action) & (batch[2] > 0)).sum()))
            for action, name in enumerate(OPERATORS)
        },
    )
    save_json(output / "summary.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}), flush=True)


if __name__ == "__main__":
    main()
