"""Expand HyperGCN PPO training and fine-tune from a frozen parent policy."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.objective import (
    CalibratedObjective,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.cases import (
    DATA_ROOT,
    DEFAULT_PERTURB_STEPS,
    PROJECT,
    REFERENCE_MODEL,
    ReferenceGraphCases,
)
from project.ml.layout_refinement.experiments.versions.v020_reference_graph_ppo.runtime import (
    load_reference_model,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    action_blocks,
)
from project.scripts.experiment_store import sha256

from .hypergraph import HyperGraph, HypergraphPolicy
from .search import ACTION_FEATURES, _menu_features, _state_context


def _new_environment(case, model_reference, seed):
    return RelationalEnvironment(
        case.problem,
        case.initial.layout,
        2.0,
        model_reference,
        None,
        case.initial.topology,
        objective=CalibratedObjective(case.problem, model_reference),
        global_limit=12,
        global_every=3,
        random_global=4,
        feature_period=8,
    )


def _collect_episode(
    case,
    reference_model,
    policy,
    *,
    seed,
    steps,
    candidate_pool,
    guided_swaps,
    raw_window,
    sample,
):
    env = _new_environment(case, reference_model, seed)
    graph = HyperGraph.from_problem(case.problem)
    current = env.root
    root_raw = float(current.raw_cost)
    best_raw = root_raw
    rng = np.random.default_rng(seed)
    records = []
    with torch.no_grad():
        for step in range(steps):
            candidates, actions = env.candidates(
                current,
                candidate_pool,
                guided_swaps,
                16384,
                4096,
                rng,
                lambda: False,
            )
            if not candidates:
                break
            features = _menu_features(
                current,
                candidates,
                root_raw,
                best_raw,
                step,
                steps,
            )
            order = np.argsort(
                [node.raw_cost for node in candidates],
                kind="stable",
            )[: min(raw_window, len(candidates))]
            candidates = [candidates[int(index)] for index in order]
            actions = [actions[int(index)] for index in order]
            features = features[order]
            blocks = [action_blocks(current.topology, action) for action in actions]
            context = _state_context(
                current.raw_cost,
                root_raw,
                best_raw,
                step,
                steps,
                len(candidates),
                candidate_pool,
            )
            chosen, logp, entropy, value = policy.act(
                graph,
                current.raw,
                [node.raw for node in candidates],
                features,
                [pair[0] for pair in blocks],
                [pair[1] for pair in blocks],
                context,
                sample=sample,
            )
            candidate = candidates[chosen]
            reward = float(
                np.clip(
                    100. * np.log(
                        max(float(current.raw_cost), 1e-12)
                        / max(float(candidate.raw_cost), 1e-12)
                    ),
                    -10.,
                    10.,
                )
            )
            records.append(
                dict(
                    parent=current,
                    candidates=candidates,
                    graph=graph,
                    features=features,
                    blocks=blocks,
                    context=context,
                    chosen=chosen,
                    reward=reward,
                    logp=float(logp),
                    entropy=float(entropy),
                    value=float(value),
                )
            )
            current = candidate
            best_raw = min(best_raw, float(current.raw_cost))
    return records, dict(
        root_raw=root_raw,
        final_raw=float(current.raw_cost),
        best_raw=float(best_raw),
        fast_scores=int(env.counts["fast_scores"]),
        steps=len(records),
    )


def _returns(records, discount):
    values, running = [], 0.
    for record in reversed(records):
        running = float(record["reward"]) + discount * running
        values.append(running)
    values.reverse()
    return np.asarray(values, dtype=np.float64)


def _update(policy, optimizer, episodes, *, discount, entropy_weight):
    rows = []
    for records in episodes:
        returns = _returns(records, discount)
        for record, target in zip(records, returns):
            record["return"] = float(target)
            rows.append(record)
    if not rows:
        return None
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    baselines = np.asarray([row["value"] for row in rows], dtype=np.float64)
    advantage = returns - baselines
    scale = float(advantage.std()) or 1.
    advantage = np.clip(advantage / scale, -10., 10.)
    actor_losses, critic_losses, entropies = [], [], []
    policy.train()
    for row, adv, target in zip(rows, advantage, returns):
        graph = row["graph"]
        candidates = row["candidates"]
        logits = policy.score_actions(
            graph,
            row["parent"].raw,
            [node.raw for node in candidates],
            row["features"],
            [pair[0] for pair in row["blocks"]],
            [pair[1] for pair in row["blocks"]],
            row["context"],
        )
        distribution = torch.distributions.Categorical(logits=logits)
        chosen = int(row["chosen"])
        logp = distribution.log_prob(torch.tensor(chosen))
        entropy = distribution.entropy()
        value = policy.state_value(graph, row["parent"].raw, row["context"]).squeeze()
        old_logp = torch.tensor(float(row["logp"]), dtype=torch.float32)
        ratio = torch.exp(torch.clamp(logp - old_logp, -5., 5.))
        scaled = torch.tensor(float(adv), dtype=torch.float32)
        unclipped = ratio * scaled
        clipped = torch.clamp(ratio, .8, 1.2) * scaled
        actor_losses.append(
            -torch.minimum(unclipped, clipped)
        )
        critic_losses.append(
            torch.nn.functional.smooth_l1_loss(
                value,
                torch.tensor(float(target), dtype=torch.float32),
            )
        )
        entropies.append(entropy)
    actor_loss = torch.stack(actor_losses).mean()
    critic_loss = torch.stack(critic_losses).mean()
    entropy = torch.stack(entropies).mean()
    loss = actor_loss + .5 * critic_loss - entropy_weight * entropy
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.)
    optimizer.step()
    policy.eval()
    return dict(
        transitions=len(rows),
        actor_loss=float(actor_loss.detach()),
        critic_loss=float(critic_loss.detach()),
        entropy=float(entropy.detach()),
        mean_return=float(returns.mean()),
        mean_advantage=float(advantage.mean()),
    )


def _warmstart(
    policy,
    optimizer,
    cases,
    reference_model,
    *,
    episodes_per_case,
    steps,
    candidate_pool,
    guided_swaps,
    raw_window,
    seed,
):
    metrics = []
    policy.train()
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(seed + position))
        except RejectedCase:
            continue
        for episode in range(episodes_per_case):
            env = _new_environment(case, reference_model, seed + position * 1009 + episode)
            graph = HyperGraph.from_problem(case.problem)
            current = env.root
            root_raw = float(current.raw_cost)
            best_raw = root_raw
            rng = np.random.default_rng(seed + position * 1009 + episode)
            for step in range(steps):
                candidates, actions = env.candidates(
                    current,
                    candidate_pool,
                    guided_swaps,
                    16384,
                    4096,
                    rng,
                    lambda: False,
                )
                if not candidates:
                    break
                features = _menu_features(
                    current,
                    candidates,
                    root_raw,
                    best_raw,
                    step,
                    steps,
                )
                order = np.argsort(
                    [node.raw_cost for node in candidates],
                    kind="stable",
                )[: min(raw_window, len(candidates))]
                candidates = [candidates[int(index)] for index in order]
                actions = [actions[int(index)] for index in order]
                features = features[order]
                blocks = [action_blocks(current.topology, action) for action in actions]
                context = _state_context(
                    current.raw_cost,
                    root_raw,
                    best_raw,
                    step,
                    steps,
                    len(candidates),
                    candidate_pool,
                )
                logits = policy.score_actions(
                    graph,
                    current.raw,
                    [node.raw for node in candidates],
                    features,
                    [pair[0] for pair in blocks],
                    [pair[1] for pair in blocks],
                    context,
                )
                target = int(
                    np.argmin([node.raw_cost for node in candidates])
                )
                loss = torch.nn.functional.cross_entropy(
                    logits.unsqueeze(0),
                    torch.tensor([target]),
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.)
                optimizer.step()
                metrics.append(float(loss.detach()))
                current = candidates[target]
                best_raw = min(best_raw, float(current.raw_cost))
    policy.eval()
    return metrics


def _evaluate(
    case,
    reference_model,
    policy,
    seed,
    steps,
    candidate_pool,
    guided_swaps,
    raw_window,
):
    policy_records, policy_meta = _collect_episode(
        case,
        reference_model,
        policy,
        seed=seed,
        steps=steps,
        candidate_pool=candidate_pool,
        guided_swaps=guided_swaps,
        raw_window=raw_window,
        sample=False,
    )
    env = _new_environment(case, reference_model, seed)
    graph = HyperGraph.from_problem(case.problem)
    current = env.root
    root_raw = float(current.raw_cost)
    best_raw = root_raw
    rng = np.random.default_rng(seed)
    for step in range(steps):
        candidates, _ = env.candidates(
            current,
            candidate_pool,
            guided_swaps,
            16384,
            4096,
            rng,
            lambda: False,
        )
        if not candidates:
            break
        current = min(candidates, key=lambda node: node.raw_cost)
        best_raw = min(best_raw, float(current.raw_cost))
    return dict(
        policy=policy_meta,
        raw=dict(
            root_raw=root_raw,
            final_raw=float(current.raw_cost),
            best_raw=float(best_raw),
            fast_scores=int(env.counts["fast_scores"]),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--init-policy", type=Path)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--train-per-scale", type=int, default=1)
    parser.add_argument("--validation-per-scale", type=int, default=1)
    parser.add_argument("--episodes-per-case", type=int, default=6)
    parser.add_argument("--warmstart-episodes-per-case", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--candidate-pool", type=int, default=12)
    parser.add_argument("--guided-swaps", type=int, default=12)
    parser.add_argument("--rl-raw-window", type=int, default=5)
    parser.add_argument("--episodes-per-update", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--entropy-weight", type=float, default=.01)
    parser.add_argument("--discount", type=float, default=.95)
    parser.add_argument("--seed", type=int, default=20261270)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.train_per_scale,
        args.validation_per_scale,
        args.episodes_per_case,
        args.warmstart_episodes_per_case,
        args.steps,
        args.candidate_pool,
        args.guided_swaps,
        args.rl_raw_window,
        args.episodes_per_update,
        args.hidden,
        args.layers,
    ) < 1:
        parser.error("training counts must be positive")
    if not 0 <= args.entropy_weight or not 0 <= args.discount <= 1:
        parser.error("entropy/discount values are invalid")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new checkpoint path inside project/")
    torch.manual_seed(args.seed)
    if args.init_policy is None:
        policy = HypergraphPolicy(ACTION_FEATURES, hidden=args.hidden, layers=args.layers)
        parent_sha256 = None
    else:
        policy = HypergraphPolicy.load(args.init_policy)
        if policy.action_features != ACTION_FEATURES:
            raise ValueError("parent HyperGCN action schema mismatch")
        parent_sha256 = sha256(args.init_policy)
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        "training",
        per_scale=args.train_per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    skipped, update_metrics = {}, []
    pending = []
    completed_episodes = 0
    started = time.perf_counter()
    warmstart_metrics = _warmstart(
        policy,
        optimizer,
        cases,
        reference_model,
        episodes_per_case=args.warmstart_episodes_per_case,
        steps=args.steps,
        candidate_pool=args.candidate_pool,
        guided_swaps=args.guided_swaps,
        raw_window=args.rl_raw_window,
        seed=args.seed + 200000,
    )
    for position in range(len(cases)):
        try:
            case = cases.case_at(position, np.random.default_rng(args.seed + position))
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
            continue
        for episode in range(args.episodes_per_case):
            seed = int(args.seed + position * 100003 + episode * 1009)
            records, metadata = _collect_episode(
                case,
                reference_model,
                policy,
                seed=seed,
                steps=args.steps,
                candidate_pool=args.candidate_pool,
                guided_swaps=args.guided_swaps,
                raw_window=args.rl_raw_window,
                sample=True,
            )
            if records:
                pending.append(records)
                completed_episodes += 1
            if len(pending) >= args.episodes_per_update:
                metrics = _update(
                    policy,
                    optimizer,
                    pending,
                    discount=args.discount,
                    entropy_weight=args.entropy_weight,
                )
                update_metrics.append(metrics)
                print(json.dumps(metrics, allow_nan=False), flush=True)
                pending = []
    if pending:
        metrics = _update(
            policy,
            optimizer,
            pending,
            discount=args.discount,
            entropy_weight=args.entropy_weight,
        )
        update_metrics.append(metrics)
    if not update_metrics:
        raise RuntimeError("no HyperGCN policy updates were completed")
    validation_cases = ReferenceGraphCases(
        args.data,
        "validation",
        per_scale=args.validation_per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed + 1,
    )
    validation = []
    for position in range(len(validation_cases)):
        try:
            case = validation_cases.case_at(position, np.random.default_rng(args.seed + 10000 + position))
        except RejectedCase:
            continue
        validation.append(
            dict(
                group=case.group,
                blocks=int(case.blocks),
                **_evaluate(
                    case,
                    reference_model,
                    policy,
                    int(args.seed + 50000 + position),
                    args.steps,
                    args.candidate_pool,
                    args.guided_swaps,
                    args.rl_raw_window,
                ),
            )
        )
    policy.metadata = dict(
        role="hypergraph_local_refinement",
        seed=args.seed,
        updates=len(update_metrics),
        warmstart_menus=len(warmstart_metrics),
        warmstart_loss=(
            float(np.mean(warmstart_metrics)) if warmstart_metrics else None
        ),
        training_episodes=completed_episodes,
        validation=validation,
        update_metrics=update_metrics,
        source=dict(
            reference_model_sha256=sha256(args.reference_model),
            split="training",
            parent_policy_sha256=parent_sha256,
        ),
    )
    policy.eval()
    policy.save(output)
    report = dict(
        checkpoint=output.relative_to(PROJECT).as_posix(),
        checkpoint_sha256=sha256(output),
        elapsed_seconds=time.perf_counter() - started,
        skipped=skipped,
        updates=len(update_metrics),
        warmstart_menus=len(warmstart_metrics),
        parent_policy_sha256=parent_sha256,
        validation=validation,
    )
    report_path = output.with_suffix(".json")
    if report_path.exists():
        raise ValueError("refusing to overwrite HyperGCN training report")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
