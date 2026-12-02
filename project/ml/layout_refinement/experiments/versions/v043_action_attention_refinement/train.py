"""Train action-set attention RL on GA-generated refinement states."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn

from project.ml.layout_refinement.experiments.versions.v003_topology_ppo.search import (
    SearchConfig,
)
from project.ml.layout_refinement.experiments.versions.v002_fixed_rooms.checks import (
    check_layout,
)
from project.ml.layout_refinement.experiments.versions.v004_floorset_training.cases import (
    RejectedCase,
)
from project.ml.layout_refinement.experiments.versions.v006_annealed_sizing.sizing import (
    AnnealingConfig,
    evaluate_sizes,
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
    topology_seed,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.environment import (
    RelationalEnvironment,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.features import (
    FEATURE_NAMES,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.operators import (
    action_blocks,
)
from project.ml.layout_refinement.experiments.versions.v039_relational_lookahead.portfolio import (
    _stock_search as stock_beam_search,
)
from project.ml.layout_refinement.experiments.versions.v041_semantic_ga_ppo.genome import (
    mutate_topology,
)
from project.ml.layout_refinement.experiments.versions.v040_hypergraph_ga_rl.hypergraph import (
    HyperGraph,
)
from project.ml.layout_refinement.experiments.versions.v042_sizing_aware_accept_reject.search import (
    _menu_features,
    _state_context,
)
from project.scripts.experiment_store import sha256

from .policy import ActionAttentionPolicy


ACTION_FEATURES = len(FEATURE_NAMES)


@dataclass
class EpisodeStep:
    current: object
    graph: object
    problem: object
    candidate_layouts: list
    candidate_topologies: list
    candidate_raw_costs: np.ndarray
    features: np.ndarray
    block_a: np.ndarray
    block_b: np.ndarray
    context: np.ndarray
    chosen: int
    logp: float
    value: float
    entropy: float
    reward: float = 0.


def _graph_environment(case, reference_model, topology=None):
    return RelationalEnvironment(
        case.problem,
        case.initial.layout,
        2.0,
        reference_model,
        None,
        topology,
        objective=CalibratedObjective(case.problem, reference_model),
        global_limit=12,
        global_every=3,
        random_global=4,
        feature_period=8,
    )


def _size_node(
    case,
    env,
    node,
    cache,
    *,
    geometry,
    annealing,
    per_lp_seconds,
    seed,
):
    key = repr(node.topology)
    if key in cache:
        return cache[key]
    started = time.perf_counter()
    outcome = evaluate_sizes(
        env,
        env.state(node),
        geometry,
        annealing,
        4,
        started + 4. * per_lp_seconds,
        per_lp_seconds,
        topology_seed(seed, node.topology),
    )
    valid = (
        outcome.layout is not None
        and check_layout(case.problem, outcome.layout).is_feasible
    )
    cost = env.objective.measure(outcome.layout)[0] if valid else float("inf")
    result = dict(
        valid=bool(valid),
        cost=float(cost),
        lp_calls=int(outcome.lp_calls),
        size_trials=int(outcome.trials),
    )
    cache[key] = result
    return result


def _ga_children(
    case,
    reference_model,
    *,
    seed,
    seed_fast_scores,
    children,
    mutation_steps,
):
    env, _ = stock_beam_search(
        case.problem,
        case.initial,
        reference_model,
        None,
        None,
        SimpleNamespace(
            candidate_pool=64,
            guided_swaps=32,
            stock_expansions=128,
            children=8,
            frontier_limit=128,
            feature_period=8,
        ),
        seed_fast_scores,
        seed,
    )
    ordered = sorted(
        (node for node in env.cache.values() if node is not env.root),
        key=lambda node: node.raw_cost,
    )
    selected = ordered[:1]
    rng = np.random.default_rng(seed + 17)
    sizes = case.initial.layout[:, 2:]
    reference_xy = case.initial.layout[:, :2]
    objective = CalibratedObjective(case.problem, reference_model)
    while len(selected) < children:
        base = ordered[int(rng.integers(len(ordered)))] if ordered else env.root
        mutated = mutate_topology(
            case.problem,
            objective,
            base.topology,
            sizes,
            reference_xy,
            rng,
            steps=mutation_steps,
            greedy_probability=.35,
        )
        if mutated is None:
            continue
        topology, cost = mutated
        selected.append(
            SimpleNamespace(
                topology=topology,
                raw_cost=float(cost),
            )
        )
    return selected[:children]


def _episode(
    case,
    reference_model,
    policy,
    child,
    *,
    seed,
    steps,
    candidate_pool,
    geometry,
    annealing,
    per_lp_seconds,
    sizing_cache,
):
    env = _graph_environment(case, reference_model, child.topology)
    current = env.root
    start_size = _size_node(
        case,
        env,
        current,
        sizing_cache,
        geometry=geometry,
        annealing=annealing,
        per_lp_seconds=per_lp_seconds,
        seed=seed,
    )
    if not start_size["valid"]:
        return [], None
    graph = HyperGraph.from_problem(case.problem)
    best = current
    best_step = None
    root_raw = float(current.raw_cost)
    best_raw = root_raw
    rng = np.random.default_rng(seed)
    records = []
    for step_index in range(steps):
        candidates, actions = env.candidates(
            current,
            candidate_pool,
            12,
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
            step_index,
            steps,
        )
        pairs = [action_blocks(current.topology, action) for action in actions]
        context = _state_context(
            current.raw_cost,
            root_raw,
            best_raw,
            step_index,
            steps,
            len(candidates),
            candidate_pool,
        )
        state_before = current
        chosen, logp, entropy, value = policy.act(
            graph,
            case.problem,
            current.raw,
            current.topology,
            [node.raw for node in candidates],
            [node.topology for node in candidates],
            features,
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            context,
            sample=True,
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
            EpisodeStep(
                current=state_before,
                graph=graph,
                problem=case.problem,
                candidate_layouts=[node.raw for node in candidates],
                candidate_topologies=[node.topology for node in candidates],
                candidate_raw_costs=np.asarray(
                    [node.raw_cost for node in candidates],
                    dtype=np.float64,
                ),
                features=np.asarray(features, dtype=np.float64),
                block_a=np.asarray([pair[0] for pair in pairs], dtype=int),
                block_b=np.asarray([pair[1] for pair in pairs], dtype=int),
                context=context,
                chosen=int(chosen),
                logp=float(logp),
                entropy=float(entropy),
                value=float(value),
                reward=reward,
            )
        )
        current = candidate
        if current.raw_cost < best.raw_cost:
            best = current
            best_step = step_index
        best_raw = min(best_raw, float(current.raw_cost))
    end_size = _size_node(
        case,
        env,
        best,
        sizing_cache,
        geometry=geometry,
        annealing=annealing,
        per_lp_seconds=per_lp_seconds,
        seed=seed + 104729,
    )
    terminal = -10.
    if end_size["valid"]:
        terminal = float(
            np.clip(
                100. * np.log(
                    max(float(start_size["cost"]), 1e-12)
                    / max(float(end_size["cost"]), 1e-12)
                ),
                -10.,
                10.,
            )
        )
    if records:
        records[-1 if best_step is None else best_step].reward += terminal
    return records, dict(
        start_cost=float(start_size["cost"]),
        end_cost=float(end_size["cost"]) if end_size["valid"] else None,
        terminal_reward=terminal,
        start_lp=int(start_size["lp_calls"]),
        end_lp=int(end_size["lp_calls"]),
        raw_fast_scores=int(env.counts["fast_scores"]),
        best_step=best_step,
        steps=len(records),
    )


def _returns(records, discount):
    result, running = [], 0.
    for record in reversed(records):
        running = record.reward + discount * running
        result.append(running)
    result.reverse()
    return np.asarray(result, dtype=np.float64)


def _update(
    policy,
    optimizer,
    episodes,
    *,
    discount,
    entropy_weight,
    ranking_weight,
):
    rows = []
    for records in episodes:
        values = _returns(records, discount)
        for record, value in zip(records, values):
            rows.append((record, float(value)))
    if not rows:
        return None
    returns = np.asarray([value for _, value in rows], dtype=np.float64)
    baselines = np.asarray([record.value for record, _ in rows], dtype=np.float64)
    advantage = returns - baselines
    advantage = np.clip(
        advantage / (float(advantage.std()) or 1.),
        -10.,
        10.,
    )
    actor_losses, critic_losses, entropies, ranking_losses = [], [], [], []
    policy.train()
    for (record, target), adv in zip(rows, advantage):
        logits, value = policy.score_actions(
            record.graph,
            record.problem,
            record.current.raw,
            record.current.topology,
            record.candidate_layouts,
            record.candidate_topologies,
            record.features,
            record.block_a,
            record.block_b,
            record.context,
        )
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(torch.tensor(record.chosen))
        old = torch.tensor(record.logp)
        ratio = torch.exp(torch.clamp(logp - old, -5., 5.))
        scaled = torch.tensor(float(adv))
        actor_losses.append(
            -torch.minimum(ratio * scaled, torch.clamp(ratio, .8, 1.2) * scaled)
        )
        critic_losses.append(
            nn.functional.smooth_l1_loss(
                value.squeeze(),
                torch.tensor(float(target), dtype=torch.float32),
            )
        )
        entropies.append(dist.entropy())
        best = int(np.argmin(record.candidate_raw_costs))
        ranking_losses.append(
            nn.functional.cross_entropy(
                logits.unsqueeze(0),
                torch.tensor([best]),
            )
        )
    actor_loss = torch.stack(actor_losses).mean()
    critic_loss = torch.stack(critic_losses).mean()
    entropy = torch.stack(entropies).mean()
    ranking_loss = torch.stack(ranking_losses).mean()
    loss = (
        actor_loss
        + .5 * critic_loss
        - entropy_weight * entropy
        + ranking_weight * ranking_loss
    )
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
        ranking_loss=float(ranking_loss.detach()),
        mean_return=float(returns.mean()),
    )


def _warmstart(
    policy,
    optimizer,
    cases,
    reference_model,
    *,
    seed,
    examples,
    candidate_pool,
):
    losses = []
    policy.train()
    rng = np.random.default_rng(seed)
    for index in range(examples):
        case = cases[index % len(cases)]
        env = _graph_environment(case, reference_model)
        candidates, actions = env.candidates(
            env.root,
            candidate_pool,
            12,
            16384,
            4096,
            rng,
            lambda: False,
        )
        if not candidates:
            continue
        features = _menu_features(
            env.root,
            candidates,
            env.root.raw_cost,
            env.root.raw_cost,
            0,
            1,
        )
        pairs = [action_blocks(env.root.topology, action) for action in actions]
        context = _state_context(
            env.root.raw_cost,
            env.root.raw_cost,
            env.root.raw_cost,
            0,
            1,
            len(candidates),
            candidate_pool,
        )
        graph = HyperGraph.from_problem(case.problem)
        logits, _ = policy.score_actions(
            graph,
            case.problem,
            env.root.raw,
            env.root.topology,
            [node.raw for node in candidates],
            [node.topology for node in candidates],
            features,
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            context,
        )
        target = int(np.argmin([node.raw_cost for node in candidates]))
        loss = nn.functional.cross_entropy(
            logits.unsqueeze(0),
            torch.tensor([target]),
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.)
        optimizer.step()
        losses.append(float(loss.detach()))
    policy.eval()
    return losses


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--reference-model", type=Path, default=REFERENCE_MODEL)
    parser.add_argument("--init-policy", type=Path)
    parser.add_argument("--blocks", type=int, nargs="+", default=[21, 40, 60, 80, 101, 120])
    parser.add_argument("--per-scale", type=int, default=1)
    parser.add_argument("--children-per-case", type=int, default=4)
    parser.add_argument("--seed-fast-scores", type=int, default=128)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--candidate-pool", type=int, default=12)
    parser.add_argument("--proposals", type=int, default=32)
    parser.add_argument("--lp-trials", type=int, default=4)
    parser.add_argument("--per-lp-seconds", type=float, default=.5)
    parser.add_argument("--episodes-per-update", type=int, default=3)
    parser.add_argument("--warmstart-examples", type=int, default=60)
    parser.add_argument("--entropy-weight", type=float, default=.01)
    parser.add_argument("--ranking-loss-weight", type=float, default=.5)
    parser.add_argument("--discount", type=float, default=.95)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=20261300)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(
        args.per_scale,
        args.children_per_case,
        args.seed_fast_scores,
        args.steps,
        args.candidate_pool,
        args.proposals,
        args.lp_trials,
        args.episodes_per_update,
        args.warmstart_examples,
    ) < 1:
        parser.error("training counts must be positive")
    if (
        args.per_lp_seconds <= 0
        or not 0 <= args.discount <= 1
        or args.ranking_loss_weight < 0
    ):
        parser.error("time/discount values are invalid")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(PROJECT):
        parser.error("choose a new checkpoint inside project/")
    torch.manual_seed(args.seed)
    if args.init_policy is None:
        policy = ActionAttentionPolicy(ACTION_FEATURES)
        parent_sha = None
    else:
        policy = ActionAttentionPolicy.from_parent(args.init_policy)
        parent_sha = sha256(args.init_policy)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    geometry = SearchConfig()
    annealing = AnnealingConfig(proposals=args.proposals, lp_trials=args.lp_trials)
    reference_model = load_reference_model(args.reference_model)
    cases = ReferenceGraphCases(
        args.data,
        "training",
        per_scale=args.per_scale,
        scales=args.blocks,
        perturb_steps=DEFAULT_PERTURB_STEPS,
        sample_seed=args.seed,
    )
    materialized, skipped = [], {}
    for position in range(len(cases)):
        try:
            materialized.append(
                cases.case_at(position, np.random.default_rng(args.seed + position))
            )
        except RejectedCase as exc:
            skipped[type(exc).__name__] = skipped.get(type(exc).__name__, 0) + 1
    warmstart_losses = _warmstart(
        policy,
        optimizer,
        materialized,
        reference_model,
        seed=args.seed + 10000,
        examples=args.warmstart_examples,
        candidate_pool=args.candidate_pool,
    )
    started = time.perf_counter()
    updates, episodes, pending, episode_metadata = [], 0, [], []
    for case_index, case in enumerate(materialized):
        children = _ga_children(
            case,
            reference_model,
            seed=args.seed + case_index * 1009,
            seed_fast_scores=args.seed_fast_scores,
            children=args.children_per_case,
            mutation_steps=2,
        )
        sizing_cache = {}
        for child_index, child in enumerate(children):
            records, metadata = _episode(
                case,
                reference_model,
                policy,
                child,
                seed=args.seed + case_index * 1009 + child_index * 7919,
                steps=args.steps,
                candidate_pool=args.candidate_pool,
                geometry=geometry,
                annealing=annealing,
                per_lp_seconds=args.per_lp_seconds,
                sizing_cache=sizing_cache,
            )
            if not records:
                continue
            episodes += 1
            pending.append(records)
            episode_metadata.append(metadata)
            print(json.dumps(dict(group=case.group, blocks=case.blocks, child=child_index, **metadata)), flush=True)
            if len(pending) >= args.episodes_per_update:
                metrics = _update(
                    policy,
                    optimizer,
                    pending,
                    discount=args.discount,
                    entropy_weight=args.entropy_weight,
                    ranking_weight=args.ranking_loss_weight,
                )
                updates.append(metrics)
                pending = []
    if pending:
        updates.append(
            _update(
                policy,
                optimizer,
                pending,
                discount=args.discount,
                entropy_weight=args.entropy_weight,
                ranking_weight=args.ranking_loss_weight,
            )
        )
    if not updates:
        raise RuntimeError("no action-attention PPO updates completed")
    policy.metadata = dict(
        role="action_attention_extrinsic_refinement",
        seed=args.seed,
        training_cases=len(materialized),
        training_episodes=episodes,
        updates=len(updates),
        warmstart_examples=len(warmstart_losses),
        warmstart_loss=float(np.mean(warmstart_losses)) if warmstart_losses else None,
        ranking_loss_weight=args.ranking_loss_weight,
        parent_policy_sha256=parent_sha,
        action_space="complete legal ECBL neighbor menu",
        state="HyperGCN + per-block CBL topology features",
        source=dict(reference_model_sha256=sha256(args.reference_model), split="training"),
    )
    policy.save(output)
    report = dict(
        checkpoint=output.relative_to(PROJECT).as_posix(),
        checkpoint_sha256=sha256(output),
        elapsed_seconds=time.perf_counter() - started,
        skipped=skipped,
        episodes=episodes,
        updates=updates,
        episode_summary=dict(
            positive=int(sum(meta["terminal_reward"] > 1e-9 for meta in episode_metadata)),
            zero=int(sum(abs(meta["terminal_reward"]) <= 1e-9 for meta in episode_metadata)),
            negative=int(sum(meta["terminal_reward"] < -1e-9 for meta in episode_metadata)),
            mean_terminal_reward=float(
                np.mean([meta["terminal_reward"] for meta in episode_metadata])
            ),
        ),
        metadata=policy.metadata,
    )
    report_path = output.with_suffix(".json")
    if report_path.exists():
        raise ValueError("refusing to overwrite action-attention training report")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
