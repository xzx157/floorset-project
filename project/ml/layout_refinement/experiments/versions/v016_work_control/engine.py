"""Work-count controlled search, observable sizing prefixes and timed allocation."""

import hashlib
import json
import time
import numpy as np

from ..v013_calibrated_quality.environment import CalibratedEnvironment
from ..v013_calibrated_quality.search import GuidedSearchConfig, GuidedTopologyRefiner
from ..v013_calibrated_quality.features import POST_FEATURES
from ..v002_fixed_rooms.checks import check_layout
from ..v003_topology_ppo.ecbl import Incompatible
from ..v013_calibrated_quality.objective import CalibratedObjective
from .sizing import evaluate_sizes

CAPS = (1, 2, 4, 8, 16)
BUDGET_FEATURES = POST_FEATURES + ("planned_log2_lp_fraction",)


def metrics(objective, layout):
    cost, soft, m = objective.measure(layout)
    return float(cost), [m["wire"], m["bbox_area"], soft.violations_relative]


def size_pass(env, state, geometry, annealing, cap, deadline, per_lp, seed):
    started = time.perf_counter()
    baseline = state.raw.copy()
    baseline_cost, _ = metrics(env.objective, baseline)
    trace = []

    def observe(result):
        layout, cost = baseline, baseline_cost
        if result.layout is not None and result.cost < cost:
            layout, cost = result.layout, result.cost
        trace.append(dict(lp=result.lp_calls, attempts=result.calls, trials=result.trials,
                          seconds=time.perf_counter() - started, cost=float(cost),
                          metrics=metrics(env.objective, layout)[1],
                          failures=dict(result.failure_reasons)))

    outcome = evaluate_sizes(env, state, geometry, annealing, cap, deadline, per_lp, seed, observer=observe)
    layout, cost = baseline, baseline_cost
    if outcome.layout is not None and check_layout(env.problem, outcome.layout).is_feasible and outcome.cost < cost:
        layout, cost = outcome.layout, outcome.cost
    return layout.copy(), dict(cap=cap, actual_lp=outcome.lp_calls, attempts=outcome.calls,
                              trials=outcome.trials, seconds=time.perf_counter() - started,
                              cost=float(cost), metrics=metrics(env.objective, layout)[1],
                              failures=dict(outcome.failure_reasons), trace=trace,
                              censored=outcome.lp_calls < cap)


def graph(env, guide, limit, seed, deadline, expansions=256):
    frontier = {env.root.topology: env.root}
    rng = np.random.default_rng(seed)
    count, menus = 0, []
    while frontier and env.counts["fast_scores"] < limit and count < expansions and time.perf_counter() < deadline:
        policy_turn = guide.config.use_policy and count % 4 == 3
        parent = min(frontier.values(), key=lambda n: (-n.prior, n.raw_cost) if policy_turn else (n.raw_cost, n.depth))
        frontier.pop(parent.topology)
        if parent.depth >= guide.config.max_depth:
            continue
        nodes, actions = env.candidates(parent, 64, 32, 16384, limit, rng,
                                       lambda: time.perf_counter() >= deadline)
        count += 1
        menus.append(len(nodes))
        if nodes and guide.config.use_policy:
            _, scores, _ = guide.policy.distribution(env.move_features(parent, nodes, actions, geometry_period(guide)))
            for rank, i in enumerate(np.argsort(-scores, kind="stable")):
                nodes[i].prior = 1 - rank / max(1, len(nodes) - 1) if np.ptp(scores) > 1e-12 else .5
        frontier.update((node.topology, node) for node in guide._children(nodes))
        frontier = guide._trim(frontier)
    canonical = sorted((repr(n.topology), hashlib.sha256(n.raw.tobytes()).hexdigest()) for n in env.cache.values())
    return dict(fast_scores=env.counts["fast_scores"], trials=env.counts["topology_trials"],
                expansions=count, pool_sizes=menus, max_depth=max(n.depth for n in env.cache.values()),
                cache_sha256=hashlib.sha256(json.dumps(canonical).encode()).hexdigest(),
                hit_time=time.perf_counter() >= deadline)


def geometry_period(guide):
    return guide.geometry_config.steps_per_episode


def budget_scores(env, nodes, model, cap):
    if cap not in CAPS:
        raise ValueError("unsupported planned LP cap")
    x = np.c_[env.observations(nodes), np.full(len(nodes), np.log2(cap) / 4)]
    from ..v014_bounded_quality.models import predicted_components
    physical = predicted_components([n.raw_metrics for n in nodes], model.tree_predictions(x))
    costs = env.objective.from_metrics(physical[:, :, 0], physical[:, :, 1], physical[:, :, 2])
    predicted = costs.mean(axis=0) + float(model.metadata.get("risk", 1.)) * costs.std(axis=0)
    blend = float(model.metadata.get("blend", 1.))
    return (1 - blend) * np.array([n.raw_cost for n in nodes]) + blend * predicted


def solve(problem, initial, policy, reference, geometry, annealing, *, mode="actor", seed=0,
          fixed=True, fast_limit=512, seconds=10., initial_cap=4, final_cap=8, model=None):
    if mode not in ("fixed", "heuristic", "actor"):
        raise ValueError("unknown search ablation mode")
    if initial_cap not in CAPS or final_cap not in CAPS or not np.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid LP caps or time budget")
    if isinstance(fast_limit, bool) or not isinstance(fast_limit, int) or fast_limit < 1:
        raise ValueError("fast score count must be a positive integer")
    start, cpu_start = time.perf_counter(), time.process_time()
    deadline = start + (300. if fixed else seconds)
    layout = np.asarray(initial.layout, dtype=float).reshape(-1, 4).copy()
    if not check_layout(problem, layout).is_feasible:
        raise ValueError("initial layout must be legal")
    def fallback(reason):
        objective = CalibratedObjective(problem, reference)
        return layout.copy(), dict(mode=mode, seed=seed, fixed=fixed, cost=metrics(objective, layout)[0],
            passes=[], graph=None, graph_seconds=0., seconds=time.perf_counter()-start,
            cpu_seconds=time.process_time()-cpu_start, lp_calls=0, size_trials=0,
            fixed_work_complete=False, prefix_censored=0, model_used=False,
            objective_id=objective.objective_id, stop_reason=reason)
    if not problem.block_count or (not fixed and seconds == 0) or problem.constraints[:, 1].all():
        return fallback("no_search_needed_or_zero_budget")
    try:
        env = CalibratedEnvironment(problem, layout, geometry.extend_factor, reference)
    except Incompatible:
        return fallback("unrepresentable_initial_topology")
    guide = GuidedTopologyRefiner(policy, reference, config=GuidedSearchConfig(use_prediction=False, use_policy=mode == "actor"),
                                   geometry_config=geometry, annealing=annealing)
    best, best_cost = layout.copy(), metrics(env.objective, layout)[0]
    passes = []

    def evaluate(state, cap, role, node=None, cutoff=None):
        nonlocal best, best_cost
        result, record = size_pass(env, state, geometry, annealing, cap,
                                   deadline if cutoff is None else min(deadline, cutoff),
                                   2. if fixed else 1., seed + len(passes) * geometry.steps_per_episode)
        record.update(role=role, depth=node.depth if node else 0,
                      topology=repr(node.topology) if node else repr(state.topology))
        passes.append(record)
        if record["cost"] < best_cost:
            best, best_cost = result, record["cost"]

    evaluate(env.legacy.initial, 16 if fixed else initial_cap, "initial",
             cutoff=None if fixed else start + .25 * seconds)
    env.set_baseline(best)
    graph_start = time.perf_counter()
    graph_record = None
    pool = []
    if mode != "fixed" and time.perf_counter() < deadline:
        screen_deadline = deadline if fixed else graph_start + .35 * max(0, deadline - graph_start)
        graph_record = graph(env, guide, fast_limit, seed, screen_deadline)
        signatures = set()
        for node in sorted((n for n in env.cache.values() if n is not env.root), key=lambda n: n.raw_cost):
            signature = np.round(node.raw, 8).tobytes()
            if signature not in signatures:
                pool.append(node)
                signatures.add(signature)
            if len(pool) >= 24:
                break
    graph_seconds = time.perf_counter() - graph_start
    selected = set()
    while len(passes) < 7 and time.perf_counter() < deadline:
        remaining = deadline - time.perf_counter()
        if fixed:
            cap = 16
        else:
            observed = sum(p["seconds"] for p in passes) / max(1, sum(p["actual_lp"] for p in passes))
            affordable = max(0, int((remaining - .10) / max(.02, observed * 1.5)))
            possible = [k for k in CAPS if k <= min(final_cap, affordable)]
            if not possible:
                break
            cap = max(possible)
        if mode == "fixed":
            evaluate(env.legacy.initial, cap, "restart")
            continue
        available = [n for n in pool if n.topology not in selected]
        if not available:
            break
        if model is None or len(passes) == 1:
            node = available[0]
        else:
            scores = budget_scores(env, available, model, cap)
            node = available[int(np.argmin(scores))]
        selected.add(node.topology)
        evaluate(env.state(node), cap, "finalist", node)
    return best, dict(mode=mode, seed=seed, fixed=fixed, cost=best_cost, passes=passes,
                      graph=graph_record, graph_seconds=graph_seconds,
                      seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu_start,
                      lp_calls=sum(p["actual_lp"] for p in passes),
                      size_trials=sum(p["trials"] for p in passes),
                      fixed_work_complete=fixed and len(passes) == 7 and all(p["actual_lp"] == 16 for p in passes)
                      and (mode == "fixed" or graph_record["fast_scores"] == fast_limit),
                      prefix_censored=sum(p["censored"] for p in passes),
                      model_used=model is not None, objective_id=env.objective.objective_id)
