"""Long-horizon local topology walks with accept/reject decisions."""

import hashlib

import numpy as np

from project.ml.layout_refinement.experiments.versions.v033_replay_q.features import (
    candidate_context,
)
from project.ml.layout_refinement.experiments.versions.v028_cache_oracle.basket import (
    unique_geometries,
)


def local_walk(
    env,
    guide,
    *,
    mode,
    steps=16,
    menu_size=16,
    fast_limit=256,
    seed=0,
    q_accept_threshold=4.,
):
    if mode not in ("raw", "q", "q_gated"):
        raise ValueError("mode must be raw, q, or q_gated")
    if steps < 1 or menu_size < 1:
        raise ValueError("steps and menu size must be positive")
    q_model = getattr(guide, "q_model", None)
    if mode == "q" and q_model is None:
        raise ValueError("Q mode requires a Q guide")
    if mode == "q_gated" and q_model is None:
        raise ValueError("Q-gated mode requires a Q guide")
    current = env.root
    proposal_rng = np.random.default_rng(seed)
    best_raw = float(env.root.raw_cost)
    accepted = rejected = expansions = 0
    trajectory = [current]
    top_q_scores = []
    accepted_q_scores = []
    rejected_q_scores = []
    for step in range(steps):
        nodes, _ = env.candidates(
            current,
            menu_size,
            menu_size,
            16384,
            fast_limit,
            proposal_rng,
            lambda: False,
        )
        if not nodes:
            break
        expansions += 1
        if mode == "raw":
            chosen = min(nodes, key=lambda node: (node.raw_cost, node.depth))
            accept = chosen.raw_cost < current.raw_cost - 1e-10
        elif mode == "q":
            features = candidate_context(
                current,
                nodes,
                guide.policy,
                initial_raw=env.root.raw_cost,
                best_raw_so_far=best_raw,
                step=step,
                steps=steps,
            )
            scores = q_model.score(features)
            index = int(np.argmax(scores))
            chosen = nodes[index]
            top_q_scores.append(float(scores[index]))
            accept = float(scores[index]) > q_accept_threshold
        else:
            improving = [
                index
                for index, node in enumerate(nodes)
                if node.raw_cost < current.raw_cost - 1e-10
            ]
            if improving:
                features = candidate_context(
                    current,
                    nodes,
                    guide.policy,
                    initial_raw=env.root.raw_cost,
                    best_raw_so_far=best_raw,
                    step=step,
                    steps=steps,
                )
                scores = q_model.score(features)
                index = max(improving, key=lambda candidate: float(scores[candidate]))
                chosen = nodes[index]
                top_q_scores.append(float(scores[index]))
                accept = True
            else:
                chosen = current
                accept = False
        best_raw = min(best_raw, min(node.raw_cost for node in nodes))
        if accept:
            current = chosen
            accepted += 1
            trajectory.append(current)
            if mode != "raw":
                accepted_q_scores.append(top_q_scores[-1])
        else:
            rejected += 1
            if mode != "raw":
                rejected_q_scores.append(top_q_scores[-1] if top_q_scores else 0.)
    canonical = sorted(
        (repr(node.topology), hashlib.sha256(node.raw.tobytes()).hexdigest())
        for node in env.cache.values()
    )
    return dict(
        fast_scores=int(env.counts["fast_scores"]),
        expansions=int(expansions),
        accepted=accepted,
        rejected=rejected,
        q_accept_threshold=float(q_accept_threshold) if mode != "raw" else None,
        top_q_scores=top_q_scores,
        accepted_q_scores=accepted_q_scores,
        rejected_q_scores=rejected_q_scores,
        depth=max(node.depth for node in env.cache.values()),
        cache_size=len(env.cache),
        cache_sha256=hashlib.sha256(repr(canonical).encode()).hexdigest(),
    )


def finalists(env, limit=6):
    return unique_geometries(env)[:limit]
