"""Separate fixed-work actor ablations from repeated wall-clock measurements."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import time
import numpy as np

from project.ml.layout_refinement.geometry import ProblemInput, check_layout
from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
from project.ml.layout_refinement.experiments.versions.v007_annealed_reward_ppo.cases import LazyGroupFlowCases
from project.ml.layout_refinement.experiments.versions.v013_calibrated_quality.search import GuidedTopologyRefiner, GuidedSearchConfig
from project.ml.layout_refinement.experiments.versions.v016_work_control.engine import solve
from project.scripts.experiment_store import sha256

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / "project/ml/layout_refinement/experiments/versions"


def load():
    return GuidedTopologyRefiner.from_checkpoints(
        V / "v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz",
        V / "v013_calibrated_quality/checkpoints/references_20261123.npz",
        config=GuidedSearchConfig(use_prediction=False))


def system_sample():
    try:
        import psutil
        frequency = psutil.cpu_freq()
        return dict(cpu_percent=psutil.cpu_percent(interval=.1), frequency_mhz=frequency.current if frequency else None,
                    process_rss=psutil.Process().memory_info().rss)
    except ImportError:
        return dict(cpu_percent=None, frequency_mhz=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--per-scale", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sample-seed", type=int, default=20261220)
    p.add_argument("--mode", choices=("fixed", "timed"), default="fixed")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--fast-scores", type=int, default=512)
    p.add_argument("--budget-model", type=Path)
    args = p.parse_args()
    if args.output_dir.exists() or not args.output_dir.resolve().is_relative_to(ROOT / "project"):
        p.error("choose a new project directory")
    cases = LazyGroupFlowCases(ROOT / "project/ml/initial_placement/data/transformer", "validation")
    from iccad2026_evaluate import evaluate_solution, compute_total_score
    loaded = load()
    model = None
    if args.budget_model:
        from project.ml.layout_refinement.experiments.versions.v016_work_control.model import load_model
        model = load_model(args.budget_model)
    args.output_dir.mkdir(parents=True)
    config = dict(mode=args.mode, per_scale=args.per_scale, seeds=args.seeds, repeats=args.repeats,
                  sample_seed=args.sample_seed, fast_scores=args.fast_scores, source=cases.source,
                  runtime_factor=1., platform=platform.platform(), cpu_count=os.cpu_count(),
                  thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                  geometry=asdict(loaded.geometry_config), annealing=asdict(loaded.annealing),
                  checkpoint_sha256={"actor":sha256(V/"v010_soft_observation/checkpoints/soft_observation_smoke_20261123.npz"),
                      "references":sha256(V/"v013_calibrated_quality/checkpoints/references_20261123.npz"),
                      "budget_model":sha256(args.budget_model) if args.budget_model else None},
                  source_sha256={str(f.relative_to(ROOT)):sha256(f) for f in [Path(__file__), *sorted((V/"v016_work_control").glob("*.py"))]})
    (args.output_dir/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows=[]
    for case,(shard,index) in enumerate(selected_cases(cases.data,args.per_scale,args.sample_seed)):
        inputs,reference=cases.solve_inputs(shard,index)
        problem=ProblemInput.from_solve(*inputs)
        initial=cases.initial(inputs)
        initial_hash=__import__('hashlib').sha256(np.asarray(initial.layout,dtype=float).tobytes()).hexdigest()
        metrics=cases.data.shards[shard][6][index].reshape(-1)
        baseline=dict(area_baseline=float(metrics[0]),hpwl_baseline=float(metrics[-2]+metrics[-1]))
        for seed in args.seeds:
            for repeat in range(args.repeats):
                methods=["fixed","heuristic","actor"]
                offset=len(rows)%3
                methods=methods[offset:]+methods[:offset]
                outputs={}
                for method in methods:
                    before=system_sample()
                    layout,record=solve(problem,initial,loaded.policy,loaded.reference_model,loaded.geometry_config,
                        loaded.annealing,mode=method,seed=seed,fixed=args.mode=="fixed",fast_limit=args.fast_scores,model=model)
                    score=evaluate_solution(dict(positions=layout.tolist(),runtime=1.),baseline,inputs[5],inputs[2],inputs[3],inputs[4],inputs[1],reference,median_runtime=1.)
                    record.update(official_cost=score.cost,feasible=bool(score.is_feasible and check_layout(problem,layout).is_feasible),
                                  system_before=before,system_after=system_sample())
                    outputs[method]=record
                    with (args.output_dir/'layouts.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps(dict(case=case,seed=seed,repeat=repeat,method=method,layout=layout.tolist()))+'\n')
                row=dict(case=case,blocks=problem.block_count,index=index,seed=seed,repeat=repeat,initial_sha256=initial_hash,results=outputs)
                rows.append(row)
                with (args.output_dir/'records.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(dict(case=case,blocks=problem.block_count,seed=seed,repeat=repeat,costs={k:r['official_cost'] for k,r in outputs.items()},
                                      actual_lp={k:r['lp_calls'] for k,r in outputs.items()},fixed_complete={k:r['fixed_work_complete'] for k,r in outputs.items()})),flush=True)
    aggregate={}
    for method in ('fixed','heuristic','actor'):
        r=[x['results'][method] for x in rows]
        aggregate[method]=dict(cost=compute_total_score([x['official_cost'] for x in r],[x['blocks'] for x in rows]),
            feasible=sum(x['feasible'] for x in r),runs=len(r),lp_calls=sum(x['lp_calls'] for x in r),
            size_trials=sum(x['size_trials'] for x in r),fixed_complete=sum(x['fixed_work_complete'] for x in r),
            wall_seconds=sum(x['seconds'] for x in r),cpu_seconds=sum(x['cpu_seconds'] for x in r))
    with (args.output_dir/'summary.json').open('x',encoding='utf-8') as f:json.dump(dict(**config,aggregate=aggregate,records=rows),f,indent=2,allow_nan=False)
    print(json.dumps(aggregate),flush=True)


if __name__=='__main__':main()
