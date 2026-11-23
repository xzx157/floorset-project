"""Curate frozen topology PPO evidence without raw layouts or training labels."""
import json
from pathlib import Path
import numpy as np
from project.scripts.benchmark_work_control import ROOT,V
from project.scripts.experiment_store import sha256
from project.ml.layout_refinement.experiments.versions.v010_soft_observation.policy import Policy


def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def main():
    version=V/'v019_graph_advantage';folder=version/'checkpoints/retrain_20261124'
    report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    m=report['metadata'];history=report['history'];records=[r for h in history for r in h['records']]
    if m['updates']!=18 or len(records)!=36:raise RuntimeError('preregistered final training is incomplete')
    assert sha256(folder/'final.npz')==report['checkpoint_sha256']
    for name,digest in m['source_sha256'].items():
        assert sha256(version/name)==digest
    geometry=[json.loads(line) for line in (folder/'geometry.jsonl').read_text(encoding='utf-8').splitlines()]
    assert all(r['complete'] and r['full_lp'] for r in geometry)
    assert sum(r['lp_calls'] for r in geometry)==m['new_training_lp_calls']
    old=Policy.load(V/'v018_graph_ppo/checkpoints/retrain_20261124/final.npz');new=Policy.load(folder/'final.npz')
    summary=dict(checkpoint_sha256=report['checkpoint_sha256'],training_metadata=m,
        inherited_fields_note='Parent history and older training hyperparameters are legacy; the current run uses 18 updates, 2 graphs per update, 4096 fast evaluations, 2 PPO epochs, batch size 128, learning rate 0.0003, entropy coefficient 0.01.',
        network=dict(actor_inputs=36,critic_inputs=13,hidden=24,parameters=sum(p.size for p in new.parameters.values())),
        parameter_change={k:float(np.linalg.norm(new.parameters[k]-old.parameters[k])) for k in new.parameters},
        training=dict(updates=len(history),sampled_graphs=len(records),greedy_graphs=len(records),
            unique_training_groups=len({r['group'] for r in records}),rank_draws=sum(r['rank_draws'] for r in records),
            sampled_fast_scores=4096*len(records),greedy_fast_scores=4096*len(records),
            new_lp_calls=sum(r['lp_calls'] for r in geometry),new_size_trials=sum(r['trials'] for r in geometry),
            new_sizing_evaluations=len(geometry),cached_evaluations=sum(r['cached_evaluations'] for r in records),
            mean_raw_return=float(np.mean([r['raw_reward'] for r in records])),
            mean_centered_return=float(np.mean([r['reward'] for r in records])),
            raw_return_std=float(np.std([r['raw_reward'] for r in records])),
            centered_return_std=float(np.std([r['reward'] for r in records])),
            positive_centered_returns=sum(r['reward']>1e-9 for r in records),
            zero_centered_returns=sum(abs(r['reward'])<=1e-9 for r in records),
            negative_centered_returns=sum(r['reward']<-1e-9 for r in records)),
        causal_limit='Descriptive return spread is not measured policy-gradient variance. More updates and full-budget coverage are confounded with the baseline change.',
        output_choice='Preregistered last update; no checkpoint selection on internal validation or public data')
    save(version/'MODEL.json',summary)
    path=ROOT/'project/ml/layout_refinement/benchmarks/graph_advantage_fixed_20261124/summary.json'
    evaluation=json.loads(path.read_text(encoding='utf-8'));rows=evaluation.pop('records')
    assert all(r['feasible'] and r['fixed_complete'] for row in rows for r in row['results'].values())
    from project.ml.initial_placement.transformer_dataset import LayoutDataset
    from project.ml.layout_refinement.experiments.versions.v005_groupflow_training.validate import selected_cases
    validation=LayoutDataset(ROOT/'project/ml/initial_placement/data/transformer','validation',preload=False)
    def groups(config):
        return {validation.records[s]['sha256']+':'+str(i) for s,i in selected_cases(validation,config['per_scale'],config['sample_seed'])}
    chosen=[validation.records[s]['sha256']+':'+str(i) for s,i in selected_cases(validation,evaluation['per_scale'],evaluation['sample_seed'])]
    evaluation_groups=set(chosen)
    assert evaluation_groups.isdisjoint(m['training_groups'])
    overlap={};previous_groups=set()
    for previous in ('graph_ppo_fixed_20261124','graph_ppo_timed_20261124','selection_v017_vs_v032_20261124'):
        config=json.loads((path.parent.parent/previous/'config.json').read_text(encoding='utf-8'))
        ids=groups(config);previous_groups.update(ids);overlap[previous]=len(evaluation_groups & ids)
    fresh=[r for r in rows if chosen[r['case']] not in previous_groups]
    from project.scripts.analyze_work_control import compare
    import sys
    sys.path.insert(0,str(ROOT/'iccad2026contest'))
    from iccad2026_evaluate import compute_total_score
    separate=dict(note='Post-hoc overlap audit; primary results retain all preregistered cases. This subset excludes the three listed earlier evaluations, not every historical validation use.',
        runs=len(fresh),aggregate={n:compute_total_score([r['results'][n]['official_cost'] for r in fresh],[r['blocks'] for r in fresh]) for n in evaluation['aggregate']},
        pairs=[compare(fresh,'v032','v019'),compare(fresh,'no_actor','v019'),compare(fresh,'v018','v019')]) if fresh else None
    evaluation.update(summary_sha256=sha256(path),initial_shared=True,
        evaluation_groups=sorted(evaluation_groups),training_group_overlap=0,overlap_with_prior_test_groups=overlap,nonoverlapping_subset=separate,
        graph_changes_vs_v032={n:sum(r['results']['v032']['graph_signature']!=r['results'][n]['graph_signature'] for r in rows) for n in ('v018','v019')})
    save(version/'EVALUATION.json',evaluation)
    for name in ('v018_graph_ppo','v019_graph_advantage'):
        d=V/name
        save(d/'SELECTION.json',dict(checkpoint='checkpoints/retrain_20261124/final.npz',
            checkpoint_sha256=sha256(d/'checkpoints/retrain_20261124/final.npz'),
            adopt_as_default=False,default_unchanged='v032_deferred_quality',
            reason='Limited internal samples and one training seed; experimental checkpoints are preserved without replacing the reference entry.',
            policy_role='original topology search ranking',inference_implementation='unchanged v015 GuidedTopologyRefiner',
            public_data_used_for_selection=False,source_sha256={p.name:sha256(p) for p in sorted(d.glob('*.py'))}))
    print(json.dumps(dict(training=summary['training'],aggregate=evaluation['aggregate'],pairs=evaluation['pairs']),ensure_ascii=False))


if __name__=='__main__':main()
