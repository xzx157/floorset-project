"""Frozen v159/v160 A100 acceptance, matched controls and complete official public100 rotations."""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT/'project/model_test/v159_v160_a100'
PLAN = json.loads((HERE/'PLAN.json').read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True)
    parser.add_argument('--phase',choices=tuple(PLAN['phases']),required=True)
    parser.add_argument('--backend-env',type=Path,default=ROOT/'project/model_test/target35/BACKEND_ENV_VALIDATED.json')
    args=parser.parse_args()
    assert args.backend_env.resolve().is_relative_to(ROOT/'project')
    VARIANTS = PLAN['phases'][args.phase]
    assert os.environ['CUDA_VISIBLE_DEVICES']==PLAN['gpu_uuid']
    assets = dict(stage_one=PLAN['assets']['stage_one'])
    if args.phase=='v160':assets['stage_two']=PLAN['assets']['stage_two']
    for name,asset in assets.items():
        path=ROOT/asset['path']
        assert path.is_file(),f'Missing original frozen asset {name}: {path}'
        assert sha(path)==asset['sha256'],f'Frozen asset SHA mismatch: {path}'
    import torch
    from packaging.version import Version
    assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(0)
    assert os.environ.get('FLOORSET_DEVICE')=='cuda:0'
    # Match both the official minimums and repository's pinned base requirements.
    required={'torch':'>=2.0.0','numpy':'>=1.24.0','matplotlib':'==3.9.0',
              'requests':'==2.33.0','shapely':'==2.0.5','tqdm':'==4.66.4'}
    from packaging.specifiers import SpecifierSet
    for package,spec in required.items():
        assert Version(importlib.metadata.version(package)) in SpecifierSet(spec),f'{package} fails {spec}'
    assert Path(args.batch).name==args.batch
    batch=HERE/'a100'/args.batch
    batch.mkdir(parents=True, exist_ok=False)
    keys=list(VARIANTS)
    orders=[keys[i:]+keys[:i] for i in range(len(keys))]
    tracked=subprocess.check_output(['git','ls-files','-z','--','project'],cwd=ROOT).split(b'\0')
    sources=[ROOT/p.decode() for p in tracked if p and p.endswith(b'.py')]
    sources += list((ROOT/'LiteTensorDataTest').glob('config_*/*.pth'))
    sources += [ROOT/'iccad2026contest/iccad2026_evaluate.py', ROOT/'project/docs/official/alpha_median_runtimes.csv',
                ROOT/'project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt',Path(__file__)]
    sources += list((ROOT/'project/ml/initial_placement/experiments/versions').glob('*/CHECKPOINTS.json'))
    for name in ('v052_compiled_geometry','v053_compiled_contacts','v054_eager_kernels','v055_preserved_refinement','v056_sparse_legalization','v057_preserved_refinement'):
        sources += list((ROOT/'project/ml/initial_placement/experiments/versions'/name).glob('*.py'))
    for directory in (ROOT/'project/ml/initial_placement/experiments/versions').iterdir():
        if directory.is_dir() and directory.name.startswith('v') and directory.name[1:4].isdigit() and int(directory.name[1:4])>=59:
            sources += list(directory.glob('*.py'))+list(directory.glob('CONFIG.json'))
    sources += [HERE/'PLAN.json']
    sources += list(HERE.glob('*.py'))+[args.backend_env.resolve()]
    sources += [ROOT/asset['path'] for asset in assets.values()]
    sources += [ROOT/'project/ml/layout_refinement/experiments/versions/v067_ecbl_room_q/TRAINING.json']
    sources += [ROOT/'project/model_test/timing_reference/score_scenarios.py',
                ROOT/'project/ml/initial_placement/experiments/versions/v057_preserved_refinement/SELECTION.json']
    sources += list((ROOT/'project/ml/initial_placement/experiments/versions/v020_refined_reference').glob('*.json'))
    assert len(list((ROOT/'LiteTensorDataTest').glob('config_*/*.pth')))==200
    fingerprints={p.relative_to(ROOT).as_posix():sha(p) for p in sources}
    assert fingerprints['project/ml/initial_placement/experiments/versions/v020_refined_reference/checkpoints/model.pt']=='eace4c2dc2c0c8a4d35ee963f998f023dd473324d460ed7d78315d9243af4b27'
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    packages={p:importlib.metadata.version(p) for p in ['torch','numpy','scipy','clarabel','numba','osqp','shapely','matplotlib','requests','tqdm']}
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    config=dict(batch=args.batch,phase=args.phase,plan=PLAN,verified_assets=assets,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        initial_git_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
        device=torch.cuda.get_device_name(0),gpu_uuid=gpu,python=sys.version,platform=platform.platform(),packages=packages,
        seed=20261011,threads=2,variants=VARIANTS,orders=orders,cases=list(range(100)),sha256=fingerprints,dependency_requirements=required,
        protocol='Predeclared fully rotated rounds; fresh process and full official100 per variant. No shared layouts, no fastest/best selection. Original official evaluator and complete solve timing; initialization excluded. Saved-coordinate rescore. Historical-alpha estimate is not leaderboard score.',
        timing_audit='All solve methods return host Python rectangles. Transformer prediction is copied to CPU before CPU geometry; newer methods additionally explicitly synchronize CUDA. No GPU work remains queued at return.',
        shared_host_limit='One reserved-by-project GPU; other users may use other GPUs/host resources. Monitor detects foreign compute processes on selected GPU; cannot guarantee exclusive whole host.')
    config['external_backend']=json.loads(args.backend_env.read_text())
    for name,digest in config['external_backend']['files'].items():assert sha(Path(name))==digest
    assert len(orders)==PLAN['rounds']
    write(batch/'config.json',config)
    stop=threading.Event();monitor=[]
    def watch():
        while not stop.is_set():
            row={'utc':datetime.now(timezone.utc).isoformat(),'loadavg':os.getloadavg()}
            try:
                r=subprocess.run(['nvidia-smi','-i',gpu,'--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                row['gpu']=r.stdout.strip();row['query_exit']=r.returncode
                r=subprocess.run(['nvidia-smi','-i',gpu,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                row['apps']=r.stdout.strip();foreign=[]
                for line in r.stdout.splitlines():
                    pid=int(line.split(',')[0]);
                    try:
                        if os.getpgid(pid)!=os.getpgrp():foreign.append(pid)
                    except ProcessLookupError:pass
                row['foreign_pids']=foreign
            except Exception as e:row['monitor_error']=str(e)
            monitor.append(row);stop.wait(2.)
    watcher=threading.Thread(target=watch,daemon=True);watcher.start()
    results=[]
    try:
        for round_index,order in enumerate(orders,1):
            for key in order:
                entry=ROOT/'project/ml/initial_placement/experiments/versions'/VARIANTS[key]/'my_optimizer.py'
                folder=HERE/key/'a100'/args.batch/f'round_{round_index}'
                folder.mkdir(parents=True,exist_ok=False)
                command=[sys.executable,'-B','-X','utf8','project/scripts/test_optimizer.py','--optimizer',str(entry),
                    '--all','--threads','2','--seed','20261011','--require-feasible','--no-snapshot','--export-dir',str(folder/'run'),
                    '--note',f'Fixed A100 rotated comparison {args.batch} round {round_index}']
                write(folder/'evaluation_config.json',dict(command=command,round=round_index,variant=key,batch_config=str((batch/'config.json').relative_to(ROOT))))
                print('START',round_index,key,flush=True)
                with (folder/'run.log').open('w') as f:
                    status=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
                if status:raise RuntimeError(f'Official run failed: round{round_index} {key}, exit={status}; retained log')
                command=[sys.executable,'-B','project/scripts/score_report.py','--summary',str(folder/'run/summary.json'),'--output',str(folder/'scores')]
                r=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True)
                if r.returncode:raise RuntimeError(r.stderr)
                subprocess.run([sys.executable,'-B','project/model_test/timing_reference/score_scenarios.py','--summary',str(folder/'run/summary.json'),'--output',str(folder/'estimated_final')],cwd=ROOT,env=env,check=True,stdout=subprocess.DEVNULL)
                summary=json.loads((folder/'run/summary.json').read_text());score=json.loads((folder/'scores/score_breakdown.json').read_text())
                assert score['feasible']==score['nonnegative_cases']==100 and all(c['rescore_consistent'] for c in summary['cases'])
                record=dict(round=round_index,variant=key,score=score,summary_sha256=sha(folder/'run/summary.json'),
                    diagnostics_sha256=sha(folder/'run/diagnostics.json'),solutions_sha256=sha(folder/'run/solutions.json'),
                    score_sha256=sha(folder/'scores/score_breakdown.json'),scenarios_sha256=sha(folder/'estimated_final/scenarios.json'),folder=str(folder.relative_to(ROOT)))
                results.append(record);write(batch/'partial.json',results)
                print('DONE',round_index,key,score['official_local_score'],score['alpha_reference_score'],score['solve_time']['total'],flush=True)
        assert all(sha(ROOT/name)==digest for name,digest in fingerprints.items()),'Frozen files changed during evaluation'
        assert all(sha(Path(name))==digest for name,digest in config['external_backend']['files'].items()),'Backend changed'
    except BaseException as e:
        write(batch/'failure.json',{'error':repr(e),'completed_runs':len(results)});raise
    finally:
        stop.set();watcher.join(timeout=25);write(batch/'monitor.json',monitor)
    contaminated=any(x.get('foreign_pids') for x in monitor)
    write(batch/'summary.json',dict(batch=args.batch,results=results,foreign_gpu_process_detected=contaminated,
        monitor_errors=sum('monitor_error' in x for x in monitor),protocol=config['protocol']))
    print('COMPLETE',args.batch,'runs',len(results),'foreign_gpu',contaminated,flush=True)
    if contaminated:raise SystemExit('GPU contamination detected; results retained but not accepted as matched exclusive-GPU comparison')

if __name__=='__main__':main()
