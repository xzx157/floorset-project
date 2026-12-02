"""Verify every saved official score, then aggregate all A100 repetitions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'iccad2026contest')]
from iccad2026_evaluate import compute_cost, compute_total_score

def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def stats(values):
    return dict(mean=statistics.mean(values),median=statistics.median(values),minimum=min(values),maximum=max(values),
                sample_std=statistics.stdev(values) if len(values)>1 else 0.)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--batch',required=True);args=parser.parse_args()
    root=ROOT/'project/model_test/a100'/args.batch
    summary=json.loads((root/'summary.json').read_text());config=json.loads((root/'config.json').read_text())
    assert not summary['foreign_gpu_process_detected'] and summary['monitor_errors']==0
    audit=json.loads((root/'protocol_audit.json').read_text())
    for name,digest in {**config['sha256'],**audit['official_and_runner_sha256']}.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,('Frozen file changed',name)
    medians_file=ROOT/'project/docs/official/alpha_median_runtimes.csv'
    assert hashlib.sha256(medians_file.read_bytes()).hexdigest()=='804c3432febb88a8f8ee0a8c0ede4b4598a5cf3c109d68de6a6ca86f05d211bd'
    medians={int(x['test_id']):float(x['median_runtime_s']) for x in csv.DictReader(medians_file.open(encoding='utf-8-sig'))}
    records=summary['results'];assert len(records)==12
    per_case=[];scores={}
    for run in records:
        folder=ROOT/run['folder'];s=json.loads((folder/'run/summary.json').read_text());ds=json.loads((folder/'run/diagnostics.json').read_text())
        assert hashlib.sha256((folder/'run/summary.json').read_bytes()).hexdigest()==run['summary_sha256']
        assert hashlib.sha256((folder/'run/diagnostics.json').read_bytes()).hexdigest()==run['diagnostics_sha256']
        assert hashlib.sha256((folder/'run/solutions.json').read_bytes()).hexdigest()==run['solutions_sha256']
        sols=json.loads((folder/'run/solutions.json').read_text())['solutions']
        costs=[];alpha=[];blocks=[]
        for c,d,sol in zip(s['cases'],ds,sols):
            i=c['test_id'];assert i==d['test_id']==sol['test_id'];assert c['rescore_consistent'] and c['is_feasible'] and d['is_feasible']
            assert all(x[0]>=0 and x[1]>=0 for x in sol['positions'])
            local=compute_cost(d['hpwl_gap'],d['area_gap'],d['violations_relative'],1.,True)
            timed=compute_cost(d['hpwl_gap'],d['area_gap'],d['violations_relative'],c['runtime_seconds']/medians[i],True)
            assert abs(local-c['cost'])<1e-9
            costs.append(local);alpha.append(timed);blocks.append(c['block_count'])
            per_case.append(dict(round=run['round'],variant=run['variant'],test_id=i,blocks=c['block_count'],
                local_score=local,alpha_reference_score=timed,solve_seconds=c['runtime_seconds'],
                hpwl_gap=max(0.,d['hpwl_gap']),area_gap=max(0.,d['area_gap']),violations_relative=d['violations_relative']))
        assert len(costs)==100 and abs(compute_total_score(costs,blocks)-run['score']['official_local_score'])<1e-9
        assert abs(compute_total_score(alpha,blocks)-run['score']['alpha_reference_score'])<1e-9
        scores[(run['round'],run['variant'])]=(costs,alpha)
    aggregates={}
    for variant in config['variants']:
        subset=[r for r in records if r['variant']==variant];assert len(subset)==3
        aggregates[variant]=dict(local=stats([r['score']['official_local_score'] for r in subset]),
            alpha_reference=stats([r['score']['alpha_reference_score'] for r in subset]),
            solve_seconds=stats([r['score']['solve_time']['total'] for r in subset]),
            feasible=sum(r['score']['feasible'] for r in subset),nonnegative=sum(r['score']['nonnegative_cases'] for r in subset),
            terms_mean={k:statistics.mean(r['score']['weighted_terms'][k] for r in subset) for k in subset[0]['score']['weighted_terms']},
            violations_sum={k:sum(r['score']['violation_totals'][k] for r in subset) for k in subset[0]['score']['violation_totals']},
            floor_cases=[r['score']['time_factor_floor_cases'] for r in subset])
    deltas={}
    for variant in config['variants']:
        if variant=='final_v020':continue
        pairs=[(scores[(rd,variant)],scores[(rd,'final_v020')]) for rd in range(1,4)]
        deltas[variant]={}
        for index,label in [(0,'local'),(1,'alpha_reference')]:
            diffs=[a[index][i]-b[index][i] for a,b in pairs for i in range(100)]
            deltas[variant][label]=dict(wins=sum(d< -1e-9 for d in diffs),ties=sum(abs(d)<=1e-9 for d in diffs),losses=sum(d>1e-9 for d in diffs))
    report=dict(batch=args.batch,device=config['device'],gpu_uuid=config['gpu_uuid'],rounds=3,cases_per_variant=300,
                score_verified_cases=len(per_case),foreign_gpu_process_detected=False,aggregates=aggregates,paired_case_counts=deltas,
                scope='Means of all three full100 independent runs; historical-alpha estimate, not organizer leaderboard. Only3 repetitions, shared host, no statistical significance claim.')
    write(root/'comparison.json',report)
    with (root/'per_case.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(per_case[0]));writer.writeheader();writer.writerows(per_case)
    lines=['# A100完整测评结果','','三轮固定轮换顺序、每组每轮完整100例，全部结果均保留；表为三轮均值和范围，未选择最快/最低分一轮。Alpha为官方历史逐例时间参考，不是组织方榜单。','',
        '| 方法 | 本地R=1均值 | 本地范围 | Alpha参考均值 | Alpha范围 | solve秒均值 | 合法数 |',
        '|---|---:|---|---:|---|---:|---:|']
    for k,a in aggregates.items():
        lines.append(f"| {k} | {a['local']['mean']:.9f} | {a['local']['minimum']:.9f}～{a['local']['maximum']:.9f} | {a['alpha_reference']['mean']:.9f} | {a['alpha_reference']['minimum']:.9f}～{a['alpha_reference']['maximum']:.9f} | {a['solve_seconds']['mean']:.3f} | {a['feasible']}/300 |")
    lines+=['','同一A100、同一权重、同一原始公开数据、2线程、固定种子；每次独立完整solve，CUDA结果回到主机后才进入几何与返回。原官方time.time计时和初始化排除口径保持；全部1200例保存坐标后重评分，并从原始诊断独立复算全部本地/含时分。',
        '','共享服务器的其他硬件资源无法完全独占。显存/负载监测未发现选定GPU有其他计算进程，监测无错误；不能由三轮小差值推断统计显著性，也不能把独立求解当作共享初值消融。',
        '','## 文件介绍','','config.json：预先固定的方案、顺序、环境与源码/数据/权重指纹。summary.json：12次完整运行的原结果和路径。comparison.json：三轮统计、公式项和逐题胜平负。per_case.csv：1200例复核数据。monitor.json：GPU进程/显存/负载记录。各方案子目录的a100/<批次>/round_*/run/保存原官方摘要、诊断和坐标；scores/保存逐例公式。完整坐标/日志仅服务器保留，Git保存必要小型证据。','']
    (root/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
