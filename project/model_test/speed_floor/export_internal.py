"""Export every internal attempt without placement coordinates."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from project.model_test.loop_opt.export_internal import render
HERE=Path(__file__).resolve().parent

def main():
    output=HERE/'internal_evidence';output.mkdir(exist_ok=True);summary=[]
    for p in sorted((HERE/'runs').glob('*.json')):
        if p.name.endswith('.partial.json') and p.with_name(p.name.replace('.partial.json','.json')).exists():continue
        d=json.loads(p.read_text());clean=dict(d)
        if 'versions' in d and 'rows' in d:
            clean['rows']=[dict(row,results={v:{k:x for k,x in result.items() if k!='layout'} for v,result in row['results'].items()}) for row in d['rows']]
        clean['raw_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
        clean['source_server_path']=str(p)
        (output/p.name).write_text(render(clean))
        summary.append(dict(file=p.name,raw_sha256=clean['raw_sha256'],cases=len(d.get('rows',[])),versions=d.get('versions'),summary=d.get('summary')))
    (HERE/'INTERNAL_SUMMARY.json').write_text(json.dumps(dict(scope='All internal phases, profiling and process exit records; never official public scores',experiments=summary),indent=2)+'\n')
if __name__=='__main__':main()
