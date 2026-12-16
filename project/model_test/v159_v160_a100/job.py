"""Durable, one-GPU job with explicit child exit status and periodic resource log."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True);p.add_argument('command',nargs=argparse.REMAINDER)
    a=p.parse_args();assert Path(a.tag).name==a.tag
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    assert command
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    folder=ROOT/'project/model_test/v159_v160_a100/runs';folder.mkdir(parents=True,exist_ok=True)
    exit_path=folder/(a.tag+'.exit.json');resource_path=folder/(a.tag+'.resources.jsonl')
    assert not exit_path.exists() and not resource_path.exists()
    start=time.time()
    with resource_path.open('x') as stream:
        child=subprocess.Popen(['flock','-n',str(ROOT.parent/'tmp/a100-model-test.lock')]+command,cwd=ROOT)
        print('CHILD',child.pid,flush=True)
        while child.poll() is None:
            record=dict(utc=datetime.now(timezone.utc).isoformat(),pid=child.pid,loadavg=os.getloadavg())
            for name,cmd in [('process',['ps','-o','pid,ppid,rss,etime,args','--ppid',str(child.pid),'-p',str(child.pid)]),('gpu',['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'])]:
                r=subprocess.run(cmd,text=True,capture_output=True,timeout=10);record[name]=r.stdout.strip()
            stream.write(json.dumps(record)+'\n');stream.flush();time.sleep(5)
        result=dict(command=command,returncode=child.returncode,wall_seconds=time.time()-start,utc=datetime.now(timezone.utc).isoformat())
        exit_path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    return child.returncode

if __name__=='__main__':sys.exit(main())
