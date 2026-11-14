"""Four finite shards, four-row factor-sweep gate, automatic GPU release."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_value_factor_sweep import prepare_campaign,SMOKE
from scripts.run_visual_ig_ablation import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--logs',type=Path,required=True);p.add_argument('--gpus',default='4,5,6,7');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);a.logs.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare_campaign(a.output);(a.logs/'.active').touch()
    gpus=[int(g) for g in a.gpus.split(',')];assert len(gpus)==len(set(gpus)) and len(gpus)>=1
    pending=list(range(len(gpus)));jobs=[];python=str(ROOT/'.venv-vsibench/bin/python')
    def status(s):
        write_json(a.output/'run_status.json',dict(status=s,updated_at=time.strftime('%F %T'),
            controller_pid=os.getpid(),completed=len(list((a.output/'rows').glob('*/result.json'))),expected=2739,
            pending_shards=pending,jobs=[dict(j,exit_code=p.poll()) for p,j in jobs]))
    def stop(signum,frame):
        for proc,j in jobs:
            if proc.poll() is None:proc.terminate()
        status('stopped_by_user');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    last_summary=0
    try:
        while pending or any(proc.poll() is None for proc,j in jobs):
            smoke=a.output/'smoke_validation.json';passed=smoke.exists() and json.loads(smoke.read_text())['passed']
            if any(proc.poll() is not None and proc.returncode!=0 for proc,j in jobs):
                status('worker_failed');raise RuntimeError('worker failed; see log; full gate not bypassed')
            memory=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
            used={j['gpu'] for proc,j in jobs if proc.poll() is None}
            for gpu in gpus:
                if not pending or gpu in used or memory[gpu]>=1000:continue
                if jobs and not passed:break
                shard=pending.pop(0);log=a.logs/f'gpu{gpu}_shard{shard}.log'
                cmd=[python,str(ROOT/'scripts/run_visual_value_factor_sweep.py'),'--output',str(a.output),'--shard',str(shard),'--num-shards',str(len(gpus))]
                if shard==0:cmd+=['--validate-before-full']
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True')
                with log.open('a') as f:proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                jobs.append((proc,dict(pid=proc.pid,gpu=gpu,shard=shard,log=str(log))))
                if not passed:break
            status('full' if passed else ('smoke' if jobs else 'waiting_for_gpu'))
            if passed and time.monotonic()-last_summary>=300:
                with (a.logs/'summary.log').open('a') as f:
                    subprocess.run([python,str(ROOT/'scripts/summarize_visual_value_factor_sweep.py'),str(a.output)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                last_summary=time.monotonic()
            if pending or any(proc.poll() is None for proc,j in jobs):time.sleep(10)
        status('validating')
        with (a.logs/'summary.log').open('a') as f:
            subprocess.run([python,str(ROOT/'scripts/summarize_visual_value_factor_sweep.py'),str(a.output),'--require-complete'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        status('complete')
    except BaseException:
        for proc,j in jobs:
            if proc.poll() is None:proc.terminate()
        raise
    finally:
        for proc,j in jobs:
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        (a.logs/'.active').unlink(missing_ok=True)


if __name__=='__main__':main()
