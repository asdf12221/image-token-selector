"""Finite GPU queue with a real three-row gate before full paired IG evaluation."""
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
from scripts.run_ig_answer_confidence import prepare_campaign
from scripts.run_visual_ig_ablation import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--logs',type=Path,required=True)
    p.add_argument('--gpus',default='4,5');args=p.parse_args()
    gpus=[int(x) for x in args.gpus.split(',')];assert len(set(gpus))==len(gpus)
    args.output.mkdir(parents=True,exist_ok=True);args.logs.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (args.logs/'.active').touch();prepare_campaign(args.output)
    config=dict(gpus=gpus,shards=len(gpus),logs=str(args.logs),smoke_indices=[0,20,238],gpu_release='Workers exit at shard completion; summary is CPU only')
    old=args.output/'controller_config.json'
    if old.exists():assert json.loads(old.read_text())==config
    else:write_json(old,config)
    jobs=[];pending=list(range(len(gpus)));python=str(ROOT/'.venv-vsibench/bin/python')
    def stop(signum,frame):
        for proc,j in jobs:
            if proc.poll() is None:proc.terminate()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def status(state):
        done=len(list((args.output/'rows').glob('*/result.json')))
        write_json(args.output/'run_status.json',dict(status=state,updated_at=time.strftime('%F %T'),
            controller_pid=os.getpid(),expected=2739,completed=done,pending_shards=pending,
            jobs=[dict(j,exit_code=proc.poll()) for proc,j in jobs]))
    last_summary=0
    while pending or any(proc.poll() is None for proc,j in jobs):
        smoke_path=args.output/'smoke_validation.json'
        passed=smoke_path.exists() and json.loads(smoke_path.read_text()).get('passed') is True
        if jobs and jobs[0][0].poll() is not None and not passed:
            status('smoke_failed');raise SystemExit('Real smoke failed; full campaign was not started')
        if any(proc.poll() is not None and proc.returncode!=0 for proc,j in jobs):
            for proc,j in jobs:
                if proc.poll() is None:proc.terminate()
            status('worker_failed');raise SystemExit('Worker failed; inspect its log')
        used=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        memory=[int(x.strip()) for x in used.splitlines()]
        occupied={j['gpu'] for proc,j in jobs if proc.poll() is None}
        for gpu in gpus:
            if not pending or gpu in occupied or memory[gpu]>=1000:continue
            if jobs and not passed:break
            shard=pending.pop(0);logpath=args.logs/f'gpu{gpu}_shard{shard}.log'
            cmd=[python,str(ROOT/'scripts/run_ig_answer_confidence.py'),'--output',str(args.output),'--shard',str(shard),'--num-shards',str(len(gpus))]
            if shard==0:cmd.append('--validate-before-full')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True')
            with logpath.open('a') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append((proc,dict(gpu=gpu,shard=shard,pid=proc.pid,log=str(logpath))))
            if not passed:break
        status('full' if passed else ('smoke' if jobs else 'waiting_for_gpu'))
        if passed and time.monotonic()-last_summary>300:
            with (args.logs/'summary.log').open('a') as log:
                result=subprocess.run([python,str(ROOT/'scripts/summarize_ig_answer_confidence.py'),str(args.output)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                for proc,j in jobs:
                    if proc.poll() is None:proc.terminate()
                status('summary_validation_failed');raise SystemExit('Summary validation failed')
            last_summary=time.monotonic()
        if pending or any(proc.poll() is None for proc,j in jobs):time.sleep(10)
    status('validating')
    with (args.logs/'summary.log').open('a') as log:
        result=subprocess.run([python,str(ROOT/'scripts/summarize_ig_answer_confidence.py'),str(args.output),'--require-complete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:status('validation_failed');raise SystemExit('Final validation failed')
    status('complete');(args.logs/'.active').unlink(missing_ok=True)


if __name__=='__main__':main()
