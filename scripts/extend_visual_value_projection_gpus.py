"""Add two helpers to the frozen two-worker campaign without reloading it.

Original workers cover even/odd rows. Helpers cover rows 2/3 modulo 4. A
per-row lock and an inside-lock result check in the pinned worker ensure
one completed result per question. Original coverage remains exhaustive.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--logs',type=Path,required=True)
    a=p.parse_args();a.logs.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'extension.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.logs/'.active').touch()
    manifest=json.loads((a.output/'manifest.json').read_text())
    for f,h in manifest['source_sha256'].items():assert sha(ROOT/f)==h,f
    script=Path(__file__).resolve()
    revision=dict(created_at=time.strftime('%F %T'),source_sha256=sha(script),
        manifest_sha256=sha(a.output/'manifest.json'),
        original_controller_retained=True,original_gpu4_worker_retained=True,
        original_workers='GPU4 even rows (0 mod 2), GPU5 odd rows (1 mod 2)',
        helpers=[dict(gpu=6,shard=2,num_shards=4),dict(gpu=7,shard=3,num_shards=4)],
        synchronization='Pinned worker locks each row and checks result inside the lock before any inference',
        launch_gate='Existing smoke_validation.json passed=true; GPU memory under 1000MiB',
        stop_policy='Stop own helpers if original controller fails/stops; automatic exit at completion')
    write_json(a.output/'parallel_extension.json',revision)
    (a.output/'execution_extensions').mkdir(exist_ok=True)
    (a.output/'execution_extensions'/script.name).write_bytes(script.read_bytes())
    pending=list(revision['helpers']);jobs=[];last_summary=0
    python=str(ROOT/'.venv-vsibench/bin/python')
    def status(state):
        write_json(a.output/'parallel_extension_status.json',dict(status=state,updated_at=time.strftime('%F %T'),
            controller_pid=os.getpid(),completed=len(list((a.output/'rows').glob('*/result.json'))),expected=manifest['expected'],
            pending=pending,jobs=[dict(j,exit_code=proc.poll()) for proc,j in jobs]))
    def stop(signum,frame):
        status('stopped_by_user');raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while pending or any(proc.poll() is None for proc,j in jobs):
            base=json.loads((a.output/'run_status.json').read_text())
            if base['status'] not in ('smoke','waiting_for_gpu','full','validating','complete'):
                status('original_controller_stopped');return
            if base['status']=='complete':
                pending=[]
                if not jobs:status('complete_before_helpers');return
            if any(proc.poll() is not None and proc.returncode!=0 for proc,j in jobs):
                status('helper_failed');raise RuntimeError('Helper failed; original exhaustive workers remain running')
            smoke=a.output/'smoke_validation.json'
            passed=smoke.exists() and json.loads(smoke.read_text()).get('passed') is True
            if passed and pending:
                memory=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).splitlines()]
                for spec in list(pending):
                    if memory[spec['gpu']]>=1000:continue
                    for f,h in manifest['source_sha256'].items():assert sha(ROOT/f)==h,f
                    log=a.logs/f'gpu{spec["gpu"]}_shard{spec["shard"]}of4.log'
                    cmd=[python,str(ROOT/'scripts/run_visual_value_projection.py'),'--output',str(a.output),
                        '--shard',str(spec['shard']),'--num-shards','4']
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(spec['gpu']),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                        TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True')
                    with log.open('a') as f:
                        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    jobs.append((proc,dict(spec,pid=proc.pid,log=str(log))))
                    pending.remove(spec)
            status('running' if jobs else 'waiting_for_validation')
            if jobs and time.monotonic()-last_summary>=300:
                with (a.logs/'summary.log').open('a') as f:
                    subprocess.run([python,str(ROOT/'scripts/summarize_visual_value_projection.py'),str(a.output)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                last_summary=time.monotonic()
            if pending or any(proc.poll() is None for proc,j in jobs):time.sleep(10)
        status('helpers_complete')
    finally:
        for proc,j in jobs:
            if proc.poll() is None:proc.terminate()
        for proc,j in jobs:
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        (a.logs/'.active').unlink(missing_ok=True)


if __name__=='__main__':main()
