"""Resume frozen correct-vs-wrong IG comparison on up to four idle GPUs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json
from scripts.run_ig_answer_confidence import sha

OUT=ROOT/'results/ig-gold-wrong-confidence-20261103'
PYTHON=ROOT/'.venv-vsibench/bin/python'
SCRIPT=Path(__file__).resolve()
RUNNER=ROOT/'scripts/run_ig_answer_confidence.py'


def controller(logs):
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((OUT/'manifest.json').read_text())
    for path,h in manifest['source_sha256'].items():assert sha(ROOT/path)==h,path
    logs.mkdir(parents=True,exist_ok=True);(logs/'.active').touch()
    jobs=[];pending=list(range(4));last_summary=0
    def state(status,error=None):
        write_json(OUT/'run_status.json',dict(status=status,updated_at=time.strftime('%F %T'),controller_pid=os.getpid(),
            completed=len(list((OUT/'rows').glob('*/result.json'))),expected=2739,pending_shards=pending,
            jobs=[dict(info,exit_code=p.poll()) for p,info in jobs],logs=str(logs),error=error,
            gpus=[4,5,6,7],max_gpus=4,reuse_matching_wrong_ig=True,reuse_historical_gold_ig=True))
    def start(gpu,shard):
        log=logs/f'gpu{gpu}-shard{shard}.log'
        cmd=[str(PYTHON),str(RUNNER),'--output',str(OUT),'--shard',str(shard),'--num-shards','4']
        if shard==0:cmd.append('--validate-before-full')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',TMPDIR=str(logs),PYTORCH_ALLOC_CONF='expandable_segments:True')
        with log.open('a') as f:proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append((proc,dict(pid=proc.pid,gpu=gpu,shard=shard,log=str(log))))
    def summarize(require=False):
        cmd=[str(PYTHON),str(ROOT/'scripts/summarize_ig_answer_confidence.py'),str(OUT)]
        if require:cmd.append('--require-complete')
        with (logs/'summary.log').open('a') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    def stop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        while True:
            if any(p.poll() is not None and p.returncode!=0 for p,_ in jobs):raise RuntimeError('Worker failed; inspect worker log')
            gate=OUT/'smoke_validation.json';passed=gate.exists() and json.loads(gate.read_text()).get('passed') is True
            used={info['gpu'] for proc,info in jobs if proc.poll() is None}
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            idle=[int(v[0]) for line in raw.splitlines() if len(v:=line.split(','))==3 and int(v[0]) in [4,5,6,7] and int(v[0]) not in used and int(v[1])<1000 and int(v[2])<5]
            for gpu in idle:
                if not pending or (jobs and not passed):break
                start(gpu,pending.pop(0))
                if not passed:break
            state('full' if passed else ('smoke' if jobs else 'waiting_for_gpu'))
            if passed and time.monotonic()-last_summary>300:
                summarize();last_summary=time.monotonic()
            if passed and not pending and all(p.poll() is not None for p,_ in jobs):
                summarize(require=True);state('complete');break
            time.sleep(10)
    except KeyboardInterrupt:state('stopped_by_user')
    except BaseException as e:
        state('failed',str(e));raise
    finally:
        for proc,_ in jobs:
            if proc.poll() is None:proc.terminate()
        for proc,_ in jobs:
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        (logs/'.active').unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['launch','controller']);p.add_argument('--logs',type=Path);a=p.parse_args()
    if a.action=='controller':controller(a.logs);return
    old=OUT/'resume_launch_20261105.json'
    if old.exists():
        pid=json.loads(old.read_text())['controller_pid']
        try:
            os.kill(pid,0)
        except ProcessLookupError:pass
        else:raise RuntimeError(f'Controller {pid} is already alive')
    manifest=json.loads((OUT/'manifest.json').read_text())
    for path,h in manifest['source_sha256'].items():assert sha(ROOT/path)==h,path
    assert sha(OUT/'selection_plan.jsonl')==manifest['plan_sha256']
    assert sha(ROOT/'datasets/SpinBench/test.jsonl')==manifest['dataset_sha256']
    assert json.loads((OUT/'smoke_validation.json').read_text())['passed']
    assert manifest['cached_wrong_rows']==940 and manifest['new_wrong_ig_rows']==1799
    logs=Path(tempfile.mkdtemp(prefix='codex-icml2027-answer-confidence-resume-',dir='/tmp'));(logs/'.active').touch()
    with (logs/'controller.log').open('a') as f:
        proc=subprocess.Popen([str(PYTHON),str(SCRIPT),'controller','--logs',str(logs)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    info=dict(controller_pid=proc.pid,launched_at=time.strftime('%F %T'),logs=str(logs),gpus=[4,5,6,7],max_gpus=4,
        expected=2739,reuse_matching_wrong_ig=True,reuse_historical_gold_ig=True)
    write_json(OUT/'resume_launch_20261105.json',info)
    write_json(OUT/'resume_config_20261105.json',dict(info,controller_sha256=sha(SCRIPT),method_source_sha256=manifest['source_sha256'],prior_completed_rows=len(list((OUT/'rows').glob('*/result.json')))));print(json.dumps(info,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
