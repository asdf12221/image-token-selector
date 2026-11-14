"""Resume the frozen Gold-IG method after OOM, with sharded BLINK attribution."""
import argparse
import fcntl
import functools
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
from scripts import run_gold_ig_transfer as base
OUT=base.OUTPUT
SCRIPT=Path(__file__).resolve()
PAIRS=[(4,6),(5,7)]


def alive(pid):
    try:
        os.kill(pid,0)
        stat=Path(f'/proc/{pid}/stat').read_text().split()
        return stat[2]!='Z'
    except (ProcessLookupError,FileNotFoundError):
        return False


def verify():
    manifest=json.loads((OUT/'manifest.json').read_text())
    recovery=json.loads((OUT/'recovery_manifest.json').read_text())
    assert base.sources()==manifest['source_sha256'], 'Frozen method implementation changed'
    assert base.digest(SCRIPT)==recovery['recovery_runner_sha256'], 'Recovery runner changed'
    return manifest,recovery


def worker(args):
    _,recovery=verify()
    import torch
    from evaluation import models
    original_class=models.Qwen
    class ShardedAttributionQwen(original_class):
        def __init__(self):
            super().__init__()
            if torch.cuda.device_count()>1:
                original_forward=self.model.model.forward
                @functools.wraps(original_forward)
                def forward(*a,**kw):
                    result=original_forward(*a,**kw)
                    # Direct target-logit F.linear bypasses lm_head's Accelerate
                    # hook. Transfer the hidden state to the actual head device.
                    # Tensor.to preserves the autograd path and numeric dtype.
                    if torch.is_grad_enabled():
                        result.last_hidden_state=result.last_hidden_state.to(self.model.lm_head.weight.device)
                    return result
                self.model.model.forward=forward
                self.metadata['attribution_hidden_transfer']='to lm_head.weight.device before direct target logit'
    models.Qwen=ShardedAttributionQwen
    original_write=base.write_json
    def write(path,value):
        if OUT/'rows' in path.parents:
            value=dict(value,execution=dict(recovery_runner_sha256=recovery['recovery_runner_sha256'],
                       cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),sharded=torch.cuda.device_count()>1))
        original_write(path,value)
    base.write_json=write
    try:
        base.worker(args.task,args.start,args.end,args.smoke)
    except Exception as error:
        label=f'{args.task}-{args.start:05d}-{args.end:05d}'+('-smoke' if args.smoke else '')
        path=OUT/'workers'/f'{label}.json'
        state=json.loads(path.read_text()) if path.exists() else {}
        state.update(status='failed',error=repr(error),updated_at=time.strftime('%F %T'))
        original_write(path,state)
        raise


def controller(logs):
    manifest,recovery=verify()
    lock=(OUT/'recovery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs={}
    history=[]
    failed=False
    smoke_passed=(OUT/'recovery_smoke_passed.json').exists()
    pending=[dict(task=t,start=s,end=min(s+128,manifest['counts'][t]),smoke=False)
             for t in ['embspatial','blink'] for s in range(0,manifest['counts'][t],128)]
    old_jobs=recovery['legacy_draining_jobs']
    last_summary=0

    def finished(job):
        return all((OUT/'rows'/job['task']/f'{i:05d}.json').exists() for i in range(job['start'],job['end']))

    def overlaps(a,b):
        return a['task']==b['task'] and a['start']<b['end'] and b['start']<a['end']

    def start(job,gpus):
        label=f"{job['task']}-{job['start']:05d}-{job['end']:05d}"+('-smoke' if job['smoke'] else '')
        log=logs/f'{label}.log'
        cmd=[str(base.PYTHON),str(SCRIPT),'worker','--task',job['task'],
             '--start',str(job['start']),'--end',str(job['end'])]
        if job['smoke']:cmd.append('--smoke')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)),PYTHONUNBUFFERED='1',
                 TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',TMPDIR=str(logs),
                 PYTORCH_ALLOC_CONF='expandable_segments:True')
        with log.open('a') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        jobs[proc.pid]=(proc,dict(job,gpus=list(gpus),pid=proc.pid,log=str(log)))

    def stop(sig,frame):
        for proc,info in jobs.values():proc.terminate()
        for proc,info in jobs.values():
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        base.write_json(OUT/'recovery_status.json',dict(status='stopped',controller_pid=os.getpid()))
        (logs/'.active').unlink(missing_ok=True)
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    while True:
        legacy=[x for x in old_jobs if alive(x['pid'])]
        for pid,(proc,info) in list(jobs.items()):
            code=proc.poll()
            if code is None:continue
            history.append(dict(info,exit_code=code))
            del jobs[pid]
            if code!=0:failed=True
            elif info['smoke']:
                smoke_passed=True
                base.write_json(OUT/'recovery_smoke_passed.json',dict(passed=True,task='blink',row_index=14,
                    native_vs_cached_keep100=True,full_50step_ig=True,gpus=info['gpus'],
                    completed_at=time.strftime('%F %T'),recovery_runner_sha256=recovery['recovery_runner_sha256']))
        pending=[j for j in pending if not finished(j)]
        occupied={g for proc,info in jobs.values() for g in info['gpus']}|{j['gpu'] for j in legacy}
        gpu_info=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                         '--format=csv,noheader,nounits'],text=True)
        idle={int(p[0]) for line in gpu_info.splitlines() if len(p:=line.split(','))==3 and int(p[1])<512 and int(p[2])<5}
        idle=(idle&{4,5,6,7})-occupied
        if not failed:
            active=[info for proc,info in jobs.values()]+legacy
            # The previously failing full-resolution BLINK sample is the gate
            # for all further BLINK jobs on two GPUs.
            if not smoke_passed and not any(j.get('smoke') for j in active):
                pair=next((p for p in PAIRS if set(p)<=idle),None)
                if pair:
                    gate=dict(task='blink',start=14,end=15,smoke=True)
                    assert not finished(gate), 'Need explicit provenance for the dual-GPU smoke gate'
                    start(gate,pair);idle-=set(pair)
                    active=[info for proc,info in jobs.values()]+legacy
            if smoke_passed:
                for pair in PAIRS:
                    if not set(pair)<=idle:continue
                    candidate=next((j for j in pending if j['task']=='blink' and not any(overlaps(j,a) for a in active)),None)
                    if candidate:
                        start(candidate,pair);idle-=set(pair)
                        active=[info for proc,info in jobs.values()]+legacy
            # Remaining GPUs keep finishing EmbSpatial independently.
            for gpu in sorted(idle):
                candidate=next((j for j in pending if j['task']=='embspatial' and not any(overlaps(j,a) for a in active)),None)
                if candidate:
                    start(candidate,[gpu])
                    active=[info for proc,info in jobs.values()]+legacy
        counts={t:len(list((OUT/'rows'/t).glob('*.json'))) for t in base.TASKS}
        complete=all(counts[t]==manifest['counts'][t] for t in base.TASKS)
        state=dict(status=('draining_after_failure' if jobs or legacy else 'failed') if failed else ('complete' if complete else 'running'),
            updated_at=time.strftime('%F %T'),controller_pid=os.getpid(),completed_rows=counts,
            recovery_smoke_passed=smoke_passed,running=[info for proc,info in jobs.values()],
            legacy_draining_jobs=legacy,pending_jobs=len(pending),history=history,logs=str(logs),automatic_gpu_release=True)
        base.write_json(OUT/'recovery_status.json',state)
        # The old controller writes its terminal state once its last finite
        # worker finishes. Until then the recovery has its own authoritative file.
        if not alive(recovery['legacy_controller_pid']):base.write_json(OUT/'run_status.json',state)
        if time.monotonic()-last_summary>300 or (complete and not jobs):
            base.summarize();last_summary=time.monotonic()
        if (complete or failed) and not jobs and not legacy:break
        time.sleep(10)
    (logs/'.active').unlink(missing_ok=True)
    if failed or not complete:raise SystemExit(1)


def launch():
    original=json.loads((OUT/'run_status.json').read_text())
    assert original['status'] in ['draining_after_failure','failed'] or (OUT/'recovery_manifest.json').exists()
    old=json.loads((OUT/'recovery_launch.json').read_text()) if (OUT/'recovery_launch.json').exists() else None
    if old and alive(old['controller_pid']):
        print(json.dumps(dict(already_running=True,**old)));return
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert base.sources()==manifest['source_sha256']
    config=dict(recovery_runner_sha256=base.digest(SCRIPT),method_source_sha256=manifest['source_sha256'],
        legacy_controller_pid=original['controller_pid'],legacy_draining_jobs=original.get('running',[]),
        reason='BLINK row 14 OOM during first IG backward on one 24GB GPU',
        blink_gpus_per_worker=2,pairs=[list(p) for p in PAIRS],
        attribution_adjustment='device transfer of last_hidden_state to lm_head.weight.device; original dtype and autograd preserved',
        original_resolution=True,original_50_steps=True,original_token_budgets=True,
        original_ratios=True,existing_rows_preserved=True)
    path=OUT/'recovery_manifest.json'
    if path.exists():
        previous=json.loads(path.read_text())
        assert previous['recovery_runner_sha256']==config['recovery_runner_sha256']
    else:base.write_json(path,config)
    snapshot=OUT/'sources/scripts'/SCRIPT.name
    snapshot.write_bytes(SCRIPT.read_bytes())
    logs=Path(tempfile.mkdtemp(prefix='codex-icml2027-gold-ig-transfer-recovery-',dir='/tmp'))
    (logs/'.active').touch()
    cmd=[str(base.PYTHON),str(SCRIPT),'controller','--logs',str(logs)]
    with (logs/'controller.log').open('a') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,PYTHONUNBUFFERED='1'),stdin=subprocess.DEVNULL,
                              stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(controller_pid=proc.pid,logs=str(logs),automatic_gpu_release=True)
    base.write_json(OUT/'recovery_launch.json',record)
    print(json.dumps(record))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['launch','controller','worker'])
    p.add_argument('--task',choices=base.TASKS)
    p.add_argument('--start',type=int)
    p.add_argument('--end',type=int)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--logs',type=Path)
    args=p.parse_args()
    if args.mode=='launch':launch()
    elif args.mode=='controller':controller(args.logs)
    else:worker(args)
