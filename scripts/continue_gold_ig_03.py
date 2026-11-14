"""Resume frozen transfer workers on GPUs 0 and 3; EmbSpatial then dual-GPU BLINK."""
import fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts import run_gold_ig_transfer as base
from scripts import resume_gold_ig_transfer as rec
OUT=base.OUTPUT; LOG=OUT/'continuation-20261111'; GPU={0,3}

def main():
    manifest,_=rec.verify(); LOG.mkdir(exist_ok=True)
    lock=(OUT/'recovery.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs={}; history=[]; last_summary=0; failed=False
    def stop(sig,frame):
        for p,_ in jobs.values(): p.terminate()
        for p,_ in jobs.values():
            try: p.wait(timeout=30)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        base.write_json(LOG/'status.json',{'status':'stopped','updated_at':time.strftime('%F %T')})
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop); signal.signal(signal.SIGINT,stop)
    def pending(task):
        n=manifest['counts'][task]
        return [(s,min(s+128,n)) for s in range(0,n,128) if any(not (OUT/'rows'/task/f'{i:05d}.json').exists() for i in range(s,min(s+128,n)))]
    while True:
        for pid,(p,info) in list(jobs.items()):
            code=p.poll()
            if code is not None:
                history.append(dict(info,exit_code=code)); del jobs[pid]
                if code: failed=True
        ep=pending('embspatial'); bp=pending('blink')
        active=[info for _,info in jobs.values()]
        def start(task,s,e,gpus):
            label=f'{task}-{s:05d}-{e:05d}'; log=LOG/f'{label}.log'
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
            cmd=[str(base.PYTHON),str(rec.SCRIPT),'worker','--task',task,'--start',str(s),'--end',str(e)]
            with log.open('a') as f:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            info=dict(task=task,start=s,end=e,gpus=gpus,pid=p.pid,log=str(log)); jobs[p.pid]=(p,info); active.append(info)
        if not failed:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            idle={int(a) for a,b,c in (line.split(',') for line in raw.splitlines()) if int(b)<512 and int(c)<5}&GPU
            idle-=set(g for j in active for g in j['gpus'])
            if ep:
                for gpu in sorted(idle):
                    candidate=next(((s,e) for s,e in ep if not any(j['task']=='embspatial' and j['start']==s for j in active)),None)
                    if candidate:start('embspatial',*candidate,[gpu])
            elif not active and bp and idle==GPU:
                start('blink',*bp[0],[0,3])
        counts={t:len(list((OUT/'rows'/t).glob('*.json'))) for t in base.TASKS}
        complete=all(counts[t]==manifest['counts'][t] for t in base.TASKS)
        status='complete' if complete and not jobs else ('failed' if failed and not jobs else ('draining_after_failure' if failed else 'running'))
        state=dict(status=status,updated_at=time.strftime('%F %T'),controller_pid=os.getpid(),completed_rows=counts,running=active,history=history,policy='0 and 3: finish EmbSpatial on individual GPUs, then BLINK sharded across both',frozen_source_verified=True)
        base.write_json(LOG/'status.json',state);base.write_json(OUT/'run_status.json',state)
        if time.monotonic()-last_summary>300 or status in ('complete','failed'):
            base.summarize();last_summary=time.monotonic()
        if status in ('complete','failed'): return 0 if complete else 1
        time.sleep(10)

if __name__=='__main__':
    if '--detach' in sys.argv:
        LOG.mkdir(exist_ok=True)
        with (LOG/'controller.log').open('a') as f:p=subprocess.Popen([str(base.PYTHON),__file__],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'controller_pid':p.pid,'log':str(LOG/'controller.log')}))
    else:sys.exit(main())
