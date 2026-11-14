"""Schedule reference-protocol jobs on idle GPUs; retry OOM with model sharding."""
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
from evaluation.protocols import TASKS
from scripts.run_official_evaluation import atomic_json
from scripts.summarize_model_comparison import update as update_comparison


def gpu_state():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    memory={}; ids={}
    for line in lines:
        index,uid,used=[x.strip() for x in line.split(',')];memory[index]=int(used);ids[uid]=index
    lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True).splitlines()
    occupied=set()
    for line in lines:
        parts=[x.strip() for x in line.split(',')]
        if len(parts)==2 and parts[0] in ids and parts[1].isdigit(): occupied.add(ids[parts[0]])
    return memory,occupied


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
    except (OSError,IndexError):return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',default='cambrians,qwen3_5')
    p.add_argument('--tasks',default=','.join(TASKS))
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    p.add_argument('--output',type=Path,default=ROOT/'results/official-aligned-20261024')
    p.add_argument('--tmp',type=Path)
    p.add_argument('--interval',type=int,default=20)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'supervisor.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('This campaign already has a supervisor')
    pool=args.gpus.split(',');state_path=args.output/'campaign_status.json'
    old=json.loads(state_path.read_text()) if state_path.exists() else None
    tmp=args.tmp or (Path(old['tmp']) if old else Path(tempfile.mkdtemp(prefix='codex-icml2027-official-eval-',dir='/tmp')))
    (tmp/'logs').mkdir(parents=True,exist_ok=True);(tmp/'.active').touch()
    (args.output/'supervisor.pid').write_text(str(os.getpid())+'\n')
    models=args.models.split(',');tasks=args.tasks.split(',')
    if set(models)-{'cambrians','qwen3_5'}: raise SystemExit('Unknown models')
    if set(tasks)-set(TASKS):raise SystemExit('Unknown tasks')
    active=[];finished=[];queue=[];paused=[];processes={}
    last_comparison_update=0;comparison_error=None
    if old:
        finished=old.get('finished',[]);queue=old.get('queued',[]);paused=old.get('paused',[])
        for job in old.get('active',[]):
            if alive(job['pid']):active.append(job)
            else: queue.insert(0,{k:v for k,v in job.items() if k not in ['pid','gpus','log','started_at']})
    known={j['id'] for j in finished+queue+active+paused}
    for task in tasks:
        for model in models:
            jid=f'{model}:{task}'
            if jid in known:continue
            # Previously observed OOM jobs start with two GPUs.
            multi=task in ['vsibench','ssi_bench','spatialqa','perceptionbench']
            queue.append({'id':jid,'model':model,'task':task,'gpu_count':2 if multi else 1,'attempt':0})
    print('Campaign',args.output,'temporary files',tmp,flush=True)
    while True:
        for job in active[:]:
            proc=processes.get(job['pid'])
            code=proc.poll() if proc else (None if alive(job['pid']) else 1)
            if code is None:continue
            log=Path(job['log']).read_text(errors='replace')[-30000:]
            out=args.output/job['model']/job['task']
            summary=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
            active.remove(job)
            # Adopted workers have no Popen exit status after a supervisor restart.
            # A complete, atomically written summary is their success receipt.
            inferred=proc is None and bool(summary.get('complete'))
            if inferred: code=0
            done={**job,'exit_code':code,'finished_at':time.strftime('%F %T'),'exit_code_inferred_from_summary':inferred}
            if code==0 and summary.get('complete'):
                done['status']=summary['status'];finished.append(done)
                print('Complete',job['id'],summary.get('metrics'),flush=True)
            elif code==42 or 'CUDA out of memory' in log or 'torch.OutOfMemoryError' in log:
                if job['gpu_count']<len(pool):
                    count=min(len(pool),max(2,job['gpu_count']*2))
                    retry={k:v for k,v in job.items() if k not in ['pid','gpus','log','started_at']}
                    retry.update(gpu_count=count,last_error='oom',last_log=job['log'])
                    queue.insert(0,retry)
                    print('OOM: resume',job['id'],'with',count,'GPUs',flush=True)
                else:
                    done['status']='failed_oom_at_max_gpus';finished.append(done)
            else:
                done['status']='failed';done['error_tail']=log[-3000:];finished.append(done)
                print('FAILED',job['id'],'see',job['log'],flush=True)
        memory,occupied=gpu_state()
        reserved={g for j in active for g in j['gpus']}
        free=[g for g in pool if g not in reserved and g not in occupied and memory.get(g,99999)<512]
        while queue:
            job=queue[0]
            # Reserve freed cards for the first multi-card retry, preventing starvation.
            if len(free)<job['gpu_count']:break
            queue.pop(0);chosen=free[:job['gpu_count']];free=free[job['gpu_count']:]
            job['attempt']+=1
            log_path=tmp/'logs'/f"{job['model']}-{job['task']}-attempt{job['attempt']}.log"
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(chosen),TMPDIR=str(tmp),
                     HF_HOME=str(ROOT/'models/vision-cache'),
                     HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',WANDB_MODE='disabled',
                     PYTORCH_ALLOC_CONF='expandable_segments:True',
                     TORCH_HOME=str(tmp/'cache/torch'),TRITON_CACHE_DIR=str(tmp/'cache/triton'),
                     PYTHONPATH=str(ROOT/'third_party/cambrian-s'))
            python=ROOT/('.venv-cambrians-official/bin/python' if job['model']=='cambrians' else '.venv-vsibench/bin/python')
            entry=('scripts/run_parallel_vsibench.py' if job.get('execution_strategy')=='video_data_parallel'
                   else 'scripts/run_qwen_matched_vsibench.py' if job['model']=='qwen3_5' and job['task']=='vsibench'
                   else 'scripts/run_official_evaluation.py')
            command=[str(python),'-u',str(ROOT/entry),
                     '--model',job['model'],'--task',job['task'],'--output',str(args.output/job['model']/job['task'])]
            with log_path.open('w') as stream:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            processes[proc.pid]=proc
            active.append({**job,'pid':proc.pid,'gpus':chosen,'log':str(log_path),'started_at':time.strftime('%F %T')})
            print('Start',job['id'],'GPUs',chosen,'pid',proc.pid,flush=True)
        state={'updated_at':time.strftime('%F %T'),'supervisor_pid':os.getpid(),'tmp':str(tmp),
               'active':active,'queued':queue,'finished':finished,'paused':paused,
               'status':'running' if active or queue else 'paused' if paused else 'complete_with_failures' if any(j['status'].startswith('failed') for j in finished) else 'complete'}
        if time.monotonic()-last_comparison_update>=60 or not active and not queue:
            try:
                update_comparison(args.output);comparison_error=None
            except Exception as exc:
                comparison_error=f'{type(exc).__name__}: {exc}'
                print('Comparison report error:',comparison_error,flush=True)
            last_comparison_update=time.monotonic()
        state['comparison_report_error']=comparison_error
        atomic_json(state_path,state)
        if not active and not queue:
            (tmp/'.active').unlink(missing_ok=True)
            print('Campaign drained',state['status'],flush=True);return
        time.sleep(args.interval)


if __name__=='__main__':main()
