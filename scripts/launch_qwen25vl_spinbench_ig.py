"""Validate Qwen2.5-VL IG, then run three disjoint SpinBench shards."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_qwen25vl_spinbench_ig import OUT,setup,write
PYTHON=ROOT/'.venv-vsibench/bin/python';RUN=ROOT/'scripts/run_qwen25vl_spinbench_ig.py';GPUS={0,1,3}
def summarize():
 data=[json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))] if (OUT/'rows').exists() else []
 assert len({r['row_index'] for r in data})==len(data)
 groups={};base=sum(bool(r['baseline']['score']['correct']) for r in data)
 for r in data:
  b=bool(r['baseline']['score']['correct']);assert len(r['conditions'])==15
  for c in r['conditions']:
   key=(c['target'],c['keep_percent']);g=groups.setdefault(key,dict(target=key[0],keep_percent=key[1],count=0,correct=0,gained=0,lost=0));v=bool(c['score']['correct']);g['count']+=1;g['correct']+=v;g['gained']+=not b and v;g['lost']+=b and not v
 for g in groups.values():g['accuracy']=g['correct']/g['count'];g['delta_pp']=100*(g['correct']-base)/g['count']
 write(OUT/'summary.json',dict(updated_at=time.strftime('%F %T'),completed=len(data),expected=2739,complete=len(data)==2739,baseline_correct=base,baseline_accuracy=base/len(data) if data else None,groups=list(groups.values()),warning='Gold target uses the answer label; partial rows are not a representative random sample.'))
 return len(data)
def controller():
 import fcntl
 setup();lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 jobs={};phase='smoke';history=[];failed=False;last=0;pending=[(0,913),(913,1826),(1826,2739)]
 def stop(sig,frame):
  for p,_ in jobs.values():p.terminate()
  for p,_ in jobs.values():
   try:p.wait(timeout=30)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  summarize();write(OUT/'status.json',dict(status='stopped',updated_at=time.strftime('%F %T')));raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 def launch(gpu,smoke=False,start=0,end=2739):
  label='smoke' if smoke else f'{start:04d}-{end:04d}';log=OUT/'logs'/f'{label}.log';log.parent.mkdir(exist_ok=True)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',PYTORCH_ALLOC_CONF='expandable_segments:True')
  cmd=[str(PYTHON),str(RUN),'--label',label,'--start',str(start),'--end',str(end)]+(['--smoke'] if smoke else [])
  with log.open('a') as f:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
  jobs[p.pid]=(p,dict(pid=p.pid,gpu=gpu,label=label,start=start,end=end,smoke=smoke,log=str(log)))
 while True:
  for pid,(p,info) in list(jobs.items()):
   code=p.poll()
   if code is None:continue
   del jobs[pid];history.append(dict(info,exit_code=code))
   if code:failed=True
   elif info['smoke']:
    assert all((OUT/'smoke'/f'{i:05d}.json').exists() for i in (0,238,2619));phase='full'
  if not failed:
   raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
   idle={int(x[0]) for line in raw.splitlines() if len(x:=line.split(','))==3 and int(x[1])<512 and int(x[2])<5}&GPUS
   idle-={info['gpu'] for _,info in jobs.values()}
   if phase=='smoke' and not jobs and idle:launch(min(idle),smoke=True)
   elif phase=='full':
    for gpu in sorted(idle):
     if not pending:break
     start,end=pending.pop(0);launch(gpu,start=start,end=end)
  if time.monotonic()-last>120 or (not jobs and (failed or (phase=='full' and not pending))):
   completed=summarize();last=time.monotonic()
  else:completed=len(list((OUT/'rows').glob('*.json'))) if (OUT/'rows').exists() else 0
  status=('failed' if failed and not jobs else 'draining_after_failure') if failed else ('complete' if completed==2739 and not jobs else phase)
  write(OUT/'status.json',dict(status=status,updated_at=time.strftime('%F %T'),controller_pid=os.getpid(),completed_rows=completed,expected=2739,running=[info for _,info in jobs.values()],pending_shards=pending,history=history))
  if status in ('complete','failed'):return
  time.sleep(15)
if __name__=='__main__':
 if '--detach' in sys.argv:
  OUT.mkdir(parents=True,exist_ok=True)
  with (OUT/'controller.log').open('a') as f:p=subprocess.Popen([str(PYTHON),__file__],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  print(json.dumps({'controller_pid':p.pid}))
 else:
  try:controller()
  except Exception as e:write(OUT/'status.json',dict(status='controller_failed',updated_at=time.strftime('%F %T'),error=repr(e)));raise
