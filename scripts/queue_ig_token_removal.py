"""Wait for an unused GPU, verify exact retained baseline, then run removal campaign."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/visual-ig-token-removal-spinbench-20261112';PYTHON=ROOT/'.venv-vsibench/bin/python';RUN=ROOT/'scripts/run_ig_token_removal.py';OUT.mkdir(parents=True,exist_ok=True)
def write(d):
 d.update(updated_at=time.strftime('%F %T'));p=OUT/'status.tmp';p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');p.replace(OUT/'status.json')
def main():
 while True:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  idle=[int(a) for a,b,c in (x.split(',') for x in raw.splitlines()) if int(a) in (0,3) and int(b)<512 and int(c)<5]
  if idle:break
  write(dict(status='waiting_for_idle_gpu',allowed_gpus=[0,3],reason='waiting for prior workers to release GPU memory'));time.sleep(10)
 gpu=idle[0];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1')
 for stage in ('smoke','full'):
  dest=OUT/stage; cmd=[str(PYTHON),str(RUN),'--output',str(dest)]
  if stage=='smoke':cmd+=['--smoke','--start','0','--end','4']
  with (OUT/f'{stage}.log').open('a') as log:
   proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   while proc.poll() is None:
    rows=len(list((dest/'rows').glob('*.json'))) if (dest/'rows').exists() else 0
    write(dict(status=stage,gpu=gpu,pid=proc.pid,completed_rows=rows,expected_rows=4 if stage=='smoke' else 2739));time.sleep(30)
  if proc.returncode:
   write(dict(status='failed',stage=stage,gpu=gpu,exit_code=proc.returncode,log=str(OUT/f'{stage}.log')));return proc.returncode
 write(dict(status='complete',gpu=gpu,completed_rows=2739));return 0
if __name__=='__main__':
 if '--detach' in sys.argv:
  with (OUT/'controller.log').open('a') as f:p=subprocess.Popen([sys.executable,__file__],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  print(json.dumps({'controller_pid':p.pid}))
 else:
  try:sys.exit(main())
  except Exception as e:write(dict(status='failed',error=repr(e)));raise
