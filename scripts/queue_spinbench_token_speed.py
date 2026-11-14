"""Wait for an idle GPU and run the matched token speed benchmark."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/spinbench-inference-speed-20261112';OUT.mkdir(parents=True,exist_ok=True)
def write(x):
 x['updated_at']=time.strftime('%F %T');p=OUT/'status.tmp';p.write_text(json.dumps(x,indent=2)+'\n');p.replace(OUT/'status.json')
def main():
 while True:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  idle=[int(a) for a,b,c in (x.split(',') for x in raw.splitlines()) if int(b)<512 and int(c)<5]
  if idle:break
  write(dict(status='waiting_for_idle_gpu'));time.sleep(60)
 gpu=idle[0];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1')
 with (OUT/'worker.log').open('a') as log:
  p=subprocess.Popen([str(ROOT/'.venv-vsibench/bin/python'),str(ROOT/'scripts/benchmark_spinbench_token_speed.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  while p.poll() is None:
   done=len(list((OUT/'rows').glob('*.json'))) if (OUT/'rows').exists() else 0
   write(dict(status='running',gpu=gpu,pid=p.pid,completed_rows=done));time.sleep(30)
 write(dict(status='complete' if p.returncode==0 else 'failed',gpu=gpu,exit_code=p.returncode,log=str(OUT/'worker.log')))
if __name__=='__main__':
 if '--detach' in sys.argv:
  with (OUT/'controller.log').open('a') as f:p=subprocess.Popen([sys.executable,__file__],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  print(json.dumps({'controller_pid':p.pid}))
 else:
  try:main()
  except Exception as e:write(dict(status='failed',error=repr(e)));raise
