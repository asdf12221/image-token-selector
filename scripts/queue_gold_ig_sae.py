"""Run the Gold-IG SAE pilot on the first fully idle GPU."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/gold-ig-sae-spinbench-20261112';OUT.mkdir(parents=True,exist_ok=True)
def write(obj):
 obj['updated_at']=time.strftime('%F %T');p=OUT/'status.tmp';p.write_text(json.dumps(obj,indent=2)+'\n');p.replace(OUT/'status.json')
def main():
 while True:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  idle=[int(a) for a,b,c in (x.split(',') for x in raw.splitlines()) if int(b)<512 and int(c)<5]
  if idle:break
  write(dict(status='waiting_for_idle_gpu',reason='all GPUs have existing work'));time.sleep(60)
 gpu=idle[0];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1');py=str(ROOT/'.venv-vsibench/bin/python')
 with (OUT/'worker.log').open('a') as log:
  proc=subprocess.Popen([py,str(ROOT/'scripts/analyze_gold_ig_sae.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  while proc.poll() is None:
   progress=json.loads((OUT/'progress.json').read_text()) if (OUT/'progress.json').exists() else None
   write(dict(status='running',gpu=gpu,pid=proc.pid,progress=progress));time.sleep(30)
  if proc.returncode:write(dict(status='failed',gpu=gpu,exit_code=proc.returncode,log=str(OUT/'worker.log')));return
  plot=subprocess.run([py,str(ROOT/'scripts/plot_gold_ig_sae_examples.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  write(dict(status='complete' if plot.returncode==0 else 'failed',gpu=gpu,plot_exit_code=plot.returncode))
if __name__=='__main__':
 if '--detach' in sys.argv:
  with (OUT/'controller.log').open('a') as log:p=subprocess.Popen([sys.executable,__file__],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  print(json.dumps({'controller_pid':p.pid}))
 else:
  try:main()
  except Exception as e:write(dict(status='failed',error=repr(e)));raise
