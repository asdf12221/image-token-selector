"""Launch the resumable text-only SpinBench evaluator on GPU 3."""
import json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/spinbench-text-only-20261112';OUT.mkdir(parents=True,exist_ok=True)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',PYTHONUNBUFFERED='1')
with (OUT/'worker.log').open('a') as f:
 p=subprocess.Popen([str(ROOT/'.venv-vsibench/bin/python'),str(ROOT/'scripts/run_spinbench_text_only.py')],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(OUT/'launch.json').write_text(json.dumps({'pid':p.pid,'gpu':3,'log':str(OUT/'worker.log')},indent=2)+'\n')
print(json.dumps({'pid':p.pid,'gpu':3}))
