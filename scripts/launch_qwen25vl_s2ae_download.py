"""Launch persistent, resumable Qwen2.5-VL S2AE download."""
import json,os,subprocess
from pathlib import Path
r=Path(__file__).resolve().parents[1];out=r/'models/SAE-Qwen2.5-VL-7B-Instruct-S2AE';out.mkdir(parents=True,exist_ok=True)
with (out/'download.log').open('a') as f:p=subprocess.Popen([str(r/'.venv-vsibench/bin/python'),str(r/'scripts/download_qwen25vl_s2ae.py')],cwd=r,env=dict(os.environ,PYTHONUNBUFFERED='1'),stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(out/'download_launch.json').write_text(json.dumps({'pid':p.pid,'log':str(out/'download.log')},indent=2)+'\n');print(json.dumps({'pid':p.pid}))
