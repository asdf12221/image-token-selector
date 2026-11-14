"""Wait for the smoke test, verify its baseline, then launch two GPU shards."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/image-text-mean-spinbench-20261111'
os.chdir(ROOT)
smoke=OUT/'smoke-host'

def run():
    for _ in range(720):
        paths=[smoke/f'percent_{p:03d}.jsonl' for p in (0,50,100)]
        if all(p.exists() and p.stat().st_size for p in paths): break
        try: os.kill(int(sys.argv[1]),0)
        except ProcessLookupError: raise RuntimeError('Smoke process exited before producing all three records')
        time.sleep(10)
    else: raise RuntimeError('Smoke test timed out')
    rows=[json.loads(p.read_text().splitlines()[0]) for p in paths]
    base=json.loads((ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl').open().readline())
    assert rows[0]['row_index']==base['row_index']==0 and rows[0]['prediction']==base['prediction'], 'Historical baseline mismatch'
    assert all(r['replaced_tokens']==r['prompt_tokens']*r['percent']//100 for r in rows)
    procs=[]
    for gpu,start,end in [(0,0,1370),(3,1370,2739)]:
        dest=OUT/f'gpu{gpu}'; dest.mkdir(exist_ok=True)
        env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1')
        log=(dest/'worker.log').open('a')
        proc=subprocess.Popen([str(ROOT/'.venv-vsibench/bin/python'),str(ROOT/'scripts/run_image_text_mean.py'),'--output',str(dest),'--start',str(start),'--end',str(end)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close(); procs.append({'gpu':gpu,'start':start,'end':end,'pid':proc.pid})
    (OUT/'launch.json').write_text(json.dumps({'status':'running','workers':procs,'smoke_baseline_match':True},indent=2)+'\n')
    print('Launched',procs,flush=True)

if __name__=='__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--detach':
        with (OUT/'controller.log').open('a') as log:
            p=subprocess.Popen([sys.executable, __file__, sys.argv[2]], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'controller_pid={p.pid}', flush=True)
        sys.exit(0)
    try: run()
    except Exception as e:
        (OUT/'launch.json').write_text(json.dumps({'status':'failed','error':repr(e)},indent=2)+'\n')
        raise
