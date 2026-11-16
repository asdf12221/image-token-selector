"""Run the post-shuffle Gold-IG control on at most four GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--after',type=Path,required=True);parser.add_argument('--gpus',default='0,1,2,3')
    args=parser.parse_args();gpus=[int(x)for x in args.gpus.split(',')]
    assert 1<=len(gpus)<=4 and len(set(gpus))==len(gpus)and set(gpus)<=set(range(4))
    assert json.loads((args.after/'completion.json').read_text())['complete']
    for phase in ['screen','confirm']:
        state=json.loads((args.after/f'{phase}_launcher.json').read_text())
        assert all(x['returncode']==0 for x in state['workers'])
    assert not(args.output/'launcher.json').exists(),'Inspect existing launch before restarting'
    workers=[];handles=[];started=time.monotonic()
    for worker,gpu in enumerate(gpus):
        log=args.output/f'worker_{worker}.log';handle=log.open('a');handles.append(handle)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false')
        command=[sys.executable,str(ROOT/'scripts/run_preprojector_gold_ig.py'),'worker','--output',str(args.output.resolve()),
            '--after',str(args.after.resolve()),'--worker',str(worker),'--workers',str(len(gpus))]
        process=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
        workers.append(dict(process=process,gpu=gpu,worker=worker,log=str(log)))
    while True:
        status=dict(elapsed_seconds=time.monotonic()-started,workers=[dict(worker=x['worker'],gpu=x['gpu'],pid=x['process'].pid,
            returncode=x['process'].poll(),log=x['log'])for x in workers])
        path=args.output/'launcher.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(path)
        if all(x['returncode']is not None for x in status['workers']):break
        time.sleep(5)
    for handle in handles:handle.close()
    print(json.dumps(status,indent=2),flush=True)
    sys.exit(0 if all(x['returncode']==0 for x in status['workers'])else 1)


if __name__=='__main__':main()
