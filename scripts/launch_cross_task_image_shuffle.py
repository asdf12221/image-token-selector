"""Launch isolated one-GPU workers and wait for all exit codes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/jingyue/icml2027/.venv-vsibench/bin/python'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpus',default='0,1,2,3');p.add_argument('--phase',choices=['screen','confirm'],default='screen')
    args=p.parse_args();gpus=[int(s)for s in args.gpus.split(',')]
    if not 1<=len(gpus)<=4 or len(set(gpus))!=len(gpus):
        p.error('Use one to four distinct GPUs, as requested by the user.')
    procs=[];handles=[];started=time.time()
    for worker,gpu in enumerate(gpus):
        log=args.output/f'{args.phase}_worker_{worker}.log';handle=log.open('a');handles.append(handle)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false')
        command=[PYTHON,str(ROOT/'scripts/run_cross_task_image_shuffle.py'),'worker',
                 '--output',str(args.output.resolve()),'--phase',args.phase,'--worker',str(worker),'--workers',str(len(gpus))]
        process=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
        procs.append(dict(process=process,gpu=gpu,worker=worker,log=str(log)))
    while True:
        status=dict(phase=args.phase,elapsed_seconds=time.time()-started,workers=[dict(worker=r['worker'],gpu=r['gpu'],pid=r['process'].pid,returncode=r['process'].poll(),log=r['log'])for r in procs])
        dest=args.output/f'{args.phase}_launcher.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(dest)
        if all(r['returncode']is not None for r in status['workers']):break
        time.sleep(5)
    for h in handles:h.close()
    print(json.dumps(status,indent=2),flush=True)
    sys.exit(0 if all(r['returncode']==0 for r in status['workers']) else 1)


if __name__=='__main__':main()
