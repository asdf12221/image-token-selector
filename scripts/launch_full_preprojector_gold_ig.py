"""Schedule fixed full-data shards on idle GPUs, with at most four workers."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def idle_gpus(allowed,reserved):
    query=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    values={}
    for line in query.splitlines():
        index,uuid,free=[x.strip()for x in line.split(',')]
        values[int(index)]={'uuid':uuid,'free_mib':int(free)}
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    occupied={line.split(',')[0].strip()for line in apps.splitlines()if ','in line}
    return [gpu for gpu in allowed if gpu not in reserved and values[gpu]['free_mib']>=23000 and values[gpu]['uuid']not in occupied],values


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--after',type=Path,required=True);parser.add_argument('--gpus',default='0,1,2,3')
    args=parser.parse_args();args.output=args.output.resolve();gpus=[int(x)for x in args.gpus.split(',')]
    assert 1<=len(gpus)<=4 and len(set(gpus))==len(gpus)and set(gpus)<=set(range(4))
    lock=(args.output/'launcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((args.after/'completion.json').read_text())['complete']
    for phase in ['screen','confirm']:
        state=json.loads((args.after/f'{phase}_launcher.json').read_text());assert all(x['returncode']==0 for x in state['workers'])
    manifest=json.loads((args.output/'manifest.json').read_text());total_workers=len(gpus)
    from scripts.run_full_preprojector_gold_ig import sha
    for source,digest in manifest['sources'].items():assert sha(ROOT/source)==digest,source
    state_path=args.output/'launcher.json'
    if state_path.exists():
        old=json.loads(state_path.read_text())
        for w in old['workers']:
            pid=w.get('pid')
            if pid and w['returncode']is None:
                try:os.kill(pid,0)
                except ProcessLookupError:pass
                else:raise RuntimeError(f'Existing worker PID {pid} is alive; refusing duplicate launch')
        write_json(args.output/f'launcher_previous_{time.time_ns()}.json',old)
    pending=[];workers=[];handles=[];started=time.monotonic()
    for worker in range(total_workers):
        shard=manifest['plan'][worker::total_workers]
        done=all((args.output/'rows'/f'{item["row_index"]:05d}.json').exists()for item in shard)
        workers.append(dict(worker=worker,gpu=None,pid=None,returncode=0 if done else None,log=str(args.output/f'worker_{worker}.log')))
        if not done:pending.append(worker)
    running={}
    while True:
        for worker,process in list(running.items()):
            code=process.poll()
            if code is not None:
                workers[worker]['returncode']=code;del running[worker]
        failed=any(w['returncode']not in [None,0]for w in workers)
        reserved={workers[w]['gpu']for w in running}
        free,inventory=idle_gpus(gpus,reserved)
        if not failed:
            for gpu in free:
                if not pending:break
                worker=pending.pop(0);handle=Path(workers[worker]['log']).open('a');handles.append(handle)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false')
                command=[sys.executable,str(ROOT/'scripts/run_full_preprojector_gold_ig.py'),'worker','--output',str(args.output),
                    '--after',str(args.after.resolve()),'--worker',str(worker),'--workers',str(total_workers)]
                process=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
                running[worker]=process;workers[worker].update(gpu=gpu,pid=process.pid)
                print(f'START worker={worker} gpu={gpu} pid={process.pid}',flush=True)
        status=dict(phase='failed'if failed else'running'if running else'waiting_for_free_gpus'if pending else'complete',
            updated_at=time.strftime('%F %T'),elapsed_seconds=time.monotonic()-started,max_simultaneous_gpus=4,
            allowed_gpus=gpus,pending_workers=pending,free_memory_mib={g:inventory[g]['free_mib']for g in gpus},workers=workers)
        write_json(state_path,status)
        if not running and(failed or not pending):break
        time.sleep(15)
    for handle in handles:handle.close()
    print(json.dumps(status,indent=2),flush=True)
    sys.exit(0 if all(x['returncode']==0 for x in workers)else 1)


if __name__=='__main__':main()
