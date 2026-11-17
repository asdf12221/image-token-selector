"""Add missing shards without changing sources used by live workers."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.launch_full_preprojector_gold_ig import idle_gpus
from scripts.run_visual_ig_ablation import write_json
from scripts.run_full_preprojector_gold_ig import sha
OUT=ROOT/'results/full-preprojector-gold-ig-20261117'


def main():
    lock=(OUT/'recovery.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((OUT/'manifest.json').read_text())
    for source,digest in manifest['sources'].items():assert sha(ROOT/source)==digest,source
    started=time.monotonic();processes={};handles=[];records={};failed=False
    def status(phase,**kwargs):
        write_json(OUT/'recovery.json',dict(phase=phase,updated_at=time.strftime('%F %T'),
            elapsed_seconds=time.monotonic()-started,max_simultaneous_gpus=4,**kwargs))
    try:
        while True:
            old=json.loads((OUT/'launcher.json').read_text());prior={w['worker']:w for w in old['workers']}
            pending=[];live=[];merged=[]
            for worker in range(4):
                if worker in processes:
                    w=records[worker];w['returncode']=processes[worker].poll()
                    if w['returncode']is None:live.append(w)
                    elif w['returncode']!=0:failed=True
                else:
                    w=prior[worker]
                    if w.get('pid')and w['returncode']is None:live.append(w)
                    elif w['returncode']!=0:pending.append(worker)
                merged.append(dict(w))
            reserved={w['gpu']for w in live};free,inventory=idle_gpus([0,1,2,3],reserved)
            if not failed:
                for gpu in free:
                    if not pending:break
                    worker=pending.pop(0);log=OUT/f'worker_{worker}.log';handle=log.open('a');handles.append(handle)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false')
                    command=[sys.executable,str(ROOT/'scripts/run_full_preprojector_gold_ig_recovery.py'),'worker','--output',str(OUT),
                        '--after',str(ROOT/'results/cross-task-image-shuffle-20261116'),'--worker',str(worker),'--workers','4']
                    process=subprocess.Popen(command,env=env,stdout=handle,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
                    processes[worker]=process;records[worker]=dict(worker=worker,gpu=gpu,pid=process.pid,returncode=None,log=str(log))
                    merged[worker]=dict(records[worker]);live.append(records[worker])
                    print('RECOVERY_START',worker,gpu,process.pid,flush=True)
            status('failed'if failed else'running'if live else'waiting_for_free_gpus'if pending else'workers_complete',
                workers=merged,pending_workers=pending,free_memory_mib={g:inventory[g]['free_mib']for g in range(4)})
            if failed:raise RuntimeError('Recovery worker failed; inspect worker logs. Existing workers left running.')
            if not live and not pending:break
            time.sleep(15)
        # The old launcher must observe its original workers exit and its parent
        # must record failure before the final merged state replaces launcher.json.
        while json.loads((OUT/'queue.json').read_text())['phase']!='failed':
            status('waiting_for_original_queue_exit',workers=merged);time.sleep(5)
        write_json(OUT/'launcher_before_precision_recovery.json',json.loads((OUT/'launcher.json').read_text()))
        assert all(w['returncode']==0 for w in merged)
        write_json(OUT/'launcher.json',dict(phase='complete',updated_at=time.strftime('%F %T'),
            elapsed_seconds=time.monotonic()-started,workers=merged,recovery='precision-recovery-amendment.json'))
        status('report_and_eos_audit',workers=merged)
        with(OUT/'recovery_report.log').open('a')as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/report_full_preprojector_gold_ig_recovery.py'),
                '--output',str(OUT),'--require-complete'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert json.loads((OUT/'completion.json').read_text())['complete']
        status('complete',workers=merged)
        write_json(OUT/'queue.json',dict(phase='complete',updated_at=time.strftime('%F %T'),
            completion=str(OUT/'completion.json'),recovery=str(OUT/'recovery.json'),max_simultaneous_gpus=4,gpus=[0,1,2,3]))
    except Exception as exc:
        status('failed',error=repr(exc));raise
    finally:
        for handle in handles:handle.close()


if __name__=='__main__':main()
