"""Wait for the preceding full-data inference/audit, then run patch-region IG."""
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
from scripts.launch_full_preprojector_gold_ig import idle_gpus
from scripts.run_patch_embedding_region_ig import sha,verify
OUT=ROOT/'results/patch-embedding-region-ig-20261118'


def predecessor_ready(path):
    complete=path/'completion.json'
    if complete.exists()and json.loads(complete.read_text()).get('complete'):
        return dict(inference_and_audit_finished=True,complete_without_generation_anomalies=True,
            evidence=str(complete),evidence_sha256=sha(complete))
    summary=path/'summary.json';launcher=path/'launcher.json';recovery=path/'recovery.json'
    if not all(f.exists()for f in [summary,launcher,recovery]):return None
    s=json.loads(summary.read_text());launch=json.loads(launcher.read_text());r=json.loads(recovery.read_text())
    if not(s.get('coverage_complete')and s.get('completed')==2739 and s.get('outputs')==21912):return None
    if not all(w['returncode']==0 for w in launch['workers']):return None
    if r.get('phase')not in ['failed','complete']:return None
    m=json.loads((path/'manifest.json').read_text())
    expected=m['sources']['scripts/report_full_preprojector_gold_ig_recovery.py']
    assert s['source_sha256']==expected
    if not s.get('complete')and s.get('truncated_outputs',0)==0:return None
    return dict(inference_and_audit_finished=True,complete_without_generation_anomalies=bool(s['complete']),
        predecessor_truncated_outputs=s.get('truncated_outputs',0),
        explanation='Preceding full inference and structural audit finished; any non-EOS answers remain explicitly unresolved in its report and do not become complete by launching this next experiment.',
        evidence=str(summary),evidence_sha256=sha(summary))


def main():
    OUT.mkdir(parents=True,exist_ok=True);lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic();handles=[]
    def status(phase,**kwargs):write_json(OUT/'queue.json',dict(phase=phase,updated_at=time.strftime('%F %T'),
        elapsed_seconds=time.monotonic()-started,max_simultaneous_gpus=4,gpus=[0,1,2,3],**kwargs))
    def run(mode):
        with(OUT/'queue.log').open('a')as log:
            subprocess.run([sys.executable,str(ROOT/'scripts/run_patch_embedding_region_ig.py'),mode,'--output',str(OUT)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        if not(OUT/'manifest.json').exists():status('setup');run('setup')
        manifest=json.loads((OUT/'manifest.json').read_text());verify(manifest)
        if(OUT/'completion.json').exists():status('complete');return
        if(OUT/'launcher.json').exists():raise RuntimeError('Existing patch launcher requires explicit recovery; refusing duplicate inference')
        predecessor=Path(manifest['prerequisite'])
        while True:
            release=predecessor_ready(predecessor)
            if release:break
            status('waiting_for_full_inference_and_audit',predecessor=str(predecessor))
            time.sleep(15)
        write_json(OUT/'dependency_release.json',release)
        pending=list(range(4));processes={};workers=[dict(worker=i,gpu=None,pid=None,returncode=None,log=str(OUT/f'worker_{i}.log'))for i in range(4)]
        while True:
            for i,process in processes.items():workers[i]['returncode']=process.poll()
            failed=any(w['returncode']not in [None,0]for w in workers)
            reserved={w['gpu']for w in workers if w['pid']and w['returncode']is None}
            free,inventory=idle_gpus([0,1,2,3],reserved)
            if not failed:
                for gpu in free:
                    if not pending:break
                    i=pending.pop(0);handle=Path(workers[i]['log']).open('a');handles.append(handle)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='3',TOKENIZERS_PARALLELISM='false')
                    process=subprocess.Popen([sys.executable,str(ROOT/'scripts/run_patch_embedding_region_ig.py'),'worker',
                        '--output',str(OUT),'--worker',str(i),'--workers','4'],cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                    processes[i]=process;workers[i].update(gpu=gpu,pid=process.pid)
                    print('PATCH_START',i,gpu,process.pid,flush=True)
            active=any(w['pid']and w['returncode']is None for w in workers)
            state=dict(workers=workers,pending_workers=pending,updated_at=time.strftime('%F %T'),max_simultaneous_gpus=4,
                free_memory_mib={g:inventory[g]['free_mib']for g in range(4)})
            write_json(OUT/'launcher.json',state)
            status('worker_failed'if failed else'running'if active else'waiting_for_free_gpus'if pending else'workers_complete',
                workers=workers,pending_workers=pending,free_memory_mib=state['free_memory_mib'])
            if failed:raise RuntimeError('Patch worker failed; preserve its logs and leave other workers running')
            if not pending and not active:break
            time.sleep(15)
        status('report_spatial_and_answer_audit');run('report')
        summary=json.loads((OUT/'summary.json').read_text());status('complete'if summary['complete']else'finished_with_generation_anomalies',summary=str(OUT/'summary.json'))
    except Exception as exc:status('failed',error=repr(exc));raise
    finally:
        for handle in handles:handle.close()


if __name__=='__main__':main()
