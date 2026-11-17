"""Finish shuffle screening/confirmation, then run the user's queued projector control."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shuffle-output',type=Path,default=ROOT/'results/cross-task-image-shuffle-20261116')
    parser.add_argument('--ig-output',type=Path,default=ROOT/'results/preprojector-gold-ig-20261116')
    parser.add_argument('--resume-confirmation',action='store_true',help='Reuse the audited screening and existing frozen confirmation plan.')
    args=parser.parse_args();shuffle=args.shuffle_output.resolve();ig=args.ig_output.resolve()
    lock=(shuffle/'continuation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status_path=shuffle/'continuation.json';started=time.monotonic()
    def status(phase,**kwargs):
        state=dict(phase=phase,elapsed_seconds=time.monotonic()-started,max_simultaneous_gpus=4,gpus=[0,1,2,3],
            updated_at=time.strftime('%F %T'),**kwargs)
        tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(status_path)
    def run(script,*arguments):
        command=[sys.executable,str(ROOT/'scripts'/script),*map(str,arguments)]
        print('RUN',script,' '.join(map(str,arguments)),flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
    def wait_for_gpus(next_phase):
        while True:
            query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            available={int(row.split(',')[0]):int(row.split(',')[1])for row in query.splitlines()}
            free={gpu:available[gpu]for gpu in [0,1,2,3]}
            if all(value>=23000 for value in free.values()):return
            status('waiting_for_free_gpus',next_phase=next_phase,free_memory_mib=free,minimum_free_mib=23000)
            time.sleep(30)
    try:
        status('waiting_for_existing_screen_workers')
        while True:
            state=json.loads((shuffle/'screen_launcher.json').read_text())
            if all(w['returncode']is not None for w in state['workers']):
                assert all(w['returncode']==0 for w in state['workers']),state
                break
            status('waiting_for_existing_screen_workers',screen_workers=state['workers'])
            time.sleep(10)
        if args.resume_confirmation:
            audit=json.loads((shuffle/'screen_audit.json').read_text())
            assert audit['complete']and audit['passed'],audit
            selection=json.loads((shuffle/'confirmation_selection.json').read_text())
            assert hashlib.sha256((shuffle/'confirm_plan.json').read_bytes()).hexdigest()==selection['plan_sha256']
            assert hashlib.sha256((shuffle/'manifest.json').read_bytes()).hexdigest()==selection['screen_manifest_sha256']
            previous=json.loads((shuffle/'confirm_launcher.json').read_text())
            assert all(w['returncode']is not None for w in previous['workers']),'Confirmation launcher is still active'
        else:
            status('screen_report_and_score_audit')
            run('report_cross_task_image_shuffle.py','--output',shuffle,'--phase','screen','--require-complete','--plot')
            run('audit_cross_task_image_shuffle.py','--output',shuffle,'--phase','screen','--require-complete')
            status('prepare_independent_confirmation')
            assert not(shuffle/'confirm_plan.json').exists(),'Inspect an existing confirmation plan before re-running continuation'
            run('prepare_image_shuffle_confirmation.py','--output',shuffle)
        wait_for_gpus('confirmation_four_gpus')
        status('confirmation_four_gpus')
        run('launch_cross_task_image_shuffle.py','--output',shuffle,'--gpus','0,1,2,3','--phase','confirm')
        status('confirmation_report_and_score_audit')
        run('report_cross_task_image_shuffle.py','--output',shuffle,'--phase','confirm','--require-complete','--plot')
        run('audit_cross_task_image_shuffle.py','--output',shuffle,'--phase','confirm','--require-complete')
        run('finalize_cross_task_image_shuffle.py','--output',shuffle)
        status('preprojector_setup')
        run('run_preprojector_gold_ig.py','setup','--output',ig)
        wait_for_gpus('preprojector_four_gpus')
        status('preprojector_four_gpus')
        run('launch_preprojector_gold_ig.py','--output',ig,'--after',shuffle,'--gpus','0,1,2,3')
        status('preprojector_report_and_score_audit')
        run('report_preprojector_gold_ig.py','--output',ig,'--require-complete')
        status('complete',shuffle_completion=str(shuffle/'completion.json'),preprojector_completion=str(ig/'completion.json'))
        print('BOTH EXPERIMENTS COMPLETE',flush=True)
    except Exception as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__':main()
