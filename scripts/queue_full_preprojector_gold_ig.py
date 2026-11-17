"""Persist the full Gold-IG queue through idle-GPU scheduling and final audits."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/full-preprojector-gold-ig-20261117')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic()
    def status(phase,**kwargs):
        write_json(out/'queue.json',dict(phase=phase,updated_at=time.strftime('%F %T'),
            elapsed_seconds=time.monotonic()-started,max_simultaneous_gpus=4,gpus=[0,1,2,3],**kwargs))
    def run(script,*arguments):
        command=[sys.executable,str(ROOT/'scripts'/script),*map(str,arguments)]
        print('RUN',script,' '.join(map(str,arguments)),flush=True)
        with(out/'queue.log').open('a')as log:
            log.write(time.strftime('%F %T')+' RUN '+str(command)+'\n');log.flush()
            subprocess.run(command,cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)
    try:
        if not(out/'manifest.json').exists():
            status('setup_full_dataset');run('run_full_preprojector_gold_ig.py','setup','--output',out)
        if(out/'completion.json').exists():
            assert json.loads((out/'completion.json').read_text())['complete'];status('complete');return
        status('scheduled_on_idle_gpus',launcher_status=str(out/'launcher.json'))
        run('launch_full_preprojector_gold_ig.py','--output',out,'--after',ROOT/'results/cross-task-image-shuffle-20261116','--gpus','0,1,2,3')
        status('report_and_eos_audit')
        run('report_full_preprojector_gold_ig.py','--output',out,'--require-complete')
        status('complete',completion=str(out/'completion.json'))
    except Exception as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__':main()
