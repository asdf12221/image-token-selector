"""Detach the prepared hotspot mean campaign with persistent logs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'results/task-hotspot-mean-percent-spinbench-20261103'


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this execution environment; run the authorized launcher outside the filesystem sandbox.')
    assert (OUTPUT/'manifest.json').is_file() and (OUTPUT/'setup_audit.json').is_file()
    if (OUTPUT/'run_status.json').exists():
        previous=json.loads((OUTPUT/'run_status.json').read_text())
        pid=previous.get('controller_pid')
        if pid:
            try:
                os.kill(pid,0)
            except ProcessLookupError:
                pass
            else:
                print(json.dumps(dict(already_running=True,**previous),ensure_ascii=False))
                return
    logs=Path(tempfile.mkdtemp(prefix='codex-icml2027-hotspot-mean-percent-',dir='/tmp'))
    (logs/'.active').touch()
    cmd=[str(ROOT/'.venv-vsibench/bin/python'),str(ROOT/'scripts/run_task_hotspot_mean_percent_campaign.py'),
         '--output',str(OUTPUT),'--logs',str(logs),'--gpus','4,5,6,7']
    env=dict(os.environ,PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false')
    with (logs/'controller.log').open('a') as handle:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=handle,
                              stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(controller_pid=proc.pid,logs=str(logs),command=cmd,gpus=[4,5,6,7],
                waits_for_idle_gpu=True,automatic_gpu_release=True)
    (OUTPUT/'launch.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
