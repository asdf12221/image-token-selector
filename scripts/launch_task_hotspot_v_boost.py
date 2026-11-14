"""Launch the frozen task-frequency V enhancement campaign on GPUs 6 and 7."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'results/task-hotspot-v-boost-spinbench-20261104'


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in sandbox; run this authorized launcher with GPU access.')
    assert (OUTPUT/'manifest.json').is_file() and (OUTPUT/'setup_audit.json').is_file()
    assert json.loads((OUTPUT/'setup_audit.json').read_text())['passed']
    if (OUTPUT/'run_status.json').exists():
        previous = json.loads((OUTPUT/'run_status.json').read_text())
        pid = previous.get('controller_pid')
        if pid:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                print(json.dumps(dict(already_running=True, **previous), ensure_ascii=False))
                return
    logs = Path(tempfile.mkdtemp(prefix='codex-icml2027-hotspot-v-boost-', dir='/tmp'))
    (logs/'.active').touch()
    cmd = [str(ROOT/'.venv-vsibench/bin/python'), str(ROOT/'scripts/run_task_hotspot_v_boost_campaign.py'),
           '--output', str(OUTPUT), '--logs', str(logs), '--gpus', '6,7']
    env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    with (logs/'controller.log').open('a') as handle:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(controller_pid=proc.pid, logs=str(logs), command=cmd, gpus=[6,7],
                  waits_for_idle_gpu=True, automatic_gpu_release=True)
    (OUTPUT/'launch.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
