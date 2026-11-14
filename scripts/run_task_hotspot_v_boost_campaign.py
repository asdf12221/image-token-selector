"""Validate, run finite hotspot enhancement shards, and release GPUs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_task_hotspot_v_boost import prepare_campaign
from scripts.run_visual_ig_ablation import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--gpus', default='6,7')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    a.logs.mkdir(parents=True, exist_ok=True)
    lock = (a.output/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare_campaign(a.output)
    (a.logs/'.active').touch()
    gpus = [int(value) for value in a.gpus.split(',')]
    assert len(gpus) == len(set(gpus)) and gpus
    pending = list(range(len(gpus)))
    jobs = []
    python = str(ROOT/'.venv-vsibench/bin/python')

    def status(state, error=None):
        write_json(a.output/'run_status.json', dict(status=state, updated_at=time.strftime('%F %T'),
                   controller_pid=os.getpid(), completed=len(list((a.output/'rows').glob('*/result.json'))),
                   expected=2739, pending_shards=pending,
                   jobs=[dict(job, exit_code=proc.poll()) for proc,job in jobs], error=error))

    def stop(signum, frame):
        status('stopped_by_user')
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    last_summary = 0
    try:
        while pending or any(proc.poll() is None for proc,job in jobs):
            gate = a.output/'smoke_validation.json'
            passed = gate.exists() and json.loads(gate.read_text()).get('passed')
            failed = [job for proc,job in jobs if proc.poll() is not None and proc.returncode != 0]
            if failed:
                raise RuntimeError(f'Worker failed: {failed}; see logs')
            memory = [int(value) for value in subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).splitlines()]
            used = {job['gpu'] for proc,job in jobs if proc.poll() is None}
            for gpu in gpus:
                if not pending or gpu in used or memory[gpu] >= 100:
                    continue
                if jobs and not passed:
                    break
                shard = pending.pop(0)
                log = a.logs/f'gpu{gpu}_shard{shard}.log'
                cmd = [python, str(ROOT/'scripts/run_task_hotspot_v_boost.py'), '--output', str(a.output),
                       '--shard', str(shard), '--num-shards', str(len(gpus))]
                if shard == 0:
                    cmd.append('--validate-before-full')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
                           TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True')
                with log.open('a') as f:
                    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                            stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                jobs.append((proc, dict(pid=proc.pid, gpu=gpu, shard=shard, log=str(log))))
                if not passed:
                    break
            status('full' if passed else ('smoke' if jobs else 'waiting_for_gpu'))
            if time.monotonic()-last_summary >= 180:
                with (a.logs/'summary.log').open('a') as f:
                    subprocess.run([python, str(ROOT/'scripts/summarize_task_hotspot_v_boost.py'), str(a.output)],
                                   cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
                last_summary = time.monotonic()
            if pending or any(proc.poll() is None for proc,job in jobs):
                time.sleep(10)
        status('validating')
        with (a.logs/'summary.log').open('a') as f:
            subprocess.run([python, str(ROOT/'scripts/summarize_task_hotspot_v_boost.py'), str(a.output), '--require-complete'],
                           cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
        status('complete')
    except BaseException as exc:
        for proc,job in jobs:
            if proc.poll() is None:
                proc.terminate()
        if not isinstance(exc, SystemExit):
            status('failed', repr(exc))
        raise
    finally:
        for proc,job in jobs:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        final = json.loads((a.output/'run_status.json').read_text()) if (a.output/'run_status.json').exists() else {'status':'failed'}
        status(final['status'], final.get('error'))
        (a.output/'logs').mkdir(exist_ok=True)
        for path in a.logs.glob('*.log'):
            (a.output/'logs'/path.name).write_bytes(path.read_bytes())
        (a.logs/'.active').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
