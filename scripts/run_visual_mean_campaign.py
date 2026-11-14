"""Run each full SpinBench ratio independently on one GPU, with up to four concurrent jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--plot-python', type=Path, required=True)
    parser.add_argument('--plot-deps', type=Path)
    parser.add_argument('--gpus', default='4,5,6,7')
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpus.split(',')]
    assert 1 <= len(gpus) <= 4, 'This campaign may use at most four GPUs'
    assert len(set(gpus)) == len(gpus), 'Duplicate GPU indices'
    args.output.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    (args.logs/'.active').touch()
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                                     '--format=csv,noheader,nounits'], text=True)
    memory_values = [int(x.strip()) for x in memory.splitlines()]
    assert all(0 <= gpu < len(memory_values) for gpu in gpus)
    assert all(memory_values[gpu] < 1000 for gpu in gpus), 'A selected GPU is already occupied'
    python = str(ROOT/'.venv-vsibench/bin/python')
    percentages = [0, 10, 25, 50, 75, 100]
    manifest = {'created_at': time.strftime('%F %T'), 'model': 'Qwen3.5-9B',
                'task': 'spinbench', 'percentages': [0, 10, 25, 50, 75, 100],
                'count_per_percentage': 2739, 'seed': 20261101,
                'execution': 'one complete percentage per GPU; no sample sharding',
                'logs': str(args.logs), 'gpus': gpus, 'max_concurrent_gpus': 4,
                'source_sha256': {}}
    sources = [ROOT/'scripts'/name for name in ['run_visual_mean_campaign.py',
               'run_visual_mean_ablation.py', 'summarize_visual_mean_ablation.py',
               'plot_visual_mean_ablation.py']]
    (args.output/'sources').mkdir(exist_ok=True)
    for source in sources:
        manifest['source_sha256'][str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
        (args.output/'sources'/source.name).write_bytes(source.read_bytes())
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    jobs = []
    pending = list(percentages)

    def status(overall='running'):
        value = {'status': overall, 'updated_at': time.strftime('%F %T'),
                 'pending_percentages': list(pending),
                 'jobs': [dict(info, exit_code=proc.poll(), status='running' if proc.poll() is None else ('complete' if proc.returncode == 0 else 'failed')) for proc, info in jobs]}
        tmp = args.output/'run_status.tmp'
        tmp.write_text(json.dumps(value, indent=2)+'\n')
        tmp.replace(args.output/'run_status.json')

    while pending or any(proc.poll() is None for proc, _ in jobs):
        if any(proc.poll() not in (None, 0) for proc, _ in jobs):
            for proc, _ in jobs:
                if proc.poll() is None:
                    proc.terminate()
            for proc, _ in jobs:
                proc.wait()
            status('failed')
            sys.exit('Worker failed: inspect per-GPU logs')
        occupied = {info['gpu'] for proc, info in jobs if proc.poll() is None}
        for gpu in gpus:
            if gpu in occupied or not pending:
                continue
            percent = pending.pop(0)
            output = args.output/'experiments'/f'percent_{percent:03d}'
            logfile = args.logs/f'gpu{gpu}-percent-{percent:03d}.log'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                       TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
            cmd = [python, str(ROOT/'scripts/run_visual_mean_ablation.py'),
                   '--output', str(output), '--start', '0', '--end', '2739',
                   '--percentages', str(percent)]
            with logfile.open('a') as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
            jobs.append((proc, {'gpu': gpu, 'percent': percent, 'start': 0, 'end': 2739,
                               'output': str(output), 'log': str(logfile), 'pid': proc.pid}))
        status()
        if pending or any(proc.poll() is None for proc, _ in jobs):
            time.sleep(10)
    if any(proc.returncode != 0 for proc, _ in jobs):
        status('failed')
        sys.exit('Worker failed: inspect per-GPU logs')
    status('validating')
    subprocess.run([python, str(ROOT/'scripts/summarize_visual_mean_ablation.py'), str(args.output)], cwd=ROOT, check=True)
    plot_env = dict(os.environ)
    if args.plot_deps:
        plot_env['PYTHONPATH'] = str(args.plot_deps)
    subprocess.run([str(args.plot_python), str(ROOT/'scripts/plot_visual_mean_ablation.py'), str(args.output)], cwd=ROOT, env=plot_env, check=True)
    status('complete')
    (args.logs/'.active').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
