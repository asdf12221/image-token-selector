"""Schedule complete IG retention experiments, one independent experiment per GPU."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--logs', type=Path, required=True)
    p.add_argument('--gpus', default='6,7')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--keep-percentages', default='10,25,50,75')
    p.add_argument('--cache', type=Path, help='Reuse a previous campaign attribution cache')
    p.add_argument('--cache-producer-runner-sha256')
    p.add_argument('--gpu-memory-threshold-mib', type=int, default=1000)
    p.add_argument('--replacement', choices=['mean-gaussian'], default='mean-gaussian')
    p.add_argument('--replacement-seed', type=int, default=20261103)
    p.add_argument('--noise-scale',type=float,default=0.1)
    args = p.parse_args()
    assert args.noise_scale == 0.1
    gpus = [int(s) for s in args.gpus.split(',')]
    assert len(set(gpus)) == len(gpus) and 1 <= len(gpus) <= 4
    assert args.steps == 50
    assert args.replacement == 'mean' or args.cache_producer_runner_sha256
    keeps = [int(s) for s in args.keep_percentages.split(',')]
    assert len(set(keeps)) == len(keeps) and all(k in [10, 25, 50, 75, 90] for k in keeps)
    cache_root = (args.cache or args.output/'attributions').resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    args.logs.mkdir(parents=True, exist_ok=True)
    controller_lock = (args.output/'controller.lock').open('a')
    fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.logs/'.active').touch()
    python = str(ROOT/'.venv-vsibench/bin/python')
    # Pair targets early; producers and consumers share locked per-target caches.
    pending = [(target, keep) for keep in keeps for target in ['model', 'gold']]
    source_paths = [ROOT/'scripts'/s for s in ['run_visual_gaussian_campaign.py',
        'run_visual_gaussian_ablation.py', 'summarize_visual_gaussian_ablation.py']]
    source_paths += [ROOT/'evaluation'/s for s in ['visual_ig.py', 'models.py', 'protocols.py']]
    if args.replacement == 'mean-gaussian':
        source_paths.append(ROOT/'evaluation/visual_gaussian_replacement.py')
    (args.output/'sources').mkdir(exist_ok=True)
    hashes = {}
    for path in source_paths:
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        (args.output/'sources'/path.name).write_bytes(path.read_bytes())
    manifest = {'created_at': time.strftime('%F %T'), 'model': 'Qwen3.5-9B',
        'task': 'spinbench', 'steps': 50, 'gpus': gpus, 'max_concurrent_gpus': len(gpus),
        'count_per_experiment': 2739, 'target_modes': ['model', 'gold'],
        'keep_percentages': keeps, 'ranking': 'signed IG descending per image',
        'layout': 'one entire 2739-question experiment per GPU, no sample sharding',
        'cache': 'per-target per-row 50-step IG scores shared across retention ratios',
        'label_policy': 'model target uses no answer labels; gold is an oracle analysis',
        'logs': str(args.logs), 'source_sha256': hashes}
    manifest.update(attribution_cache=str(cache_root),
        cache_producer_runner_sha256=args.cache_producer_runner_sha256,
        gpu_memory_threshold_mib=args.gpu_memory_threshold_mib)
    if args.replacement == 'mean-gaussian':
        manifest.update(replacement=args.replacement, replacement_seed=args.replacement_seed,
            noise_scale=args.noise_scale, noise_mode='independent-per-position',
            noise_std_definition='same-image per-channel population std across original tokens',
            attribution_note='IG path remains original per-image-mean; only evaluation replacement changes')
    manifest_path = args.output/'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        assert old['source_sha256'] == hashes and old['gpus'] == gpus, 'Resume configuration mismatch'
        assert old['keep_percentages'] == keeps and old.get('attribution_cache') == str(cache_root)
        assert old.get('cache_producer_runner_sha256') == args.cache_producer_runner_sha256
        assert old.get('gpu_memory_threshold_mib') == args.gpu_memory_threshold_mib
        assert old.get('replacement', 'mean') == args.replacement
        if args.replacement == 'mean-gaussian':
            assert old['replacement_seed'] == args.replacement_seed
            assert old['noise_scale'] == args.noise_scale
    else:
        write_json(manifest_path, manifest)
    jobs = []

    def stop(signum, frame):
        for proc, _ in jobs:
            if proc.poll() is None:
                proc.terminate()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def status(overall='running'):
        write_json(args.output/'run_status.json', {'status': overall,
            'updated_at': time.strftime('%F %T'), 'controller_pid': os.getpid(),
            'pending_experiments': [{'target': t, 'keep_percent': k} for t, k in pending],
            'jobs': [dict(info, exit_code=proc.poll(), status='running' if proc.poll() is None
                else ('complete' if proc.returncode == 0 else 'failed')) for proc, info in jobs]})

    while pending or any(proc.poll() is None for proc, _ in jobs):
        occupied = {info['gpu'] for proc, info in jobs if proc.poll() is None}
        memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
            '--format=csv,noheader,nounits'], text=True)
        memory = [int(s.strip()) for s in memory.splitlines()]
        for gpu in gpus:
            # Do not stop or evict any existing processes; allow small idle reservations.
            if gpu in occupied or not pending or memory[gpu] >= args.gpu_memory_threshold_mib:
                continue
            target, keep = pending.pop(0)
            output = args.output/'experiments'/f'{target}_keep_{keep:03d}'
            logfile = args.logs/f'gpu{gpu}-{target}-keep-{keep:03d}.log'
            progress_path = output/'progress.json'
            if progress_path.exists() and json.loads(progress_path.read_text())['status'] == 'complete':
                continue
            cmd = [python, str(ROOT/'scripts/run_visual_gaussian_ablation.py'), '--output', str(output),
                '--cache', str(cache_root), '--target', target,
                '--keep-percent', str(keep), '--steps', '50', '--start', '0', '--end', '2739']
            if args.cache_producer_runner_sha256:
                cmd += ['--cache-producer-runner-sha256', args.cache_producer_runner_sha256]
            if args.replacement == 'mean-gaussian':
                cmd += ['--replacement', args.replacement, '--replacement-seed', str(args.replacement_seed), '--noise-scale',str(args.noise_scale)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
                PYTORCH_ALLOC_CONF='expandable_segments:True')
            with logfile.open('a') as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            jobs.append((proc, {'gpu': gpu, 'target': target, 'keep_percent': keep,
                'steps': 50, 'start': 0, 'end': 2739, 'pid': proc.pid,
                'output': str(output), 'log': str(logfile)}))
        status('running' if occupied or jobs else 'waiting_for_gpus')
        if pending or any(proc.poll() is None for proc, _ in jobs):
            time.sleep(10)
    if any(proc.returncode != 0 for proc, _ in jobs):
        status('failed')
        raise SystemExit('Some experiments failed; inspect logs and resume after fixing')
    status('validating')
    try:
        subprocess.run([python, str(ROOT/'scripts/summarize_visual_gaussian_ablation.py'),
                        str(args.output)], cwd=ROOT, check=True)
    except Exception:
        status('validation_failed')
        raise
    status('complete')
    (args.logs/'.active').unlink(missing_ok=True)


if __name__ == '__main__':
    main()
