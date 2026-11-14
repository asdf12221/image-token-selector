"""Video-grouped VSI data parallelism with measured GPU requirements.

Existing protocol, adapters and canonical checkpoints stay unchanged. Each
replica has a separate journal; only the controller appends canonical records.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.protocols import BUDGETS, load_rows, sample, score


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def records(path, repair=False):
    if not path.exists():
        return []
    result = []
    with path.open('rb+' if repair else 'rb') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                if stream.read():
                    raise RuntimeError(f'Corrupt non-final line: {path}')
                if repair:
                    stream.truncate(start)
                break
    return result


def validate(output, model):
    config = json.loads((output / 'config.json').read_text())
    digest = hashlib.sha256()
    sources = list((ROOT / 'evaluation').rglob('*.py')) + [ROOT / 'scripts/run_official_evaluation.py']
    for src in sorted(sources):
        digest.update(str(src.relative_to(ROOT)).encode())
        digest.update(src.read_bytes())
    if config['protocol_source_sha256'] != digest.hexdigest():
        raise RuntimeError('Original evaluation source fingerprint changed')
    if config['model'] != model or config['sampled'] or config['indices_count'] != 5130:
        raise RuntimeError('Expected existing full VSI checkpoint')
    if model == 'qwen3_5':
        receipt = json.loads((output / 'adapter_override.json').read_text())
        from scripts.run_qwen_matched_vsibench import SAMPLER
        for key, path in [('adapter_sha256', ROOT / 'scripts/run_qwen_matched_vsibench.py'),
                          ('upstream_sampler_sha256', SAMPLER),
                          ('benchmark_runner_sha256', ROOT / 'scripts/run_official_evaluation.py')]:
            if receipt[key] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise RuntimeError(f'Original matched adapter changed: {key}')


def worker(args):
    if args.parent_pid:
        import ctypes
        import signal
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != args.parent_pid:
            return 1
    import torch
    torch.set_num_threads(4)
    rows = load_rows('vsibench')
    indices = json.loads(args.indices_file.read_text())
    args.records_dir.mkdir(parents=True, exist_ok=True)
    journal = args.records_dir / 'predictions.jsonl'
    done = {r['row_index'] for r in records(journal, repair=True)}
    info = {'pid': os.getpid(), 'visible_gpus': os.environ['CUDA_VISIBLE_DEVICES'],
            'model': args.model, 'status': 'loading', 'completed': len(done)}
    write(args.records_dir / 'status.json', info)
    current = None
    try:
        if args.model == 'cambrians':
            from evaluation.models import Cambrian
            adapter = Cambrian()
        else:
            from scripts.run_qwen_matched_vsibench import MatchedQwen
            adapter = MatchedQwen()
        write(args.records_dir / 'model_config.json', adapter.metadata)
        for device in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(device)
        with journal.open('a', buffering=1) as stream:
            for current in indices:
                if current in done:
                    continue
                start = time.monotonic()
                row = rows[current]
                prediction, generation = adapter.generate(sample('vsibench', row), BUDGETS['vsibench'])
                record = {'row_index': current, 'id': str(row.get('id', row.get('index', current))),
                          'prediction': prediction, 'score': score('vsibench', row, prediction),
                          'generation': generation, 'seconds': time.monotonic() - start}
                stream.write(json.dumps(record, ensure_ascii=False, default=lambda x: x.item()) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                done.add(current)
                info.update(status='running', completed=len(done), last_row=current,
                            updated_at=time.strftime('%F %T'))
                write(args.records_dir / 'status.json', info)
                print(f'row={current} {record["seconds"]:.2f}s {prediction!r}', flush=True)
        info['status'] = 'complete'
    except torch.OutOfMemoryError as exc:
        info.update(status='oom', next_row=current, error=str(exc))
        traceback.print_exc()
    except Exception as exc:
        info.update(status='failed', next_row=current, error=f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        info['peak_allocated_mib'] = [round(torch.cuda.max_memory_allocated(i) / 2**20, 1)
                                      for i in range(torch.cuda.device_count())]
        info['peak_reserved_mib'] = [round(torch.cuda.max_memory_reserved(i) / 2**20, 1)
                                     for i in range(torch.cuda.device_count())]
        info['updated_at'] = time.strftime('%F %T')
        write(args.records_dir / 'status.json', info)
    return 0 if info['status'] == 'complete' else 42 if info['status'] == 'oom' else 1


def controller(args):
    import fcntl
    lock = (args.output / 'parallel.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    validate(args.output, args.model)
    rows = load_rows('vsibench')
    parallel = args.output / 'parallel'
    parallel.mkdir(exist_ok=True)
    config_path = parallel / 'strategy.json'
    strategy = json.loads(config_path.read_text())
    pool = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    gpu_count = strategy['initial_gpus_per_replica']
    tmp = Path(os.environ['TMPDIR']) / ('parallel-' + args.model)
    tmp.mkdir(parents=True, exist_ok=True)
    canonical = args.output / 'predictions.jsonl'
    existing = records(canonical, repair=True)
    done = {r['row_index'] for r in existing}
    if len(done) != len(existing):
        raise RuntimeError('Duplicate canonical rows')
    offsets = {}

    def merge():
        added = 0
        with canonical.open('a', buffering=1) as dest:
            for path in sorted(parallel.glob('*/predictions.jsonl')):
                with path.open('rb') as src:
                    src.seek(offsets.get(str(path), 0))
                    while True:
                        start = src.tell()
                        line = src.readline()
                        if not line:
                            break
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            src.seek(start)
                            break
                        index = record['row_index']
                        if index not in done:
                            if index < 0 or index >= len(rows) or record['id'] != str(rows[index].get('id', rows[index].get('index', index))):
                                raise RuntimeError('Worker record index/ID mismatch')
                            dest.write(json.dumps(record, ensure_ascii=False) + '\n')
                            dest.flush()
                            os.fsync(dest.fileno())
                            done.add(index)
                            added += 1
                    offsets[str(path)] = src.tell()
        if added:
            from scripts.run_official_evaluation import atomic_json
            atomic_json(args.output / 'progress.json', {'completed': len(done), 'expected': len(rows),
                        'updated_at': time.strftime('%F %T'), 'status': 'running',
                        'execution_strategy': 'video_data_parallel'})

    merge()
    # Keep every video's pending questions together to reuse decoded frames.
    videos = defaultdict(list)
    for index, row in enumerate(rows):
        if index not in done:
            videos[(row['dataset'], row['scene_name'])].append(index)
    bins = [[] for _ in range(max(1, len(pool) // gpu_count))]
    for indices in sorted(videos.values(), key=len, reverse=True):
        min(bins, key=len).extend(indices)
    queue = [{'indices': sorted(indices), 'gpu_count': gpu_count} for indices in bins if indices]
    active = []
    attempts = 0
    try:
        while queue or active:
            merge()
            for job in active[:]:
                code = job['process'].poll()
                if code is None:
                    continue
                merge()
                active.remove(job)
                left = [i for i in job['indices'] if i not in done]
                status_path = job['folder'] / 'status.json'
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                if left:
                    if code == 42 or status.get('status') == 'oom':
                        count = job['gpu_count'] * 2
                        if count > len(pool):
                            raise RuntimeError(f'OOM at maximum {len(pool)} GPUs; remaining rows retained')
                        queue.insert(0, {'indices': left, 'gpu_count': count})
                        print('OOM: retry remaining', len(left), 'rows with', count, 'GPUs', flush=True)
                    else:
                        raise RuntimeError(f'Worker failed: {job["folder"]}; {status}')
            used = {gpu for j in active for gpu in j['gpus']}
            free = [g for g in pool if g not in used]
            while queue and len(free) >= queue[0]['gpu_count']:
                job = queue.pop(0)
                job['indices'] = [i for i in job['indices'] if i not in done]
                if not job['indices']:
                    continue
                selected = free[:job['gpu_count']]
                free = free[job['gpu_count']:]
                attempts += 1
                tag = f'worker-{os.getpid()}-{attempts}'
                folder = parallel / tag
                indices_path = tmp / (tag + '.json')
                write(indices_path, job['indices'])
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(selected))
                command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                           '--parent-pid', str(os.getpid()),
                           '--model', args.model, '--task', 'vsibench', '--output', str(args.output),
                           '--indices-file', str(indices_path), '--records-dir', str(folder)]
                with (tmp / (tag + '.log')).open('w') as log:
                    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                active.append({**job, 'process': proc, 'folder': folder, 'gpus': selected})
                print('Start', tag, 'GPUs', selected, 'rows', len(job['indices']), 'pid', proc.pid, flush=True)
            write(parallel / 'status.json', {'updated_at': time.strftime('%F %T'),
                  'controller_pid': os.getpid(), 'completed': len(done), 'expected': len(rows),
                  'active': [{'pid': j['process'].pid, 'gpus': j['gpus'], 'journal': str(j['folder'])}
                             for j in active], 'queued_groups': len(queue), 'strategy': strategy})
            if queue or active:
                time.sleep(3)
        merge()
        if done != set(range(len(rows))):
            raise RuntimeError('Incomplete coverage; refuse final score')
        entry = 'run_qwen_matched_vsibench.py' if args.model == 'qwen3_5' else 'run_official_evaluation.py'
        subprocess.run([sys.executable, str(ROOT / 'scripts' / entry), '--model', args.model,
                        '--task', 'vsibench', '--output', str(args.output), '--summarize'], check=True)
    finally:
        for job in active:
            if job['process'].poll() is None:
                job['process'].terminate()
        for job in active:
            try:
                job['process'].wait(timeout=15)
            except subprocess.TimeoutExpired:
                job['process'].kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['cambrians', 'qwen3_5'], required=True)
    parser.add_argument('--task', choices=['vsibench'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--indices-file', type=Path)
    parser.add_argument('--records-dir', type=Path)
    parser.add_argument('--parent-pid', type=int)
    args = parser.parse_args()
    if args.worker:
        validate(args.output, args.model)
        sys.exit(worker(args))
    controller(args)


if __name__ == '__main__':
    main()
