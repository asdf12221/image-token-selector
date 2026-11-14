"""Qwen3.5 VSI-Bench: pinned author scoring, uniform 32 frames, direct answers."""
import argparse
import ast
from collections import defaultdict
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.protocols import load_rows, sample
from scripts.run_parallel_vsibench import records

AUTHOR = ROOT / 'third_party/thinking-in-space-vsi32'
FRAMES = 32
BUDGET = 16


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def author_protocol():
    """Execute unchanged author functions without its dataset/cache import setup."""
    path = AUTHOR / 'lmms_eval/tasks/vsibench/utils.py'
    names = {'vsibench_doc_to_text', 'fuzzy_matching', 'exact_match', 'abs_dist_norm',
             'mean_relative_accuracy', 'to_float', 'vsibench_process_results',
             'vsibench_aggregate_results'}
    constants = {'MCA_QUESTION_TYPES', 'NA_QUESTION_TYPES', 'METRICS_FOR_MCA',
                 'METRICS_FOR_NA', 'WORST_CASE_FOR_METRICS'}
    imports = {'numpy', 'pandas', 'functools', 'loguru', 'collections'}
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Import) and all(n.name in imports for n in node.names):
            nodes.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module in imports:
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id in constants for n in node.targets):
            nodes.append(node)
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def configuration():
    manifest = read(AUTHOR / 'source_manifest.json')
    if not manifest:
        raise RuntimeError('Pinned author source manifest missing')
    for name, entry in manifest['files'].items():
        if hashlib.sha256((AUTHOR / name).read_bytes()).hexdigest() != entry['sha256']:
            raise RuntimeError(f'Author source changed: {name}')
    sources = sorted((ROOT / 'evaluation').rglob('*.py')) + [
        Path(__file__).resolve(), ROOT / 'scripts/run_parallel_vsibench.py']
    digest = hashlib.sha256()
    for path in sources:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    data = ROOT / 'datasets/VSI-Bench/test.jsonl'
    rows = load_rows('vsibench')
    return {'protocol': 'vsi-author-uniform32-direct-v1', 'model': 'Qwen/Qwen3.5-9B',
            'task': 'vsibench', 'expected': len(rows), 'sampled': False,
            'dataset_sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
            'author_source_manifest': manifest, 'execution_source_sha256': digest.hexdigest(),
            'frames': FRAMES, 'sampling': 'np.linspace(0,total_frames-1,32,dtype=int)',
            'native_model_adapter': 'Qwen3.5 video processor and chat template',
            'video_min_pixels': 65536, 'video_max_pixels': 131072,
            'enable_thinking': False, 'generation': {'max_new_tokens': BUDGET,
            'temperature': 0, 'top_p': 1.0, 'num_beams': 1, 'do_sample': False},
            'scoring': 'pinned original author functions', 'metrics_scale': 'percent'}


def validate(output):
    config = configuration()
    path = output / 'config.json'
    if path.exists() and read(path) != config:
        raise RuntimeError('Configuration changed; refuse to mix checkpoints')
    if not path.exists():
        write(path, config)
    return config


def adapter():
    from evaluation.models import Qwen
    import numpy as np
    from decord import VideoReader, cpu
    from PIL import Image
    model = Qwen()
    original = model.process_vision_info
    model._uniform32_cache = None
    model._uniform32_info = None

    def uniform32(messages, **kwargs):
        transformed = copy.deepcopy(messages)
        parts = [p for m in transformed for p in m.get('content', [])
                 if isinstance(p, dict) and p.get('type') == 'video']
        if len(parts) != 1:
            raise ValueError('VSI requires exactly one source video')
        part = parts[0]
        path = part['video']
        if model._uniform32_cache and model._uniform32_cache[0] == path:
            return model._uniform32_cache[1]
        reader = VideoReader(path, ctx=cpu(0), num_threads=1)
        total = len(reader)
        fps = float(reader.get_avg_fps())
        if total < FRAMES:
            raise RuntimeError(f'Source video has fewer than {FRAMES} frames: {path}')
        indices = np.linspace(0, total - 1, FRAMES, dtype=int).tolist()
        frames = reader.get_batch(indices).asnumpy()
        del reader
        part.update(video=[Image.fromarray(frame, mode='RGB') for frame in frames],
                    sample_fps=FRAMES / (total / fps), raw_fps=fps,
                    min_pixels=65536, max_pixels=131072, total_pixels=FRAMES * 131072)
        part.pop('nframes', None)
        result = original(transformed, **kwargs)
        images, videos, video_kwargs = result
        if len(videos) != 1 or int(videos[0][0].shape[0]) != FRAMES:
            raise RuntimeError('Native processor changed the 32-frame count')
        videos[0][1].update(fps=fps, frames_indices=indices, total_num_frames=total)
        model._uniform32_info = {'sampler': 'uniform32', 'selected_frame_indices': indices,
                                'selected_frame_count': FRAMES, 'processor_frame_count': FRAMES,
                                'original_fps': fps, 'original_total_frames': total}
        model._uniform32_cache = (path, result)
        return result

    model.process_vision_info = uniform32
    model.metadata.update(frames=FRAMES, video_sampling='uniform32', enable_thinking=False,
                          video_min_pixels=65536, video_max_pixels=131072,
                          max_new_tokens=BUDGET, last_video_preprocessing_cache=True)
    return model


def worker(args):
    import ctypes
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)
    if os.getppid() != args.parent_pid:
        return 1
    import torch
    torch.set_num_threads(4)
    validate(args.output)
    protocol = author_protocol()
    rows = load_rows('vsibench')
    indices = read(args.indices_file)
    journal = args.records_dir / 'predictions.jsonl'
    done = {r['row_index'] for r in records(journal, repair=True)}
    info = {'pid': os.getpid(), 'gpus': os.environ['CUDA_VISIBLE_DEVICES'],
            'status': 'loading', 'completed': len(done), 'expected': len(indices)}
    write(args.records_dir / 'status.json', info)
    try:
        model = adapter()
        write(args.records_dir / 'model_config.json', model.metadata)
        with journal.open('a', buffering=1) as stream:
            for index in indices:
                if index in done:
                    continue
                started = time.monotonic()
                row = rows[index]
                spec = sample('vsibench', row)
                prompt = protocol['vsibench_doc_to_text'](row, {})
                spec['content'][-1]['text'] = prompt
                prediction, generation = model.generate(spec, BUDGET)
                generation['video_sampling'] = model._uniform32_info
                result = protocol['vsibench_process_results'](dict(row), [prediction])['vsibench_score']
                record = {'row_index': index, 'id': str(row.get('id', row.get('index', index))),
                          'prediction': prediction, 'score': result, 'generation': generation,
                          'seconds': time.monotonic() - started}
                stream.write(json.dumps(record, ensure_ascii=False, default=lambda x: x.item()) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
                done.add(index)
                info.update(status='running', completed=len(done), last_row=index,
                            updated_at=time.strftime('%F %T'))
                write(args.records_dir / 'status.json', info)
                print(f'row={index} {record["seconds"]:.2f}s {prediction!r}', flush=True)
        info['status'] = 'complete'
    except torch.OutOfMemoryError as exc:
        info.update(status='oom', error=str(exc))
        traceback.print_exc()
    except Exception as exc:
        info.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        traceback.print_exc()
    finally:
        info['peak_allocated_mib'] = [round(torch.cuda.max_memory_allocated(i) / 2**20, 1)
                                      for i in range(torch.cuda.device_count())]
        info['updated_at'] = time.strftime('%F %T')
        write(args.records_dir / 'status.json', info)
    return 0 if info['status'] == 'complete' else 42 if info['status'] == 'oom' else 1


def controller(args):
    import ctypes
    if args.parent_pid:
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != args.parent_pid:
            return 1
    lock = (args.output / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = validate(args.output)
    rows = load_rows('vsibench')
    canonical = args.output / 'predictions.jsonl'
    existing = records(canonical, repair=True)
    done = {r['row_index'] for r in existing}
    if len(done) != len(existing):
        raise RuntimeError('Duplicate canonical predictions')
    offsets = {}
    parallel = args.output / 'parallel'
    parallel.mkdir(exist_ok=True)
    pool = args.gpus.split(',')
    tmp = Path(os.environ['TMPDIR'])

    def merge():
        with canonical.open('a', buffering=1) as dest:
            for path in sorted(parallel.glob('*/predictions.jsonl')):
                with path.open('rb') as source:
                    source.seek(offsets.get(str(path), 0))
                    while True:
                        start = source.tell()
                        line = source.readline()
                        if not line:
                            break
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            source.seek(start)
                            break
                        index = record['row_index']
                        if index in done:
                            continue
                        if not 0 <= index < len(rows) or record['id'] != str(rows[index].get('id', rows[index].get('index', index))):
                            raise RuntimeError('Worker row ID mismatch')
                        if record['generation']['video_sampling']['selected_frame_count'] != FRAMES:
                            raise RuntimeError('Incorrect frame count in journal')
                        dest.write(json.dumps(record, ensure_ascii=False) + '\n')
                        dest.flush()
                        os.fsync(dest.fileno())
                        done.add(index)
                    offsets[str(path)] = source.tell()

    merge()
    videos = defaultdict(list)
    for index, row in enumerate(rows):
        if index not in done:
            videos[(row['dataset'], row['scene_name'])].append(index)
    bins = [[] for _ in pool]
    for group in sorted(videos.values(), key=len, reverse=True):
        min(bins, key=len).extend(group)
    queue = [{'indices': sorted(group), 'gpu_count': 1} for group in bins if group]
    active = []
    attempt = 0
    try:
        while active or queue:
            merge()
            for job in active[:]:
                code = job['process'].poll()
                if code is None:
                    continue
                merge()
                active.remove(job)
                left = [i for i in job['indices'] if i not in done]
                if left:
                    if code == 42 and job['gpu_count'] * 2 <= len(pool):
                        queue.insert(0, {'indices': left, 'gpu_count': job['gpu_count'] * 2})
                    else:
                        raise RuntimeError(f'Worker failed (exit {code}): {job["folder"]}')
            used = {gpu for job in active for gpu in job['gpus']}
            free = [gpu for gpu in pool if gpu not in used]
            while queue and len(free) >= queue[0]['gpu_count']:
                job = queue.pop(0)
                selected = free[:job['gpu_count']]
                free = free[job['gpu_count']:]
                attempt += 1
                tag = f'worker-{os.getpid()}-{attempt}'
                folder = parallel / tag
                folder.mkdir()
                index_path = tmp / (tag + '.json')
                write(index_path, job['indices'])
                command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                           '--output', str(args.output), '--gpus', args.gpus,
                           '--indices-file', str(index_path), '--records-dir', str(folder),
                           '--parent-pid', str(os.getpid())]
                with (tmp / 'logs' / (tag + '.log')).open('a') as log:
                    process = subprocess.Popen(command, cwd=ROOT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(selected)),
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                active.append({**job, 'process': process, 'gpus': selected, 'folder': folder})
                print('Started', tag, 'GPUs', selected, 'questions', len(job['indices']), flush=True)
            state = {'status': 'running', 'controller_pid': os.getpid(),
                     'completed': len(done), 'expected': len(rows), 'frames': FRAMES,
                     'updated_at': time.strftime('%F %T'), 'queued_groups': len(queue),
                     'active': [{'pid': job['process'].pid, 'gpus': job['gpus'],
                                 'folder': str(job['folder'])} for job in active]}
            write(args.output / 'progress.json', state)
            if active or queue:
                time.sleep(3)
        merge()
        if done != set(range(len(rows))):
            raise RuntimeError('Incomplete coverage; no final score')
        predictions = records(canonical)
        metrics = author_protocol()['vsibench_aggregate_results']([r['score'] for r in predictions])
        summary = {**config, 'status': 'complete', 'complete': True, 'completed': len(done),
                   'budget_exhausted_count': sum(r['generation']['budget_exhausted'] for r in predictions),
                   'metrics': metrics, 'finished_at': time.strftime('%F %T')}
        write(args.output / 'summary.json', summary)
        write(args.output / 'progress.json', {**state, 'status': 'complete', 'complete': True,
              'completed': len(done), 'active': [], 'updated_at': time.strftime('%F %T')})
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 0
    finally:
        for job in active:
            if job['process'].poll() is None:
                job['process'].terminate()
        for job in active:
            try:
                job['process'].wait(timeout=15)
            except subprocess.TimeoutExpired:
                job['process'].kill()
                job['process'].wait()


def supervise(args):
    lock = (args.output / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tmp = Path(os.environ['TMPDIR'])
    failures = []
    while True:
        now = time.time()
        failures = [stamp for stamp in failures if now - stamp < 3600]
        if len(failures) >= 3:
            write(args.output / 'supervision_status.json', {'status': 'failed_restart_limit',
                  'failures_last_hour': len(failures), 'updated_at': time.strftime('%F %T')})
            return 1
        validate(args.output)
        if read(args.output / 'summary.json', {}).get('complete'):
            (tmp / '.active').unlink(missing_ok=True)
            return 0
        # Respect processes that may have taken a card since the previous attempt.
        gpu_lines = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                     '--format=csv,noheader,nounits'], text=True).splitlines()
        memory = {line.split(',')[0].strip(): int(line.split(',')[1].strip()) for line in gpu_lines}
        if any(memory[gpu] >= 512 for gpu in args.gpus.split(',')):
            write(args.output / 'supervision_status.json', {'status': 'waiting_for_free_gpus',
                  'gpus': args.gpus.split(','), 'memory_used_mib': memory,
                  'supervisor_pid': os.getpid(), 'updated_at': time.strftime('%F %T')})
            time.sleep(30)
            continue
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--controller',
                   '--output', str(args.output), '--gpus', args.gpus, '--parent-pid', str(os.getpid())]
        with (tmp / 'logs/controller.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            write(args.output / 'supervision_status.json', {'status': 'monitoring',
                  'supervisor_pid': os.getpid(), 'controller_pid': process.pid,
                  'progress': read(args.output / 'progress.json', {}),
                  'gpus': args.gpus.split(','), 'tmp': str(tmp),
                  'updated_at': time.strftime('%F %T')})
            time.sleep(15)
        if process.returncode == 0 and read(args.output / 'summary.json', {}).get('complete'):
            write(args.output / 'supervision_status.json', {'status': 'complete',
                  'supervisor_pid': os.getpid(), 'updated_at': time.strftime('%F %T')})
            (tmp / '.active').unlink(missing_ok=True)
            return 0
        failures.append(time.time())
        print('Controller exited', process.returncode, 'retrying from saved predictions', flush=True)
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--worker', action='store_true')
    mode.add_argument('--controller', action='store_true')
    parser.add_argument('--indices-file', type=Path)
    parser.add_argument('--records-dir', type=Path)
    parser.add_argument('--parent-pid', type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    return worker(args) if args.worker else controller(args) if args.controller else supervise(args)


if __name__ == '__main__':
    sys.exit(main())
