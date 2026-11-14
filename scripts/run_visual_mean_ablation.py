"""Nested per-image visual-token replacement by the original image mean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PERCENTS = [0, 10, 25, 50, 75, 100]


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=2739)
    parser.add_argument('--seed', type=int, default=20261101)
    parser.add_argument('--percentages', type=int, nargs='+', default=PERCENTS,
                        choices=PERCENTS)
    args = parser.parse_args()
    percentages = args.percentages
    assert len(set(percentages)) == len(percentages)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['SHUFFLE_LLM_INPUT_TOKENS'] = '0'
    os.environ['SHUFFLE_IMAGE_PATCH_TOKENS'] = '0'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    torch.set_num_threads(4)
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score

    rows = load_rows('spinbench')
    assert 0 <= args.start < args.end <= len(rows)
    source_paths = [Path(__file__).resolve(), ROOT/'evaluation/models.py',
                    ROOT/'evaluation/protocols.py', ROOT/'datasets/SpinBench/test.jsonl']
    config = {'protocol': 'post-vision-mean-replacement-v1', 'task': 'spinbench',
              'model': 'Qwen3.5-9B', 'start': args.start, 'end': args.end,
              'expected_full_count': len(rows), 'percentages': percentages,
              'seed': args.seed, 'seed_rule': 'seed + row_index, reset for every percentage; images consume successive randperm draws',
              'selection': 'first floor(N * percent / 100) positions of the per-image permutation; nested across percentages',
              'mean': 'original per-image post-merger pooler_output; float32 mean over token dimension, cast back to original dtype',
              'budget': 128, 'enable_thinking': False, 'do_sample': False,
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    config_path = args.output/'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, 'Checkpoint config mismatch'
    else:
        write_json(config_path, config)
    records = {}
    for percent in percentages:
        path = args.output/f'percent_{percent:03d}.jsonl'
        data = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
        assert len({r['row_index'] for r in data}) == len(data), 'Duplicate checkpoint rows'
        assert all(args.start <= r['row_index'] < args.end for r in data)
        records[percent] = {r['row_index']: r for r in data}
    adapter = Qwen()
    write_json(args.output/'model_config.json', adapter.metadata)
    original_features = adapter.model.model.get_image_features
    state = {}

    def replace_features(pixel_values, image_grid_thw=None, **kwargs):
        output = original_features(pixel_values, image_grid_thw=image_grid_thw, **kwargs)
        generator = torch.Generator(device='cpu')
        generator.manual_seed(args.seed + state['row_index'])
        replaced = []
        masks = []
        for features in output.pooler_output:
            count = len(features)
            selected_count = count * state['percent'] // 100
            permutation = torch.randperm(count, generator=generator)
            indices = permutation[:selected_count].to(features.device)
            if selected_count:
                mean = features.float().mean(dim=0).to(features.dtype)
                changed = features.clone()
                changed[indices] = mean
            else:
                changed = features
            if state['row_index'] == args.start:
                selected = torch.zeros(count, device=features.device, dtype=torch.bool)
                selected[indices] = True
                assert torch.equal(changed[~selected], features[~selected])
                if selected_count:
                    assert torch.equal(changed[indices], mean.expand(selected_count, -1))
                masks.append({'tokens': count, 'selected': selected_count,
                              'permutation_sha256': hashlib.sha256(permutation.numpy().tobytes()).hexdigest(),
                              'unselected_unchanged': True, 'selected_equal_original_mean': True})
            state['visual_tokens'] += count
            state['replaced_tokens'] += selected_count
            replaced.append(changed)
        output.pooler_output = tuple(replaced)
        state['feature_calls'] += 1
        if masks:
            state['checks'].extend(masks)
        return output

    adapter.model.model.get_image_features = replace_features
    handles = {p: (args.output/f'percent_{p:03d}.jsonl').open('a', buffering=1) for p in percentages}
    try:
        for index in range(args.start, args.end):
            pending = [p for p in percentages if index not in records[p]]
            if not pending:
                continue
            spec = sample('spinbench', rows[index])
            for percent in pending:
                state.update(row_index=index, percent=percent, visual_tokens=0,
                             replaced_tokens=0, feature_calls=0, checks=[])
                started = time.monotonic()
                prediction, info = adapter.generate(spec, 128)
                assert state['feature_calls'] == 1, 'Unexpected number of vision prefills'
                record = {'row_index': index, 'id': str(rows[index].get('id', index)),
                          'percent': percent, 'prediction': prediction,
                          'score': score('spinbench', rows[index], prediction),
                          'generation': info, 'seconds': time.monotonic()-started,
                          'visual_tokens': state['visual_tokens'],
                          'replaced_tokens': state['replaced_tokens']}
                handles[percent].write(json.dumps(record, ensure_ascii=False) + '\n')
                handles[percent].flush()
                os.fsync(handles[percent].fileno())
                records[percent][index] = record
                if state['checks']:
                    write_json(args.output/f'check_{percent:03d}.json', {'row_index': index, 'percent': percent, 'images': state['checks']})
                print(f'row={index} percent={percent} correct={record["score"]["correct"]} visual={state["replaced_tokens"]}/{state["visual_tokens"]} {record["seconds"]:.2f}s {prediction[:120]!r}', flush=True)
            write_json(args.output/'progress.json', {'status': 'running',
                       'start': args.start, 'end': args.end,
                       'completed_by_percent': {p: len(r) for p, r in records.items()},
                       'updated_at': time.strftime('%F %T')})
        write_json(args.output/'progress.json', {'status': 'complete', 'start': args.start,
                   'end': args.end, 'completed_by_percent': {p: len(r) for p, r in records.items()},
                   'updated_at': time.strftime('%F %T')})
    finally:
        for handle in handles.values():
            handle.close()


if __name__ == '__main__':
    main()
