"""SpinBench: replace randomly selected concatenated prompt embeddings by their mean."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def replace(embeds, percent, seed):
    import torch
    assert embeds.ndim == 3 and embeds.shape[0] == 1 and 0 <= percent <= 100
    n = embeds.shape[1]
    generator = torch.Generator(device='cpu').manual_seed(seed)
    indices = torch.randperm(n, generator=generator)[:n * percent // 100].to(embeds.device)
    out = embeds.clone()
    if len(indices):
        out[0, indices] = embeds[0].float().mean(dim=0).to(embeds.dtype)
    return out, indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--end', type=int, default=2739)
    p.add_argument('--percentages', type=int, nargs='+', default=[0, 10, 25, 50, 75, 100], choices=[0, 10, 25, 50, 75, 100])
    p.add_argument('--seed', type=int, default=20261101)
    a = p.parse_args()
    assert len(set(a.percentages)) == len(a.percentages)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    import torch
    torch.set_num_threads(4)
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score
    rows = load_rows('spinbench')
    assert 0 <= a.start < a.end <= len(rows)
    a.output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), ROOT/'evaluation/models.py', ROOT/'evaluation/protocols.py', ROOT/'datasets/SpinBench/test.jsonl']
    config = dict(protocol='concat-prompt-embedding-mean-v1', task='spinbench', model='Qwen3.5-9B', start=a.start, end=a.end,
        percentages=a.percentages, seed=a.seed, sampling='one seeded permutation per row; prefix floor(N*percent/100); nested across percentages',
        pool='all unpadded prompt positions, including image, text, chat and other special tokens',
        mean='FP32 mean over all original concatenated embeddings for the sample, cast back to original dtype',
        intervention='language model input embeddings after image feature insertion, prefill only; position ids and masks unchanged',
        budget=128, enable_thinking=False, do_sample=False,
        source_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources})
    cp = a.output/'config.json'
    if cp.exists():
        assert json.loads(cp.read_text()) == config, 'Checkpoint config mismatch'
    else:
        cp.write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    records = {}
    for percent in a.percentages:
        path = a.output/f'percent_{percent:03d}.jsonl'
        rs = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        assert len({r['row_index'] for r in rs}) == len(rs)
        assert all(a.start <= r['row_index'] < a.end and r['percent'] == percent for r in rs)
        records[percent] = {r['row_index']:r for r in rs}
    adapter = Qwen()
    (a.output/'model_config.json').write_text(json.dumps(adapter.metadata, ensure_ascii=False, indent=2)+'\n')
    lm = adapter.model.model.language_model
    original = lm.forward
    state = {}
    def forward(this, *args, **kwargs):
        embeds = kwargs.get('inputs_embeds')
        if embeds is not None and embeds.ndim == 3 and embeds.shape[1] > 1:
            assert state['calls'] == 0, 'Unexpected additional full prefill'
            mask = kwargs.get('attention_mask')
            if mask is not None and mask.ndim == 2:
                assert bool(mask.all()), 'Padded prompts are not supported'
            modified, indices = replace(embeds, state['percent'], a.seed + state['row_index'])
            state.update(calls=1, tokens=embeds.shape[1], replaced=len(indices))
            kwargs['inputs_embeds'] = modified
        return original(*args, **kwargs)
    lm.forward = types.MethodType(forward, lm)
    handles = {p:(a.output/f'percent_{p:03d}.jsonl').open('a', buffering=1) for p in a.percentages}
    try:
        for i in range(a.start, a.end):
            pending = [p for p in a.percentages if i not in records[p]]
            if not pending:
                continue
            spec = sample('spinbench', rows[i])
            for percent in pending:
                state.update(row_index=i, percent=percent, calls=0)
                start = time.monotonic()
                prediction, info = adapter.generate(spec, 128)
                assert state['calls'] == 1 and state['tokens'] == info['input_tokens']
                record = dict(row_index=i, id=str(rows[i].get('id', i)), percent=percent,
                    prediction=prediction, score=score('spinbench', rows[i], prediction), generation=info,
                    seconds=time.monotonic()-start, prompt_tokens=state['tokens'], replaced_tokens=state['replaced'])
                handles[percent].write(json.dumps(record, ensure_ascii=False)+'\n')
                handles[percent].flush(); os.fsync(handles[percent].fileno())
                records[percent][i] = record
                print(f'row={i} percent={percent} correct={record["score"]["correct"]} replaced={state["replaced"]}/{state["tokens"]} seconds={record["seconds"]:.1f}', flush=True)
    finally:
        for h in handles.values(): h.close()
        lm.forward = original


if __name__ == '__main__':
    main()
