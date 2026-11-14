"""Rank Qwen3.5 full-attention heads and evaluate activation steering on SpinBench."""
import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--calibration', type=int, default=64)
    ap.add_argument('--eval', type=int, default=256)
    ap.add_argument('--top-k', type=int, default=8)
    ap.add_argument('--scale', type=float, default=1.25)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    from evaluation.protocols import load_rows, sample, score
    from evaluation.models import Qwen

    rows = load_rows('spinbench')
    adapter = Qwen()
    model = adapter.model
    # Qwen3.5-9B has full attention every fourth decoder block; the other
    # blocks use gated delta/linear attention and are not attention heads.
    full_layers = []
    for i, layer in enumerate(model.model.language_model.layers):
        if hasattr(layer, 'self_attn'):
            full_layers.append(i)
    n_heads = model.config.text_config.num_attention_heads
    head_dim = model.config.text_config.head_dim
    modules = {(layer, head): model.model.language_model.layers[layer].self_attn.o_proj
               for layer in full_layers for head in range(n_heads)}

    norms = defaultdict(float); counts = defaultdict(int)
    def record_hook(key):
        def hook(module, inputs):
            x = inputs[0]
            if x.ndim != 3 or x.shape[1] <= 1:
                return
            y = x.reshape(x.shape[0], x.shape[1], n_heads, head_dim)
            value = y.float().pow(2).mean(dim=(0, 1, 3)).sqrt().detach().cpu()
            norms[key] += float(value.item()) if value.numel() == 1 else float(value[key[1]].item())
            counts[key] += 1
        return hook

    record_handles = [modules[k].register_forward_pre_hook(record_hook(k)) for k in modules]
    calibration_records = []
    for idx, row in enumerate(rows[:args.calibration]):
        start = time.monotonic()
        pred, info = adapter.generate(sample('spinbench', row), 128)
        metric = score('spinbench', row, pred)
        calibration_records.append({'row_index': idx, 'prediction': pred, 'score': metric,
                                    'generation': info, 'seconds': time.monotonic()-start})
        print(f'CAL [{idx+1}/{args.calibration}] {pred!r} {metric["correct"]}', flush=True)
    for h in record_handles:
        h.remove()

    ranked = sorted(({'layer': l, 'head': h, 'mean_norm': norms[(l, h)] / max(1, counts[(l, h)])}
                     for l, h in modules), key=lambda x: x['mean_norm'], reverse=True)
    selected = ranked[:args.top_k]
    selected_keys = {(x['layer'], x['head']) for x in selected}
    baseline = []
    for idx, row in enumerate(rows[:args.eval]):
        start = time.monotonic()
        pred, info = adapter.generate(sample('spinbench', row), 128)
        baseline.append({'row_index': idx, 'prediction': pred, 'score': score('spinbench', row, pred),
                         'generation': info, 'seconds': time.monotonic()-start})
        print(f'BASE [{idx+1}/{args.eval}] {pred!r}', flush=True)

    def steer_hook(layer, head):
        def hook(module, inputs):
            x = inputs[0]
            if x.ndim != 3 or x.shape[1] <= 1:
                return
            y = x.reshape(x.shape[0], x.shape[1], n_heads, head_dim).clone()
            y[:, :, head, :] *= args.scale
            return (y.reshape_as(x),) + inputs[1:]
        return hook

    steer_handles = [modules[k].register_forward_pre_hook(steer_hook(*k)) for k in selected_keys]
    steered = []
    for idx, row in enumerate(rows[:args.eval]):
        start = time.monotonic()
        pred, info = adapter.generate(sample('spinbench', row), 128)
        steered.append({'row_index': idx, 'prediction': pred, 'score': score('spinbench', row, pred),
                        'generation': info, 'seconds': time.monotonic()-start})
        print(f'STEER [{idx+1}/{args.eval}] {pred!r}', flush=True)
    for h in steer_handles:
        h.remove()

    def summary(records):
        return {'count': len(records), 'correct': sum(x['score']['correct'] for x in records),
                'accuracy': sum(x['score']['correct'] for x in records) / len(records)}
    result = {
        'model': adapter.metadata, 'task': 'spinbench', 'calibration_count': args.calibration,
        'eval_count': args.eval, 'full_attention_layers': full_layers,
        'num_attention_heads': n_heads, 'head_dim': head_dim,
        'ranking_method': 'mean RMS of per-head input to o_proj during calibration prefill',
        'selected_heads': selected, 'steering_scale': args.scale,
        'calibration': summary(calibration_records), 'baseline': summary(baseline),
        'steered': summary(steered),
    }
    (args.output/'head_ranking.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str)+'\n')
    (args.output/'calibration.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False, default=str) for x in calibration_records)+'\n')
    (args.output/'baseline.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False, default=str) for x in baseline)+'\n')
    (args.output/'steered.jsonl').write_text('\n'.join(json.dumps(x, ensure_ascii=False, default=str) for x in steered)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
