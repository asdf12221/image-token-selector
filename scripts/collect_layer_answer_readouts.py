"""Collect candidate-letter readouts at every original-prompt decoder layer."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = Path('/home/jingyue/icml2027')
OUT = ROOT / 'results/layer-answer-readouts-20261116'


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def run(args):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from scripts.run_visual_ig_ablation import prepare, option_letters
    models.ROOT = protocols.ROOT = RESOURCE
    torch.set_num_threads(3)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    rows = protocols.load_rows('spinbench')
    indices = list(range(args.shard_index, len(rows), args.shard_count))
    model_adapter = models.Qwen()
    model = model_adapter.model
    model.requires_grad_(False)
    write(OUT / f'shard{args.shard_index}_config.json', dict(indices=indices, shard_count=args.shard_count,
        gpu=args.gpu, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='No answers used in model forward or readout. Intermediate residuals are passed through final RMSNorm and candidate head rows; uncalibrated diagnostic logit lens.',
        environment=model_adapter.metadata))
    for ordinal, index in enumerate(indices):
        dest = OUT / 'rows' / f'{index:05d}.json'
        if dest.exists():
            continue
        row = rows[index]
        inputs = prepare(model_adapter, protocols.sample('spinbench', row))
        saved = torch.load(ROOT / f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt', map_location='cpu', weights_only=True)
        features = tuple(r['original_features'].to(model_adapter.device) for r in saved)
        assert inputs.image_grid_thw.tolist() == [r['image_grid_thw'] for r in saved]
        feed = {k: v for k, v in inputs.items() if k != 'pixel_values'}
        with torch.inference_mode():
            feed['position_ids'], _ = model.model.get_rope_index(input_ids=inputs.input_ids,
                mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=inputs.image_grid_thw,
                attention_mask=inputs.attention_mask)
        letters = option_letters(row['problem'])
        ids = [model_adapter.processor.tokenizer.encode(c, add_special_tokens=False) for c in letters]
        assert all(len(v) == 1 for v in ids)
        ids = [v[0] for v in ids]
        weights = model.lm_head.weight[ids].float()
        readouts = {}
        handles = []
        previous = None
        for layer, block in enumerate(model.model.language_model.layers):
            def hook(module, arguments, output, layer=layer):
                nonlocal previous
                h = output[0] if isinstance(output, tuple) else output
                q = h[0, -1]
                normalized = model.model.language_model.norm(q)
                logits = torch.nn.functional.linear(normalized.float(), weights)
                readouts[str(layer)] = dict(candidate_logits=logits.detach().cpu().tolist(),
                    last_position_norm=float(q.float().norm()),
                    relative_layer_change=float((q.float() - previous).norm() / previous.norm().clamp_min(1e-8)) if previous is not None else None)
                previous = q.float()
            handles.append(block.register_forward_hook(hook))
        try:
            with torch.inference_mode():
                output = model(**feed, mm_encoder_outputs={'image': BaseModelOutputWithPooling(pooler_output=features)},
                    use_cache=False, logits_to_keep=1, return_dict=True)
            logits = output.logits[0, -1, ids].float().cpu().tolist()
        finally:
            for handle in handles:
                handle.remove()
        assert len(readouts) == 32
        diff = max(abs(a - b) for a, b in zip(logits, readouts['31']['candidate_logits']))
        assert diff < .26, (index, diff)
        write(dest, dict(row_index=index, letters=letters, layers=readouts, original_candidate_logits=logits,
            final_readout_max_logit_error=diff))
        if (ordinal + 1) % 25 == 0:
            write(OUT / f'shard{args.shard_index}_progress.json', dict(completed=ordinal + 1, expected=len(indices), row_index=index))
            print(f'readouts shard={args.shard_index} completed={ordinal+1}/{len(indices)}', flush=True)
    write(OUT / f'shard{args.shard_index}_progress.json', dict(status='complete', completed=len(indices), expected=len(indices)))
