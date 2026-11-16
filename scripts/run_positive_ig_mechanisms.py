"""GPU pilot: question-conditioned scores without gold, then offline gold audit.

Uses the pre-existing 59-question exploratory sample. All score definitions and
intervention conditions are fixed before reading the evaluation gold IG labels.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESOURCE = Path('/home/jingyue/icml2027')
OUT = ROOT / 'results/positive-ig-mechanisms-20261116'
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
METHODS = ('late_attention', 'late_value_norm', 'late_value_question_alignment',
           'late_cosine_question', 'late_centered_growth', 'mean_attention')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    import numpy as np
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv
    import evaluation.models as models
    import evaluation.protocols as protocols
    from scripts.run_visual_ig_ablation import prepare, option_letters
    from evaluation.visual_ig import per_image_means
    models.ROOT = protocols.ROOT = RESOURCE
    torch.set_num_threads(4)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    config = json.loads((ROOT / 'results/gold-ig-sae-spinbench-20261112/config.json').read_text())
    indices = config['row_indices'][:args.limit] if args.limit else config['row_indices']
    manifest = dict(indices=indices, layers=list(LAYERS), methods=list(METHODS),
        source_sha256=digest(Path(__file__)), sample='Previously fixed 59-question task-stratified sample; exploratory only.',
        selection='Each method keeps floor(N/2) original tokens per image, filling other positions with original image mean.',
        label_policy='No gold used to construct six heuristic scores or their masks. Gold signs/positive-only masks are loaded afterward for diagnostic/oracle comparisons only.',
        metric='Candidate-letter argmax accuracy, NOT freely generated answer accuracy.',
        attention='Exact last-prompt-position full-attention query including QK norm, multimodal RoPE, output gate and W_o; diagnostics do not modify model attention.',
        alignment='Per-token contribution at layer l dotted with difference of original and all-mean last-position block outputs; observational heuristic, not a causal attribution.',
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if (OUT / 'manifest.json').exists():
        assert json.loads((OUT / 'manifest.json').read_text()) == manifest
    else:
        write(OUT / 'manifest.json', manifest)
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    write(OUT / 'model_environment.json', adapter.metadata)
    rows = protocols.load_rows('spinbench')
    for ordinal, index in enumerate(indices):
        dest = OUT / 'rows' / f'{index:05d}.json'
        if dest.exists():
            continue
        started = time.monotonic()
        write(OUT / 'progress.json', dict(status='running', row_index=index, completed=ordinal, expected=len(indices)))
        row = rows[index]
        # Build model inputs and all heuristic scores before accessing labels.
        inputs = prepare(adapter, protocols.sample('spinbench', row))
        feature_path = ROOT / f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt'
        saved = torch.load(feature_path, map_location='cpu', weights_only=True)
        features = tuple(r['original_features'].to(adapter.device) for r in saved)
        assert inputs.image_grid_thw.tolist() == [r['image_grid_thw'] for r in saved]
        counts = [len(x) for x in features]
        visual = (inputs.input_ids[0] == model.config.image_token_id).nonzero().flatten()
        assert len(visual) == sum(counts)
        means = per_image_means(features)
        mean_features = tuple(m.expand_as(x) for m, x in zip(means, features))
        feed = {k: v for k, v in inputs.items() if k != 'pixel_values'}
        with torch.inference_mode():
            positions, _ = model.model.get_rope_index(input_ids=inputs.input_ids,
                mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=inputs.image_grid_thw,
                attention_mask=inputs.attention_mask)
        feed['position_ids'] = positions
        letters = option_letters(row['problem'])
        encoded = [adapter.processor.tokenizer.encode(c, add_special_tokens=False) for c in letters]
        assert all(len(ids) == 1 for ids in encoded)
        ids = [v[0] for v in encoded]

        def forward(points, capture=False):
            states, attention, contributions, handles = {}, {}, {}, []
            if capture:
                for layer in LAYERS:
                    block = model.model.language_model.layers[layer]

                    def block_hook(module, arguments, output, layer=layer):
                        h = output[0] if isinstance(output, tuple) else output
                        states[layer] = (h[0, visual].detach().cpu(), h[0, -1].detach().cpu())

                    def attention_hook(module, arguments, kwargs, layer=layer):
                        h = kwargs['hidden_states']
                        n = h.shape[1]
                        q, gate = module.q_proj(h).view(1, n, -1, 2 * module.head_dim).chunk(2, dim=-1)
                        gate = gate[0, -1].flatten().sigmoid()
                        q = module.q_norm(q.reshape(1, n, -1, module.head_dim)).transpose(1, 2)
                        k = module.k_norm(module.k_proj(h).view(1, n, -1, module.head_dim)).transpose(1, 2)
                        v = module.v_proj(h).view(1, n, -1, module.head_dim).transpose(1, 2)
                        q, k = apply_rotary_pos_emb(q, k, *kwargs['position_embeddings'])
                        k = repeat_kv(k, module.num_key_value_groups)
                        v = repeat_kv(v, module.num_key_value_groups)
                        logits = (q[:, :, -1:, :] @ k.transpose(-2, -1)) * module.scaling
                        mask = kwargs.get('attention_mask')
                        if mask is not None:
                            logits = logits + mask[:, :, -1:, :]
                        a = logits.float().softmax(-1).to(q.dtype)[0, :, 0]
                        attention[layer] = a[:, visual].float().mean(0).cpu()
                        # Each row is its exact algebraic contribution to the
                        # last-position attention output at this fixed input.
                        combined = (a[:, :, None] * v[0]).transpose(0, 1).reshape(n, -1) * gate
                        c = module.o_proj(combined[visual])
                        contributions[layer] = c.detach().cpu()
                        # Check reconstruction of the complete attention output
                        # in the forward hook; tiny BF16 reduction differences
                        # are recorded rather than claimed bit-exact.
                        module._pilot_reconstructed = module.o_proj(combined.sum(0)).detach()

                    def output_hook(module, arguments, kwargs, output, layer=layer):
                        actual = output[0][0, -1]
                        reconstructed = module._pilot_reconstructed
                        del module._pilot_reconstructed
                        error = float((actual.float() - reconstructed.float()).norm() / actual.float().norm().clamp_min(1e-8))
                        assert error < .03, (layer, error)
                        attention_errors.append(error)

                    handles.append(block.register_forward_hook(block_hook))
                    handles.append(block.self_attn.register_forward_pre_hook(attention_hook, with_kwargs=True))
                    handles.append(block.self_attn.register_forward_hook(output_hook, with_kwargs=True))
            attention_errors = []
            try:
                with torch.inference_mode():
                    out = model(**feed, mm_encoder_outputs={'image': BaseModelOutputWithPooling(pooler_output=points)},
                        use_cache=False, logits_to_keep=1, return_dict=True)
                logits = out.logits[0, -1, ids].float().cpu()
            finally:
                for handle in handles:
                    handle.remove()
            return logits, states, attention, contributions, attention_errors

        full_logits, full_h, attn, contributions, errors = forward(features, True)
        mean_logits, mean_h, _, _, errors_mean = forward(mean_features, True)
        layer_scores = {}
        for layer in LAYERS:
            h, q = (x.float() for x in full_h[layer])
            hm, qm = (x.float() for x in mean_h[layer])
            c = contributions[layer].float()
            dq = q - qm
            metrics = dict(attention=attn[layer].numpy(), value_norm=c.norm(dim=-1).numpy(),
                value_question_alignment=(c @ dq / dq.norm().clamp_min(1e-8)).numpy(),
                original_minus_mean_norm=(h - hm).norm(dim=-1).numpy())
            for name in ('norm', 'centered_norm', 'cosine_question'):
                metrics[name] = np.zeros(len(visual))
            offset = 0
            for n in counts:
                hi = h[offset:offset + n]
                mu = hi.mean(0)
                hc = hi - mu
                qc = q - mu
                metrics['norm'][offset:offset+n] = hi.norm(dim=-1).numpy()
                metrics['centered_norm'][offset:offset+n] = hc.norm(dim=-1).numpy()
                metrics['cosine_question'][offset:offset+n] = torch.nn.functional.cosine_similarity(hc, qc[None], dim=-1).numpy()
                offset += n
            layer_scores[layer] = metrics
        heuristic_scores = dict(late_attention=layer_scores[31]['attention'],
            late_value_norm=layer_scores[31]['value_norm'],
            late_value_question_alignment=layer_scores[31]['value_question_alignment'],
            late_cosine_question=layer_scores[31]['cosine_question'],
            late_centered_growth=layer_scores[31]['centered_norm'] / np.maximum(layer_scores[3]['centered_norm'], 1e-8),
            mean_attention=np.mean([layer_scores[l]['attention'] for l in LAYERS], axis=0))

        def split(x):
            return np.split(x, np.cumsum(counts)[:-1])

        masks = {name: [np.argsort(-s, kind='stable')[:len(s)//2].tolist() for s in split(scores)] for name, scores in heuristic_scores.items()}
        # Only now load gold IG and the correct answer, for offline comparisons.
        attr_path = ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{index:05d}.json'
        attr = json.loads(attr_path.read_text())
        assert attr['tokens_per_image'] == counts
        masks['gold_positive_oracle'] = [np.flatnonzero(np.asarray(s) > 0).tolist() for s in attr['scores']]
        masks['random50'] = [np.random.default_rng(20261116 + index * 100 + j).permutation(n)[:n//2].tolist() for j, n in enumerate(counts)]
        results = {}
        for name, chosen in masks.items():
            points = []
            for x, mean, keep in zip(features, means, chosen):
                changed = mean.expand_as(x).clone()
                changed[keep] = x[keep]
                points.append(changed)
            logits, *_ = forward(tuple(points))
            results[name] = dict(option_logits=logits.tolist(), prediction=letters[int(logits.argmax())], kept_indices=chosen)
        for name, logits in [('full', full_logits), ('all_mean', mean_logits)]:
            results[name] = dict(option_logits=logits.tolist(), prediction=letters[int(logits.argmax())])
        for result in results.values():
            result['correct'] = result['prediction'] == row['answer'].strip()
        record = dict(row_index=index, task=row['metadata']['task_type'], images=row['images'], counts=counts,
            option_letters=letters, answer=row['answer'].strip(), gold_ig=attr['scores'],
            features_sha256=digest(feature_path), gold_ig_sha256=digest(attr_path),
            scores={name: [a.tolist() for a in split(values)] for name, values in heuristic_scores.items()},
            layer_scores={str(layer): {name: [v.tolist() for v in split(values)] for name, values in metrics.items()} for layer, metrics in layer_scores.items()},
            attention_reconstruction_max_relative_error=max(errors + errors_mean),
            conditions=results, seconds=time.monotonic() - started)
        write(dest, record)
        print(f'row={index} completed={ordinal+1}/{len(indices)} seconds={record["seconds"]:.1f}', flush=True)
    write(OUT / 'progress.json', dict(status='complete', completed=len(indices), expected=len(indices)))
    summarize()


def summarize():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    records = [json.loads(p.read_text()) for p in sorted((OUT / 'rows').glob('*.json'))]
    if not records:
        return
    manifest = json.loads((OUT / 'manifest.json').read_text())
    summary = dict(questions=len(records), expected=len(manifest['indices']), complete=len(records) == len(manifest['indices']),
        metric=manifest['metric'], sample_warning=manifest['sample'], conditions={}, scores={}, layer_metrics={})
    base = np.array([r['conditions']['full']['correct'] for r in records])
    for name in records[0]['conditions']:
        correct = np.array([r['conditions'][name]['correct'] for r in records])
        summary['conditions'][name] = dict(correct=int(correct.sum()), accuracy=float(correct.mean()),
            delta_pp=100 * float(correct.mean() - base.mean()), gained=int((correct & ~base).sum()), lost=int((~correct & base).sum()))

    def metric(score_getter):
        aucs, precision, recalls, negative = [], [], [], []
        for r in records:
            for ig, score in zip(r['gold_ig'], score_getter(r)):
                ig, score = np.asarray(ig), np.asarray(score)
                y = ig > 0
                if y.any() and (~y).any():
                    aucs.append(float(roc_auc_score(y, score)))
                keep = np.argsort(-score, kind='stable')[:len(ig)//2]
                precision.append(float(y[keep].mean()))
                if np.maximum(ig, 0).sum() > 0:
                    recalls.append(float(np.maximum(ig[keep], 0).sum() / np.maximum(ig, 0).sum()))
                if np.maximum(-ig, 0).sum() > 0:
                    negative.append(float(np.maximum(-ig[keep], 0).sum() / np.maximum(-ig, 0).sum()))
        return dict(mean_within_image_auc=float(np.mean(aucs)), top50_positive_precision=float(np.mean(precision)),
            top50_positive_ig_mass_recall=float(np.mean(recalls)), top50_negative_ig_mass_exposure=float(np.mean(negative)))

    for method in METHODS:
        summary['scores'][method] = metric(lambda r: r['scores'][method])
    for layer in LAYERS:
        summary['layer_metrics'][str(layer)] = {name: metric(lambda r, name=name, layer=layer: r['layer_scores'][str(layer)][name]) for name in records[0]['layer_scores'][str(layer)]}
    write(OUT / 'summary.json', summary)
    print(json.dumps(summary['conditions'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--validate-candidates', action='store_true')
    parser.add_argument('--validate-learned', action='store_true')
    parser.add_argument('--validate-layer-readouts', action='store_true')
    parser.add_argument('--validate-contrast', action='store_true')
    parser.add_argument('--validate-direct-tokens', action='store_true')
    parser.add_argument('--token-phase', choices=['core', 'learned', 'pattern'], default='core')
    parser.add_argument('--validation-size', type=int, default=256)
    parser.add_argument('--spectral-analysis', action='store_true')
    parser.add_argument('--collect-readouts', action='store_true')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        if args.validate_direct_tokens:
            from scripts.validate_direct_token_selector import run as validate_direct
            validate_direct(args)
        elif args.validate_contrast:
            from scripts.validate_contrast_ig import run as validate_contrast
            validate_contrast(args)
        elif args.collect_readouts:
            from scripts.collect_layer_answer_readouts import run as collect_readouts
            collect_readouts(args)
        elif args.spectral_analysis:
            from scripts.analyze_spectral_ig import run as spectral_analysis
            spectral_analysis(args)
        elif args.validate_candidates or args.validate_learned or args.validate_layer_readouts:
            from scripts.validate_candidate_ig_selectors import run as validate_candidates
            validate_candidates(args)
        else:
            run(args)
