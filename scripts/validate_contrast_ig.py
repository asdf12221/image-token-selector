"""Fixed-budget generation test of candidate-mean-centered IG.

This removes the candidate-common logit direction. The gold condition is an
explicit oracle control, never a proposed answer-free selector.
"""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/contrast-ig-mask-validation-20261116'


def run(args):
    global OUT
    import numpy as np
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.visual_ig import per_image_means
    from scripts.run_visual_ig_ablation import prepare, option_letters
    from scripts.analyze_candidate_ig_structure import candidate_scores
    from scripts.validate_candidate_ig_selectors import write
    models.ROOT = protocols.ROOT = Path('/home/jingyue/icml2027')
    torch.set_num_threads(4)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    source = ROOT / 'results/layer-readout-ig-mask-validation-20261116'
    full = args.validation_size == 0
    selected = list(range(2739)) if full else json.loads((source / 'manifest.json').read_text())['indices']
    if full:
        OUT = ROOT / 'results/contrast-ig-mask-full-20261116'
    learned_path = ROOT / 'results/learned-layer-ig-selector-20261116/predictions.json'
    learned = {r['row_index']: r for r in json.loads(learned_path.read_text())}
    manifest = dict(indices=selected, methods=['model_contrast50', 'learned_contrast50', 'gold_contrast50_ORACLE'],
        definition='For each target, keep floor(N/2) largest values of A_target - mean_c A_c per image; fill other positions with original per-image mean.',
        label_policy='model/learned masks use original candidate probabilities or image-disjoint out-of-fold predictions. Gold label read only after constructing and generating both answer-free conditions.',
        warning='Same exploratory 256-question pilot; oracle gold contrast is diagnostic only. No hyperparameter sweep.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        learned_sha256=hashlib.sha256(learned_path.read_bytes()).hexdigest())
    if full:
        manifest['methods'] = ['learned_contrast50']
        manifest['warning'] = 'Full exploratory evaluation of image-disjoint OOF learned target contrast masks; chosen after 256-question pilot. Not external validation.'
    if (OUT / 'manifest.json').exists():
        assert json.loads((OUT / 'manifest.json').read_text()) == manifest
    else:
        write(OUT / 'manifest.json', manifest)
    rows = protocols.load_rows('spinbench')
    history = {r['row_index']: r for r in map(json.loads, (ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl').read_text().splitlines())} if full else None
    model_history = {r['row_index']: r for r in map(json.loads, (ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/model_keep_050/predictions.jsonl').read_text().splitlines())} if full else None
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    indices = selected[args.shard_index::args.shard_count]
    for ordinal, index in enumerate(indices):
        dest = OUT / f'rows/{index:05d}.json'
        if dest.exists():
            continue
        prior_path = ROOT / f'results/contrast-ig-mask-validation-20261116/rows/{index:05d}.json'
        if full and prior_path.exists():
            prior = json.loads(prior_path.read_text())
            prior['conditions'] = {n: prior['conditions'][n] for n in ('learned_contrast50', 'full_historical', 'gold_positive_historical_oracle')}
            prior['conditions']['model50_historical'] = model_history[index]
            prior['reused_from'] = str(prior_path)
            prior['reused_sha256'] = hashlib.sha256(prior_path.read_bytes()).hexdigest()
            write(dest, prior)
            continue
        start = time.monotonic()
        row = rows[index]
        inputs = prepare(adapter, protocols.sample('spinbench', row))
        saved = torch.load(ROOT / f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt', map_location='cpu', weights_only=True)
        features = tuple(r['original_features'].to(adapter.device) for r in saved)
        assert inputs.image_grid_thw.tolist() == [r['image_grid_thw'] for r in saved]
        means = per_image_means(features)
        letters = option_letters(row['problem'])
        paired = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        assert paired['letters'] == letters == learned[index]['letters']
        probabilities = paired['baseline_full']['option_probabilities']
        scores, vectors = candidate_scores(index, letters, probabilities, return_candidates=True)
        targets = dict(model_contrast50=max(letters, key=lambda c: probabilities[c]),
            learned_contrast50=learned[index]['predictions']['layer_readouts']['prediction'])
        if full:
            targets.pop('model_contrast50')
        conditions = {}

        def generate(name, target):
            masks = [np.argsort(-(np.asarray(vectors[target][j]) - s['common']), kind='stable')[:len(s['common'])//2].tolist() for j, s in enumerate(scores)]
            points = []
            for x, m, keep in zip(features, means, masks):
                changed = m.expand_as(x).clone()
                changed[keep] = x[keep]
                points.append(changed)
            model.model.rope_deltas = None
            feed = {k: v for k, v in inputs.items() if k != 'pixel_values'}
            with torch.inference_mode():
                out = model.generate(**feed, mm_encoder_outputs={'image': BaseModelOutputWithPooling(pooler_output=tuple(points))}, max_new_tokens=128, do_sample=False, use_cache=True)
            tokens = out[0, inputs.input_ids.shape[1]:].cpu().tolist()
            prediction = adapter.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            conditions[name] = dict(target=target, kept_indices=masks, prediction=prediction,
                generated_token_ids=tokens, score=protocols.score('spinbench', row, prediction))

        for name, target in targets.items():
            generate(name, target)
        # Oracle accessed only after both deployable masks have been generated.
        if full:
            conditions['full_historical'] = history[index]
            conditions['model50_historical'] = model_history[index]
            conditions['gold_positive_historical_oracle'] = json.loads((ROOT / f'results/gold-ig-positive-spinbench-20261115/rows/{index:05d}.json').read_text())['conditions']['main']
        else:
            generate('gold_contrast50_ORACLE', row['answer'].strip())
            prior = json.loads((source / f'rows/{index:05d}.json').read_text())
            for name in ('full_historical', 'model_top50', 'learned_hard_top50', 'gold_positive_historical_oracle'):
                conditions[name] = prior['conditions'][name]
        write(dest, dict(row_index=index, task=row['metadata']['task_type'], images=row['images'], conditions=conditions, seconds=time.monotonic()-start))
        write(OUT / f'progress-shard{args.shard_index}.json', dict(completed=ordinal+1, expected=len(indices), row_index=index))
        if (ordinal+1) % 20 == 0:
            print(f'completed={ordinal+1}/{len(indices)} row={index}', flush=True)
    summarize()


def summarize():
    from scripts.validate_candidate_ig_selectors import write
    records = [json.loads(p.read_text()) for p in sorted((OUT / 'rows').glob('*.json'))]
    expected = len(json.loads((OUT / 'manifest.json').read_text())['indices'])
    result = dict(completed=len(records), expected=expected, complete=len(records)==expected, conditions={})
    for name in records[0]['conditions']:
        correct = sum(r['conditions'][name]['score']['correct'] for r in records)
        gained = sum(r['conditions'][name]['score']['correct'] and not r['conditions']['full_historical']['score']['correct'] for r in records)
        lost = sum(not r['conditions'][name]['score']['correct'] and r['conditions']['full_historical']['score']['correct'] for r in records)
        result['conditions'][name] = dict(correct=correct, accuracy=correct/len(records), gained=gained, lost=lost)
    write(OUT / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
