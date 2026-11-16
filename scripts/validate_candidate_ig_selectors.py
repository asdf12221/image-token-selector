"""Generation pilot for fixed, gold-free all-candidate IG combinations."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = Path('/home/jingyue/icml2027')
OUT = ROOT / 'results/candidate-ig-selector-validation-20261116'
METHODS = ('common_positive', 'common_top50', 'posterior_top50', 'consensus_top50', 'random50')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def run(args):
    global OUT, METHODS
    learned = None
    if getattr(args, 'validate_learned', False) or getattr(args, 'validate_layer_readouts', False):
        folder = 'learned-layer-ig-selector-20261116' if getattr(args, 'validate_layer_readouts', False) else 'learned-candidate-ig-selector-20261116'
        validation_folder = 'layer-readout-ig-mask-validation-20261116' if getattr(args, 'validate_layer_readouts', False) else 'learned-candidate-ig-mask-validation-20261116'
        OUT = ROOT / 'results' / validation_folder
        METHODS = ('learned_hard_top50', 'learned_weighted_top50', 'model_top50')
        learned = {r['row_index']: r for r in json.loads((ROOT / 'results' / folder / 'predictions.json').read_text())}
        if args.validation_size == 0:
            OUT = ROOT / 'results/layer-readout-ig-mask-full-20261116'
            METHODS = ('learned_hard_top50',)
    import numpy as np
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from scripts.run_visual_ig_ablation import prepare, option_letters
    from scripts.analyze_candidate_ig_structure import candidate_scores
    from evaluation.visual_ig import per_image_means
    models.ROOT = protocols.ROOT = RESOURCE
    torch.set_num_threads(4)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    rows = protocols.load_rows('spinbench')
    pilot = json.loads((ROOT / 'results/gold-ig-sae-spinbench-20261112/config.json').read_text())['row_indices']
    excluded_images = {name for i in pilot for name in rows[i]['images']}
    eligible = [i for i, row in enumerate(rows) if not set(row['images']) & excluded_images]
    selected = list(range(len(rows))) if args.validation_size == 0 else sorted(sorted(eligible, key=lambda i: hashlib.sha256(f'20261116:candidate-validation:{i}'.encode()).digest())[:args.validation_size])
    manifest = dict(indices=selected, eligible=len(eligible), sample_size=args.validation_size,
        excluded_pilot_questions=pilot, excluded_pilot_images=len(excluded_images),
        selection_seed='20261116:candidate-validation:row_index; hash-rank then first N',
        methods=list(METHODS), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        label_policy='All candidates enter scores equally; no correct answer used to build selector masks. Historical baseline probabilities are original model predictions. Gold only for scoring and oracle reference.',
        sample_warning='Exploratory generation pilot with no images shared with the 59-question activation sample. All-candidate structural diagnostics previously examined all 2739 questions; this is NOT an untouched final test set.',
        metric='Original-prompt freely generated answer accuracy; greedy non-thinking, 128 new tokens.',
        comparison='Same-question historical full-visual and gold-positive runs; native/cached/history identity checked on first two selected rows.',
        consensus_ties='descending fraction of candidate targets with positive IG, then descending mean IG, then original index')
    if learned is not None:
        prediction_source = ROOT / 'results' / folder / 'predictions.json'
        manifest['supervised_training'] = dict(source=str(prediction_source), source_sha256=hashlib.sha256(prediction_source.read_bytes()).hexdigest(),
            model='layer_readouts' if getattr(args, 'validate_layer_readouts', False) else 'ig_and_intervention',
            policy='Five-fold predictions: all transitively image-connected questions excluded from each test prediction training fold. Training uses correct candidate labels; inference does not.')
    if args.validation_size == 0:
        manifest['sample_warning'] = 'Full SpinBench exploratory evaluation of image-disjoint out-of-fold masks. Not a new external test set; method chosen after pilot analysis.'
        manifest['sample_size'] = len(selected)
        manifest['excluded_pilot_questions'] = []
        manifest['excluded_pilot_images'] = 0
        manifest['selection_seed'] = 'all rows, no sample selection'
    if (OUT / 'manifest.json').exists():
        assert json.loads((OUT / 'manifest.json').read_text()) == manifest
    else:
        write(OUT / 'manifest.json', manifest)
    history = {r['row_index']: r for r in map(json.loads, (ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl').read_text().splitlines())}
    model_history = {r['row_index']: r for r in map(json.loads, (ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/model_keep_050/predictions.jsonl').read_text().splitlines())} if args.validation_size == 0 else None
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    write(OUT / 'model_environment.json', adapter.metadata)
    indices = selected[args.shard_index::args.shard_count]
    progress_path = OUT / (f'progress-shard{args.shard_index}.json' if args.shard_count > 1 else 'progress.json')
    for ordinal, index in enumerate(indices):
        dest = OUT / 'rows' / f'{index:05d}.json'
        if dest.exists():
            continue
        pilot_path = ROOT / f'results/layer-readout-ig-mask-validation-20261116/rows/{index:05d}.json'
        if args.validation_size == 0 and pilot_path.exists():
            prior = json.loads(pilot_path.read_text())
            prior['conditions'] = {name: prior['conditions'][name] for name in ('learned_hard_top50', 'full_historical', 'gold_positive_historical_oracle')}
            prior['conditions']['model50_historical'] = model_history[index]
            prior['reused_from'] = str(pilot_path)
            prior['reused_sha256'] = hashlib.sha256(pilot_path.read_bytes()).hexdigest()
            write(dest, prior)
            continue
        started = time.monotonic()
        write(progress_path, dict(status='running', row_index=index, completed=ordinal, expected=len(indices)))
        row = rows[index]
        inputs = prepare(adapter, protocols.sample('spinbench', row))
        saved = torch.load(ROOT / f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt', map_location='cpu', weights_only=True)
        features = tuple(r['original_features'].to(adapter.device) for r in saved)
        assert inputs.image_grid_thw.tolist() == [r['image_grid_thw'] for r in saved]
        means = per_image_means(features)
        letters = option_letters(row['problem'])
        paired = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        assert letters == paired['letters']
        scores, candidate_vectors = candidate_scores(index, letters, paired['baseline_full']['option_probabilities'], return_candidates=True)
        if learned is not None:
            assert learned[index]['letters'] == letters
            setting = 'layer_readouts' if getattr(args, 'validate_layer_readouts', False) else 'ig_and_intervention'
            teacher = learned[index]['predictions'][setting]
            teacher_probs = np.asarray(teacher['probabilities'])
            teacher_target = letters[int(teacher_probs.argmax())]
        masks = {method: [] for method in METHODS}
        for j, (x, s) in enumerate(zip(features, scores)):
            n = len(x)
            if learned is not None:
                masks['learned_hard_top50'].append(np.argsort(-np.asarray(candidate_vectors[teacher_target][j]), kind='stable')[:n//2].tolist())
                if 'learned_weighted_top50' in masks:
                    weighted = teacher_probs @ np.asarray([candidate_vectors[c][j] for c in letters])
                    masks['learned_weighted_top50'].append(np.argsort(-weighted, kind='stable')[:n//2].tolist())
                if 'model_top50' in masks:
                    masks['model_top50'].append(np.argsort(-s['model_target'], kind='stable')[:n//2].tolist())
            else:
                masks['common_positive'].append(np.flatnonzero(s['common'] > 0).tolist())
                masks['common_top50'].append(np.argsort(-s['common'], kind='stable')[:n//2].tolist())
                masks['posterior_top50'].append(np.argsort(-s['posterior_mean'], kind='stable')[:n//2].tolist())
                masks['consensus_top50'].append(np.lexsort((np.arange(n), -s['common'], -s['consensus_positive']))[:n//2].tolist())
                masks['random50'].append(np.random.default_rng(20261116 + index * 100 + j).permutation(n)[:n//2].tolist())

        def generate(points, native=False):
            feed = dict(inputs) if native else {k: v for k, v in inputs.items() if k != 'pixel_values'}
            if not native:
                feed['mm_encoder_outputs'] = {'image': BaseModelOutputWithPooling(pooler_output=points)}
            model.model.rope_deltas = None
            with torch.inference_mode():
                out = model.generate(**feed, max_new_tokens=128, do_sample=False, use_cache=True)
            tokens = out[0, inputs.input_ids.shape[1]:].cpu().tolist()
            prediction = adapter.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            return dict(prediction=prediction, generated_token_ids=tokens, generated_tokens=len(tokens),
                budget_exhausted=len(tokens) >= 128, score=protocols.score('spinbench', row, prediction))

        smoke = None
        if ordinal < 2:
            native, cached = generate(features, True), generate(features)
            assert native['generated_token_ids'] == cached['generated_token_ids']
            assert cached['prediction'] == history[index]['prediction'], ('historical mismatch', index)
            smoke = dict(native_cached_tokens_exact=True, historical_prediction_exact=True)
        conditions = {}
        for method, chosen in masks.items():
            points = []
            for x, m, keep in zip(features, means, chosen):
                changed = m.expand_as(x).clone()
                changed[keep] = x[keep]
                points.append(changed)
            result = generate(tuple(points))
            result['kept_indices'] = chosen
            conditions[method] = result
        # Gold-dependent artifacts accessed only after constructing and running
        # every label-free condition.
        oracle = json.loads((ROOT / f'results/gold-ig-positive-spinbench-20261115/rows/{index:05d}.json').read_text())['conditions']['main']
        conditions['full_historical'] = history[index]
        conditions['gold_positive_historical_oracle'] = oracle
        if model_history is not None:
            conditions['model50_historical'] = model_history[index]
        write(dest, dict(row_index=index, task=row['metadata']['task_type'], images=row['images'],
            counts=[len(x) for x in features], conditions=conditions, smoke=smoke, seconds=time.monotonic() - started))
        if args.validation_size or (ordinal + 1) % 25 == 0:
            print(f'row={index} completed={ordinal+1}/{len(indices)} seconds={time.monotonic()-started:.1f}', flush=True)
    write(progress_path, dict(status='complete', completed=len(indices), expected=len(indices)))
    summarize()


def summarize():
    records = [json.loads(p.read_text()) for p in sorted((OUT / 'rows').glob('*.json'))]
    if not records:
        return
    manifest = json.loads((OUT / 'manifest.json').read_text())
    result = dict(completed=len(records), expected=len(manifest['indices']), complete=len(records) == len(manifest['indices']),
        sample_warning=manifest['sample_warning'], metric=manifest['metric'], conditions={})
    for name in records[0]['conditions']:
        correct = sum(r['conditions'][name]['score']['correct'] for r in records)
        gained = sum(r['conditions'][name]['score']['correct'] and not r['conditions']['full_historical']['score']['correct'] for r in records)
        lost = sum(not r['conditions'][name]['score']['correct'] and r['conditions']['full_historical']['score']['correct'] for r in records)
        result['conditions'][name] = dict(correct=correct, accuracy=correct / len(records), gained=gained, lost=lost, delta_pp=100 * (gained - lost) / len(records))
    write(OUT / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
