"""Enhance V at exactly the task-frequency masks used in the mean ablation."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import prepare, write_json
from evaluation.visual_hotspot_boost import hotspot_positions
from evaluation.visual_value_projection import VisualValueProjection

MASK_SOURCE = ROOT/'results/task-hotspot-mean-percent-spinbench-20261103'
EVAL_SOURCE = ROOT/'results/ig-selected-v-factor-sweep-20261103/selection_plan.jsonl'
FEATURES = ROOT/'results/object-region-spinbench-20261103/rows'
BASELINE = ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
PERCENTS = (10, 25, 50, 75)
FACTORS = (2.0, 3.0, 4.0, 8.0)
TARGETS = ('task_freq', 'random')
SMOKE = (0, 315, 900, 2205, 2619)
SOURCES = ('evaluation/visual_hotspot_boost.py', 'evaluation/visual_value_projection.py',
           'scripts/run_task_hotspot_v_boost.py', 'scripts/run_task_hotspot_v_boost_campaign.py',
           'scripts/summarize_task_hotspot_v_boost.py', 'scripts/launch_task_hotspot_v_boost.py',
           'evaluation/models.py', 'evaluation/protocols.py', 'scripts/run_visual_ig_ablation.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_campaign(output):
    output.mkdir(parents=True, exist_ok=True)
    previous = json.loads((MASK_SOURCE/'manifest.json').read_text())
    assert sha(MASK_SOURCE/'selection_plan.jsonl') == previous['selection_plan_sha256']
    assert sha(MASK_SOURCE/'training_rankings.json') == previous['training_rankings_sha256']
    plan = (MASK_SOURCE/'selection_plan.jsonl').read_bytes()
    evaluation = EVAL_SOURCE.read_bytes()
    items = [json.loads(line) for line in plan.splitlines()]
    metadata = [json.loads(line) for line in evaluation.splitlines()]
    assert len(items) == len(metadata) == 2739
    for i, (item, meta) in enumerate(zip(items, metadata)):
        assert item['row_index'] == meta['row_index'] == i
        assert item['task'] == meta['task'] and item['features_sha256'] == meta['features_sha256']
        assert [im['tokens'] for im in item['images']] == meta['tokens_per_image']
        for im in item['images']:
            for p in PERCENTS:
                expected = im['tokens']*p//100 if not im['no_training_support'] else 0
                assert len(im['masks'][f'task_freq_{p:03d}']) == len(im['masks'][f'random_{p:03d}']) == expected
    inputs = [MASK_SOURCE/'manifest.json', MASK_SOURCE/'summary.json', EVAL_SOURCE, BASELINE,
              ROOT/'results/ig-selected-v-projection-20261103/summary.json',
              ROOT/'results/ig-selected-v-factor-sweep-20261103/summary.json']
    manifest = dict(protocol='task-frequent-visual-v-projection-boost-v1', expected=2739,
                    model='Qwen3.5-9B', percentages=list(PERCENTS), factors=list(FACTORS),
                    targets=list(TARGETS), budget=128, seed=previous['seed'], smoke_indices=list(SMOKE),
                    selection='Byte-identical task-frequency and random masks from previous percentage mean ablation; discovery-only Model-IG top10% frequency, task x exact merged grid.',
                    intervention='Selected visual v_proj outputs *= factor during standard complete prefill, before attention and cache insertion.',
                    layer_scope='All 8 full_attention layers [3,7,11,15,19,23,27,31]; no direct edits to Q/K, 24 linear_attention layers, post-merger features or decode text.',
                    controls='Fresh factor1 baseline per question and byte-identical matched random masks for every percentage and factor.',
                    scoring='Historical prompt, 128-token greedy generation, historical parser; option probabilities are a separate secondary metric.',
                    identity_gate='Five smoke rows: factor1 hooks exactly match unhooked generated tokens and first-option logits, native and historical baseline text.',
                    no_gold_label_used_for_masks=True, mask_source=str(MASK_SOURCE.relative_to(ROOT)),
                    no_training_support_image_instances=previous['no_training_support_image_instances'],
                    heldout_supported_questions=previous['heldout_supported_questions'],
                    holdout_limit=previous['holdout_limit'],
                    fallback='No discovery support: keep that image unmodified, with empty masks in both conditions.',
                    source_sha256={f:sha(ROOT/f) for f in SOURCES},
                    input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
                    model_config_sha256=sha(ROOT/'models/Qwen3.5-9B/config.json'),
                    dataset_sha256=sha(ROOT/'datasets/SpinBench/test.jsonl'),
                    selection_plan_sha256=hashlib.sha256(plan).hexdigest(),
                    evaluation_plan_sha256=hashlib.sha256(evaluation).hexdigest(),
                    training_rankings_sha256=previous['training_rankings_sha256'])
    with (output/'manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output/'manifest.json').exists():
            assert json.loads((output/'manifest.json').read_text()) == manifest, 'Campaign provenance changed'
            assert (output/'selection_plan.jsonl').read_bytes() == plan
            assert (output/'evaluation_plan.jsonl').read_bytes() == evaluation
            assert sha(output/'training_rankings.json') == manifest['training_rankings_sha256']
        else:
            (output/'selection_plan.jsonl').write_bytes(plan)
            (output/'evaluation_plan.jsonl').write_bytes(evaluation)
            (output/'training_rankings.json').write_bytes((MASK_SOURCE/'training_rankings.json').read_bytes())
            for source in SOURCES:
                dest = output/'sources'/source
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((ROOT/source).read_bytes())
            write_json(output/'manifest.json', manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=2)
    p.add_argument('--validate-before-full', action='store_true')
    p.add_argument('--smoke-only', action='store_true')
    a = p.parse_args()
    if a.prepare_only:
        print(json.dumps(prepare_campaign(a.output), ensure_ascii=False))
        return
    manifest = json.loads((a.output/'manifest.json').read_text())
    for f, digest in manifest['source_sha256'].items():
        assert sha(ROOT/f) == digest, f
    assert sha(a.output/'selection_plan.jsonl') == manifest['selection_plan_sha256']
    assert sha(a.output/'evaluation_plan.jsonl') == manifest['evaluation_plan_sha256']
    assert sha(ROOT/'datasets/SpinBench/test.jsonl') == manifest['dataset_sha256']
    assert sha(BASELINE) == manifest['input_sha256'][str(BASELINE.relative_to(ROOT))]
    assert sha(ROOT/'models/Qwen3.5-9B/config.json') == manifest['model_config_sha256']
    plan = [json.loads(line) for line in (a.output/'selection_plan.jsonl').read_text().splitlines()]
    evaluation = [json.loads(line) for line in (a.output/'evaluation_plan.jsonl').read_text().splitlines()]
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0',
                      TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score
    torch.set_num_threads(4)
    worker = a.output/'workers'/f'{os.getpid()}.json'
    def progress(**kwargs):
        write_json(worker, dict(pid=os.getpid(), shard=a.shard, updated_at=time.strftime('%F %T'), **kwargs))
    progress(status='loading')
    adapter = Qwen()
    model = adapter.model
    model.requires_grad_(False)
    rows = load_rows('spinbench')
    assert len(rows) == len(plan) == manifest['expected']
    history = {r['row_index']:r for r in map(json.loads, BASELINE.read_text().splitlines())}
    layers = [i for i, kind in enumerate(model.config.text_config.layer_types) if kind == 'full_attention']
    assert layers == [3, 7, 11, 15, 19, 23, 27, 31]
    write_json(a.output/'workers'/f'{os.getpid()}_environment.json', dict(adapter.metadata, boosted_layers=layers))

    def run_row(index, validate=False):
        folder = a.output/'rows'/f'{index:05d}'
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'row.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (folder/'result.json').exists():
                record = json.loads((folder/'result.json').read_text())
                assert not validate or record['identity_validation']['passed']
                return record
            started = time.monotonic()
            item, meta, row = plan[index], evaluation[index], rows[index]
            progress(status='running', row_index=index, phase='prepare')
            path = FEATURES/f'{index:05d}'/'tokens.pt'
            assert sha(path) == item['features_sha256']
            saved = torch.load(path, map_location='cpu', weights_only=True)
            features = tuple(im['original_features'].to(adapter.device) for im in saved)
            inputs = prepare(adapter, sample('spinbench', row))
            assert inputs.image_grid_thw.tolist() == [im['image_grid_thw'] for im in saved]
            assert [len(x) for x in features] == [im['tokens'] for im in item['images']]
            visual = torch.nonzero(inputs.input_ids[0] == model.config.image_token_id).flatten().cpu().tolist()
            prompt_length = inputs.input_ids.shape[1]
            assert len(visual) == sum(len(x) for x in features) and max(visual) < prompt_length-1
            payload = BaseModelOutputWithPooling(pooler_output=features)
            letters = meta['letters']
            ids = [adapter.processor.tokenizer.encode(c, add_special_tokens=False) for c in letters]
            assert all(len(x) == 1 for x in ids)
            ids = [x[0] for x in ids]

            def generate(positions=None, factor=1, enabled=True):
                first = []
                def capture(module, args, output):
                    if not first:
                        first.extend(float(output.logits[0, -1, j]) for j in ids)
                handle = model.register_forward_hook(capture)
                feed = {k:v for k,v in inputs.items() if k != 'pixel_values'}
                model.model.rope_deltas = None
                context = VisualValueProjection(model, positions or [], prompt_length, factor) if enabled else contextlib.nullcontext()
                try:
                    with torch.inference_mode(), context as intervention:
                        output = model.generate(**feed, mm_encoder_outputs={'image':payload},
                                                max_new_tokens=128, do_sample=False, use_cache=True)
                finally:
                    handle.remove()
                audit = intervention.audit if enabled else []
                if enabled:
                    assert [check['layer'] for check in audit] == layers
                tokens = output[0, prompt_length:].cpu().tolist()
                text = adapter.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                logits = dict(zip(letters, first))
                probabilities = torch.tensor(first, dtype=torch.float64).softmax(0).tolist()
                return dict(prediction=text, generated_token_ids=tokens, score=score('spinbench', row, text),
                            generation=dict(generated_tokens=len(tokens), budget_exhausted=len(tokens)>=128,
                                            input_tokens=prompt_length), option_logits=logits,
                            gold_probability=probabilities[letters.index(meta['gold'])],
                            projection_audit=audit,
                            decode_calls=intervention.decode_calls if enabled else {})

            progress(status='running', row_index=index, phase='baseline')
            identity = generate(visual, 1)
            validation = None
            if validate:
                original = generate(enabled=False)
                native, native_info = adapter.generate(sample('spinbench', row), 128)
                validation = dict(exact_generated_tokens=identity['generated_token_ids'] == original['generated_token_ids'],
                                  exact_first_option_logits=identity['option_logits'] == original['option_logits'],
                                  native_cached_historical_match=native == identity['prediction'] == history[index]['prediction'],
                                  native_generation=native_info)
                validation['passed'] = all(validation[k] for k in ('exact_generated_tokens', 'exact_first_option_logits', 'native_cached_historical_match'))
                write_json(folder/'identity_validation.json', validation)
                assert validation['passed'], 'Identity gate failed; full launch blocked'
            write_json(folder/'baseline_identity.json', identity)
            conditions = []
            for factor in FACTORS:
                for target in TARGETS:
                    for percent in PERCENTS:
                        name = f'{target}_{percent:03d}'
                        positions, checks = hotspot_positions(visual, item['images'], name)
                        partial = folder/f'factor_{factor:g}_{name}.json'
                        progress(status='running', row_index=index, phase='boost', factor=factor, target=target, percent=percent)
                        if partial.exists():
                            value = json.loads(partial.read_text())
                            assert value['selection'] == checks
                            assert (value['factor'], value['target'], value['percent']) == (factor, target, percent)
                        else:
                            value = dict(factor=factor, target=target, percent=percent,
                                         selection=checks, **generate(positions, factor))
                            write_json(partial, value)
                        conditions.append(value)
            record = dict(row_index=index, task=item['task'], gold=meta['gold'], letters=letters,
                          prompt_length=prompt_length, visual_sequence_positions=visual,
                          features_sha256=item['features_sha256'], baseline_identity=identity,
                          historical_prediction_match=identity['prediction'] == history[index]['prediction'],
                          historical_score_match=identity['score'] == history[index]['score'],
                          identity_validation=validation, conditions=conditions,
                          all_images_heldout=item['all_images_heldout'],
                          all_images_have_training_support=item['all_images_have_training_support'],
                          seconds=time.monotonic()-started)
            write_json(folder/'result.json', record)
            print(f'row={index} completed seconds={record["seconds"]:.2f}', flush=True)
            return record

    if a.validate_before_full or a.smoke_only:
        records = [run_row(i, True) for i in SMOKE]
        assert all(r['identity_validation']['passed'] and len(r['conditions']) == 32 for r in records)
        write_json(a.output/'smoke_validation.json', dict(passed=True, indices=list(SMOKE),
                   checks='Factor1/unhooked exact tokens and logits, native/historical baseline; frozen per-image masks mapped to full prompt; exact V scaling at 8 layers and unchanged unselected values; decode bypass.'))
        if a.smoke_only:
            progress(status='smoke_complete')
            return
    for index in range(a.shard, len(rows), a.num_shards):
        run_row(index)
    progress(status='complete')


if __name__ == '__main__':
    main()
