"""Replace the most frequent 10/25/50/75% visual positions with same-image means."""
import argparse
from collections import defaultdict
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import prepare, write_json

RECURRENCE = ROOT/'results/ig-task-token-recurrence-20261103'
GEOMETRY = ROOT/'results/ig-original-image-area-20261103/per_image.csv'
FEATURES = ROOT/'results/object-region-spinbench-20261103/rows'
FEATURE_PLAN = ROOT/'results/ig-selected-v-factor-sweep-20261103/selection_plan.jsonl'
BASELINE = ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
PERCENTS = (10, 25, 50, 75)
CONDITIONS = ('full',) + tuple(f'{kind}_{p:03d}' for p in PERCENTS for kind in ('task_freq', 'random'))
SMOKE = (0, 315, 900, 2205, 2619)
SEED = 20261103
SOURCES = ('evaluation/visual_hotspot_mean.py', 'scripts/run_task_hotspot_mean_percent_ablation.py',
           'scripts/run_task_hotspot_mean_percent_campaign.py', 'scripts/summarize_task_hotspot_mean_percent.py',
           'evaluation/models.py', 'evaluation/protocols.py', 'scripts/run_visual_ig_ablation.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_discovery(path):
    h = hashlib.sha256(('spinbench-ig-recurrence-v1:' + path).encode()).hexdigest()
    return int(h[:8], 16) % 1000 < 700


def training_rankings(geometry, lookup):
    """Extend the previous discovery-only frequency ranking, preserving its top 5%."""
    import numpy as np
    stats = json.loads((RECURRENCE/'statistics.json').read_text())
    expected = {r['row_index']:r['sha256'] for r in stats['source_hashes'] if r['target']=='model'}
    cache = ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions/model'
    groups = defaultdict(lambda:defaultdict(list))
    cache_hashes = []
    for index, images in sorted(geometry.items()):
        discovered = [r for r in images if is_discovery(r['image_path'])]
        if not discovered:
            continue
        path = cache/f'{index:05d}.json'
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == expected[index], index
        attr = json.loads(raw)
        assert attr['row_index']==index and attr['target_mode']=='model' and attr['steps']==50
        cache_hashes.append(dict(row_index=index,sha256=digest))
        for r in discovered:
            h,w=int(r['merged_grid_height']),int(r['merged_grid_width'])
            n=h*w;j=int(r['image_index'])
            scores=np.array(attr['scores'][j],dtype=np.float64)
            assert len(scores)==n==attr['tokens_per_image'][j] and np.isfinite(scores).all()
            order=np.lexsort((np.arange(n),-scores))
            mask=np.zeros(n,dtype=np.uint8)
            mask[order[:n//10]]=1
            groups[r['task'],h,w][r['image_path']].append(mask)
    result={}
    for key,source in sorted(lookup.items()):
        task,h,w=key
        paths=sorted(groups[key])
        assert len(paths)==int(source['train_images'])
        if paths:
            matrix=np.stack([np.mean(groups[key][path],axis=0) for path in paths])
            frequency=matrix.mean(0)
            ranked=np.lexsort((np.arange(h*w),-frequency)).tolist()
            # Preserve the published hotspot ranking exactly while extending its budget.
            if source['train_hot_indices']:
                assert ranked[:math.ceil(h*w*.05)]==json.loads(source['train_hot_indices']),key
                assert ranked[0]==int(source['train_peak_index']),key
            frequency=frequency.tolist()
        else:
            ranked=[];frequency=[]
        result[key]=dict(task=task,height=h,width=w,training_paths=paths,
                         selected_ig_percent_for_frequency=10,frequency=frequency,ranked_indices=ranked)
    artifact=dict(definition='Frequency of membership in signed Model-IG top10%; occurrences averaged per discovery image, then images equally weighted.',
                  ranking='Frequency descending, original token index ascending for ties; discovery images only.',
                  all_previous_discovery_hotspots_reproduced_exactly=True,
                  previous_hotspot_groups_verified=sum(bool(r['train_hot_indices']) for r in lookup.values()),
                  model_cache_sha256=cache_hashes,groups=list(result.values()))
    return result,artifact


def prepare_campaign(output):
    from evaluation.protocols import load_rows
    rows = load_rows('spinbench')
    output.mkdir(parents=True, exist_ok=True)
    summary = [r for r in csv.DictReader((RECURRENCE/'task_grid_summary.csv').open())
               if r['target'] == 'model' and r['percent'] == '10']
    lookup = {(r['task'], int(r['height']), int(r['width'])): r for r in summary}
    geometry = defaultdict(list)
    for r in csv.DictReader(GEOMETRY.open()):
        if r['target'] == 'model' and r['percent'] == '10':
            geometry[int(r['row_index'])].append(r)
    frozen_features = {r['row_index']: r for r in map(json.loads, FEATURE_PLAN.read_text().splitlines())}
    assert len(rows) == len(geometry) == len(frozen_features) == 2739
    rankings,rank_artifact = training_rankings(geometry,lookup)
    rank_encoded = (json.dumps(rank_artifact,ensure_ascii=False,indent=2)+'\n').encode()
    plan = []
    unavailable = 0
    for i, row in enumerate(rows):
        images = []
        for r in sorted(geometry[i], key=lambda r: int(r['image_index'])):
            j = int(r['image_index'])
            path = r['image_path']
            h, w = int(r['merged_grid_height']), int(r['merged_grid_width'])
            n = h*w
            assert row['images'][j] == path
            s = lookup[row['metadata']['task_type'], h, w]
            ranked = rankings[row['metadata']['task_type'],h,w]['ranked_indices']
            if not ranked:
                unavailable += 1
            # Fixed by image/task/grid, rather than drawing a new control for each question.
            key = f'{SEED}:{row["metadata"]["task_type"]}:{h}:{w}:{path}'
            rng_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
            order = list(range(n))
            random.Random(rng_seed).shuffle(order)
            masks = dict(full=[])
            for percent in PERCENTS:
                count = n*percent//100 if ranked else 0
                masks[f'task_freq_{percent:03d}'] = ranked[:count]
                masks[f'random_{percent:03d}'] = order[:count]
            assert all(len(v) == len(set(v)) and all(0 <= t < n for t in v) for v in masks.values())
            images.append(dict(image_index=j, image_path=path, height=h, width=w, tokens=n,
                               in_discovery=is_discovery(path), training_unique_images=int(s['train_images']),
                               no_training_support=not bool(ranked), random_seed=rng_seed, masks=masks))
        plan.append(dict(row_index=i, task=row['metadata']['task_type'], images=images,
                         features_sha256=frozen_features[i]['features_sha256'],
                         all_images_heldout=all(not r['in_discovery'] for r in images),
                         all_images_have_training_support=all(not r['no_training_support'] for r in images)))
    encoded = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in plan).encode()
    inputs = [RECURRENCE/'task_grid_summary.csv', RECURRENCE/'statistics.json', GEOMETRY, FEATURE_PLAN, BASELINE]
    manifest = dict(protocol='task-frequent-visual-token-percentage-mean-ablation-v1', expected=len(rows), model='Qwen3.5-9B',
                    conditions=list(CONDITIONS), percentages=list(PERCENTS),smoke_indices=list(SMOKE), seed=SEED, budget=128,
                    selection='Rank all positions by discovery-image frequency of membership in Model-IG top10%, task x exact grid; replace floor(N*p/100) highest-frequency cells for p=10,25,50,75.',
                    discovery_split='Same deterministic 70/30 image-path split as recurrence report; full ranking extends its discovery hotspots exactly.',
                    replacement='Only selected original post-merger positions replaced by same-image original CUDA FP32 mean cast to BF16; every other vector and position unchanged.',
                    controls='One fixed random permutation per image/task/grid, nested masks with exactly matching sizes; one seed.',
                    fallback='No discovery images for a task/grid: keep that image original in all conditions, explicitly reported.',
                    primary_scoring='Historical 128-token greedy generation and parser; fresh full-input baseline for every row.',
                    holdout_limit='Image-path holdout may share scenes, identities and question co-images; full-data results include discovery images.',
                    no_training_support_image_instances=unavailable,
                    all_images_heldout_questions=sum(r['all_images_heldout'] for r in plan),
                    heldout_supported_questions=sum(r['all_images_heldout'] and r['all_images_have_training_support'] for r in plan),
                    no_gold_label_used_for_masks=True,
                    supersedes='results/task-hotspot-mean-spinbench-20261103; single-token/5% campaign stopped before predictions at user request.',
                    source_sha256={p:sha(ROOT/p) for p in SOURCES},
                    input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
                    model_config_sha256=sha(ROOT/'models/Qwen3.5-9B/config.json'),
                    dataset_sha256=sha(ROOT/'datasets/SpinBench/test.jsonl'),
                    selection_plan_sha256=hashlib.sha256(encoded).hexdigest(),
                    training_rankings_sha256=hashlib.sha256(rank_encoded).hexdigest())
    with (output/'manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = output/'manifest.json'
        if p.exists():
            assert json.loads(p.read_text()) == manifest, 'Campaign provenance changed'
            assert (output/'selection_plan.jsonl').read_bytes() == encoded
            assert (output/'training_rankings.json').read_bytes() == rank_encoded
        else:
            (output/'selection_plan.jsonl').write_bytes(encoded)
            (output/'training_rankings.json').write_bytes(rank_encoded)
            for source in SOURCES:
                p = output/'sources'/source
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes((ROOT/source).read_bytes())
            write_json(output/'manifest.json', manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=4)
    p.add_argument('--validate-before-full', action='store_true')
    p.add_argument('--smoke-only', action='store_true')
    args = p.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare_campaign(args.output), ensure_ascii=False, indent=2))
        return
    manifest = json.loads((args.output/'manifest.json').read_text())
    for f, h in manifest['source_sha256'].items():
        assert sha(ROOT/f) == h, f
    assert sha(args.output/'selection_plan.jsonl') == manifest['selection_plan_sha256']
    assert sha(args.output/'training_rankings.json') == manifest['training_rankings_sha256']
    for f in ('datasets/SpinBench/test.jsonl', str(BASELINE.relative_to(ROOT))):
        expected = manifest['dataset_sha256'] if f.startswith('datasets/') else manifest['input_sha256'][f]
        assert sha(ROOT/f) == expected
    plan = [json.loads(r) for r in (args.output/'selection_plan.jsonl').read_text().splitlines()]
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score
    from evaluation.visual_hotspot_mean import replace_selected_with_mean
    torch.set_num_threads(4)
    worker = args.output/'workers'/f'{os.getpid()}.json'
    def progress(**kw):
        write_json(worker, dict(pid=os.getpid(), shard=args.shard, updated_at=time.strftime('%F %T'), **kw))
    progress(status='loading')
    adapter = Qwen()
    model = adapter.model
    model.requires_grad_(False)
    rows = load_rows('spinbench')
    history = {r['row_index']:r for r in map(json.loads, BASELINE.read_text().splitlines())}
    write_json(args.output/'workers'/f'{os.getpid()}_environment.json', adapter.metadata)

    def run_row(index, validate=False):
        folder = args.output/'rows'/f'{index:05d}'
        folder.mkdir(parents=True, exist_ok=True)
        with (folder/'row.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (folder/'result.json').exists():
                existing = json.loads((folder/'result.json').read_text())
                assert not validate or existing.get('identity_validation', {}).get('passed')
                return existing
            started = time.monotonic()
            progress(status='running', row_index=index, phase='prepare')
            item, row = plan[index], rows[index]
            fp = FEATURES/f'{index:05d}'/'tokens.pt'
            assert sha(fp) == item['features_sha256']
            saved = torch.load(fp, map_location='cpu', weights_only=True)
            features = tuple(x['original_features'].to(adapter.device) for x in saved)
            inputs = prepare(adapter, sample('spinbench', row))
            assert inputs.image_grid_thw.tolist() == [x['image_grid_thw'] for x in saved]
            assert [len(x) for x in features] == [x['tokens'] for x in item['images']]
            assert sum(len(x) for x in features) == int((inputs.input_ids == model.config.image_token_id).sum())
            prompt_len = inputs.input_ids.shape[1]

            def generate(points):
                feed = {k:v for k,v in inputs.items() if k != 'pixel_values'}
                model.model.rope_deltas = None
                payload = BaseModelOutputWithPooling(pooler_output=points)
                with torch.inference_mode():
                    output = model.generate(**feed, mm_encoder_outputs={'image':payload},
                                            max_new_tokens=128, do_sample=False, use_cache=True)
                ids = output[0, prompt_len:].cpu().tolist()
                text = adapter.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
                return dict(prediction=text, generated_token_ids=ids, score=score('spinbench', row, text),
                            generation=dict(generated_tokens=len(ids), input_tokens=prompt_len, budget_exhausted=len(ids)>=128))

            results, prediction_cache = [], {}
            for condition in CONDITIONS:
                indices = [im['masks'][condition] for im in item['images']]
                signature = tuple(tuple(sorted(ids)) for ids in indices)
                progress(status='running', row_index=index, phase='generation', condition=condition)
                with torch.inference_mode():
                    changed, checks = replace_selected_with_mean(features, indices)
                reused = None
                partial = folder/f'{condition}.json'
                if partial.exists():
                    result = json.loads(partial.read_text())
                    assert result['checks'] == checks
                    value = {k:result[k] for k in ('prediction','generated_token_ids','score','generation')}
                elif signature in prediction_cache:
                    value, reused = prediction_cache[signature]
                    result = dict(condition=condition, **value, checks=checks, reused_identical_condition=reused)
                    write_json(partial, result)
                else:
                    value = generate(changed)
                    result = dict(condition=condition, **value, checks=checks, reused_identical_condition=None)
                    write_json(partial, result)
                prediction_cache[signature] = (value, condition)
                results.append(result)
                del changed
            full = results[0]
            identity = None
            if validate:
                progress(status='running', row_index=index, phase='native_identity_validation')
                model.model.rope_deltas = None
                native, native_info = adapter.generate(sample('spinbench',row),128)
                identity = dict(passed=native == full['prediction'] == history[index]['prediction'],
                                cached_vs_native_exact_text=native == full['prediction'],
                                native_generation=native_info, historical_match=full['prediction'] == history[index]['prediction'])
                write_json(folder/'identity_validation.json',identity)
                assert identity['passed'], 'Cached/native/historical identity gate failed'
            record = dict(row_index=index, task=item['task'], conditions=results,
                          historical_prediction_match=full['prediction'] == history[index]['prediction'],
                          historical_score_match=full['score']['correct'] == history[index]['score']['correct'],
                          identity_validation=identity, features_sha256=item['features_sha256'],
                          all_images_heldout=item['all_images_heldout'],
                          all_images_have_training_support=item['all_images_have_training_support'],
                          seconds=time.monotonic()-started)
            write_json(folder/'result.json',record)
            print(f'row={index} completed in {record["seconds"]:.2f}s; '+
                  ' '.join(f'{r["condition"]}={int(r["score"]["correct"])}' for r in results),flush=True)
            return record

    if args.validate_before_full or args.smoke_only:
        records = [run_row(i, True) for i in SMOKE]
        assert all(r['identity_validation']['passed'] for r in records)
        write_json(args.output/'smoke_validation.json',dict(passed=True,indices=list(SMOKE),
                   checks='Cached/native/historical baseline identity; exact selected mean, unselected originals; baseline plus 8 percentage conditions, frozen masks.'))
        if args.smoke_only:
            progress(status='smoke_complete')
            return
    for index in range(args.shard, len(rows), args.num_shards):
        run_row(index)
    progress(status='complete')


if __name__ == '__main__':
    main()
