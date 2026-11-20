"""Paired SpinBench option reorder with frozen one-step pre-projector Gold-IG."""
import argparse
from collections import Counter
from pathlib import Path
import os
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.option_permutation import balanced_permutations, layout
from evaluation.entropy_ig_retention import retain_indices
from scripts.run_pre_ig_speed import BUDGETS, HISTORY, RESOURCE, prepare, read, sha, write_json
from scripts.audit_cross_task_image_shuffle import explicit_terminal_letter

SPEED = ROOT/'results/pre-ig-speed-20261118'
OUT = ROOT/'results/pre-ig-option-reorder-20261119'
GPUS = (4, 5, 6)


def reorder(row, permutation):
    kind, count = layout(row)
    p = list(permutation)
    assert sorted(p) == list(range(count))
    prompt = row['problem']
    images = row['images']
    assert prompt.count('<image>') == len(images)
    letters = 'ABCD'[:count]
    assert len(letters) == count
    parts = re.split(r'(?i)(?=Only answer)', prompt, maxsplit=1)
    before, rule = parts if len(parts) == 2 else (parts[0], '')
    if rule:
        assert re.findall(r'\b[A-D]\b', rule.splitlines()[0]) == list(letters)
    else:
        assert kind == 'reference_images' and row['metadata']['task_type'] == 'infinigen_mental_rotation'
    if kind == 'text':
        a, b = list(re.finditer(r'\b[AB][.:][ \t]*', before))
        assert a[0].startswith('A') and b[0].startswith('B')
        opts = re.fullmatch(r'([^\n]+?)(,?[ \t]*(?:\n[ \t]*)?)', before[a.end():b.start()])
        end = re.fullmatch(r'([^\n]+?)([ \t\n]*)', before[b.end():])
        assert opts and end, (a, b, before)
        values = [opts[1], end[1]]
        assert all(x and x == x.strip() and '<image>' not in x and not re.search(r'\b[A-D]\b', x)
                   for x in values), values
        assert not re.search(r'\b[A-D]\b', before[:a.start()])
        prompt = before[:a.end()] + values[p[0]] + opts[2] + b[0] + values[p[1]] + end[2] + rule
        order = list(range(len(images)))
    else:
        slots = list(re.finditer(r'<image>', before))
        first = int(kind == 'reference_images')
        assert len(slots) == first + count
        labels = []
        for m in slots[first:]:
            tag = re.search(r'\b([A-D])[:.]?[ \t]*$', before[:m.start()].split('\n')[-1])
            labels.append(tag[1] if tag else None)
        assert labels == list(letters) or (kind == 'candidate_images' and not any(labels)), labels
        # Other letter mentions in the image tasks describe fixed display slots (e.g. View A).
        order = ([0] + [1+j for j in p]) if first else p
    assert prompt.count('<image>') == len(order)
    return dict(problem=prompt, images=[images[j] for j in order], image_order=order,
                new_to_original=p, letters=letters, kind=kind)


def setup():
    manifest = read(SPEED/'manifest.json')
    hist = read(HISTORY/'manifest.json')
    dataset = RESOURCE/'datasets/SpinBench/test.jsonl'
    assert sha(dataset) == manifest['dataset_sha256'] == hist['dataset_sha256']
    assert sha(HISTORY/'manifest.json') == manifest['full_manifest_sha256']
    assert sha(Path(hist['modeling_source'])) == hist['modeling_source_sha256']
    assert [*BUDGETS] == manifest['generation']['budgets']
    assert not manifest['generation']['enable_thinking'] and not manifest['generation']['do_sample']
    import json
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    plan, exclusions = [], []
    for i in manifest['plan']:
        row = rows[i]
        try:
            options = balanced_permutations(row, i)
            assert len(options) > 1
            spec = reorder(row, options[1])
            assert reorder(row, options[0])['problem'] == row['problem']
            assert sorted(spec['image_order']) == list(range(len(row['images'])))
            assert all(j != k for j,k in enumerate(spec['new_to_original']))
        except (AssertionError, ValueError, AttributeError) as exc:
            exclusions.append(dict(row_index=i, reason=repr(exc)))
            continue
        source = SPEED/'rows'/f'{i:05d}.json'
        saved = read(source)
        assert saved['row_index'] == i and saved['gold'] == row['answer'].strip()
        assert saved['images'] == row['images'] and row['answer'].strip() in spec['letters']
        kept = saved['masks']['1_top50']
        assert kept == [r['kept_indices'] for r in saved['conditions']['1_top50']['retention']]
        assert len(kept) == len(row['images'])
        i_source = HISTORY/'rows'/f'{i:05d}.json'
        assert sha(i_source) == saved['history_row_sha256']
        plan.append(dict(row_index=i, kind=spec['kind'], new_to_original=spec['new_to_original'],
                         image_order=spec['image_order'], attribution_row_sha256=sha(source),
                         full_row_sha256=saved['history_row_sha256']))
    sources = [str(Path(__file__).resolve().relative_to(ROOT)), 'evaluation/option_permutation.py',
               'scripts/run_pre_ig_speed.py', 'evaluation/models.py', 'evaluation/protocols.py',
               'evaluation/visual_ig.py', 'evaluation/entropy_ig_retention.py',
               'scripts/audit_cross_task_image_shuffle.py', 'scripts/report_cross_task_image_shuffle.py',
               'scripts/report_full_preprojector_gold_ig_recovery.py', 'scripts/run_visual_ig_ablation.py',
               'scripts/launch_pre_ig_option_reorder.sh']
    for s in sources:
        if s in hist['sources']:
            assert sha(ROOT/s) == hist['sources'][s], s
    data = dict(dataset_sha256=sha(dataset), speed_manifest_sha256=sha(SPEED/'manifest.json'),
                generation=manifest['generation'], model=manifest['model'], model_parallel_gpus=list(GPUS),
                device_map=device_map(),
                plan=plan, exclusions=exclusions, sources={s:sha(ROOT/s) for s in sources})
    path = OUT/'manifest.json'
    if path.exists():
        assert read(path) == data
    else:
        for s in sources:
            dest = OUT/'source'/s
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/s).read_bytes())
        write_json(path, data)
    print('Plan:', len(plan), Counter(r['kind'] for r in plan), 'exclusions:', exclusions, flush=True)


def evaluate(rt, item, progress):
    i = item['row_index']
    row = rt.rows[i]
    src = SPEED/'rows'/f'{i:05d}.json'
    full_src = HISTORY/'rows'/f'{i:05d}.json'
    assert sha(src) == item['attribution_row_sha256']
    assert sha(full_src) == item['full_row_sha256']
    saved, full = read(src), read(full_src)
    spec = reorder(row, item['new_to_original'])
    order = spec['image_order']
    assert order == item['image_order']
    gold = row['answer'].strip()
    assert saved['gold'] == full['gold'] == gold
    torch, model = rt.torch, rt.model
    tok = rt.adapter.processor.tokenizer
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    with torch.no_grad():
        old = prepare(rt.adapter, rt.p.sample('spinbench', row))
        new = prepare(rt.adapter, rt.p.sample('spinbench', spec))
        grids = old.image_grid_thw.tolist()
        assert grids == full['image_grid_thw']
        assert new.image_grid_thw.tolist() == [grids[j] for j in order]
        sizes = old.image_grid_thw.prod(-1).tolist()
        original_pixels = old.pixel_values.split(sizes)
        new_pixels = new.pixel_values.split([sizes[j] for j in order])
        assert all(torch.equal(original_pixels[j], a) for j, a in zip(order, new_pixels))
        encoded = model.model.get_image_features(old.pixel_values, old.image_grid_thw, return_dict=True)
        counts = full['post_tokens_per_image']
        assert [len(a) for a in encoded.pooler_output] == counts
        pre = encoded.last_hidden_state.split(full['pre_tokens_per_image'])
        path = Path(full['feature_path'])
        assert sha(path) == full['feature_sha256']
        cached = torch.load(path, map_location='cpu', weights_only=True)
        assert len(cached) == len(pre)
        assert all(torch.equal(a.cpu(), b['original_features']) for a,b in zip(encoded.pooler_output, cached))
        kept = saved['masks']['1_top50']
        changed, audit = retain_indices(pre, kept)
        assert audit == saved['conditions']['1_top50']['retention']
        merger = model.model.visual.merger
        assert all(torch.equal(a, b) for a,b in zip(merger(torch.cat(pre)).split(counts), encoded.pooler_output))
        masked = merger(torch.cat(changed)).split(counts)
        n = new.input_ids.shape[1]
        assert old.input_ids.shape[1] == saved['input_tokens']
        feed = {k:v for k,v in new.items() if k != 'pixel_values'}
        assert int(feed['mm_token_type_ids'].eq(1).sum()) == sum(counts)
        conditions = {k: saved['conditions'][v] for k,v in [('original_full','baseline'), ('original_mean','1_top50')]}
        for name, points in [('reordered_full', encoded.pooler_output), ('reordered_mean', masked)]:
            payload = rt.payload(pooler_output=tuple(points[j] for j in order))
            attempts = []
            for budget in BUDGETS:
                progress(i, name, budget)
                assert n + budget <= model.config.text_config.max_position_embeddings
                model.model.rope_deltas = None
                output = model.generate(**feed, mm_encoder_outputs={'image':payload}, max_new_tokens=budget,
                                        do_sample=False, use_cache=True)
                ids = output[0,n:].tolist()
                ended = bool(ids and ids[-1] in eos)
                prediction = tok.decode(ids, skip_special_tokens=True).strip()
                attempts.append(dict(prediction=prediction, generated_token_ids=ids, budget=budget,
                                     budget_exhausted=not ended, ended_with_eos=ended))
                if ended:
                    break
            letter, rule = explicit_terminal_letter(prediction)
            mapped = chr(65+spec['new_to_original'][ord(letter)-65]) if letter and letter in spec['letters'] else None
            conditions[name] = dict(prediction=prediction, attempts=attempts, terminal_letter=letter, terminal_rule=rule,
                mapped_original_letter=mapped, terminal_correct=mapped == gold,
                generation=dict(input_tokens=n, generated_tokens=len(ids), budget=budget, budget_exhausted=not ended))
    return dict(**item, gold=gold, reordered_gold_for_scoring=chr(65+order_letter(spec, gold)),
                task=row['metadata']['task_type'], images=row['images'], reordered_images=spec['images'],
                original_prompt=row['problem'], reordered_prompt=spec['problem'], kept_indices_new_slots=[kept[j] for j in order],
                verified_pixels=True, verified_cached_full_features=True, conditions=conditions)


def order_letter(spec, gold):
    return spec['new_to_original'].index(ord(gold)-65)


def device_map():
    lm = 'model.language_model'
    return {'model.visual':0, f'{lm}.embed_tokens':0, f'{lm}.rotary_emb':0, f'{lm}.norm':2,
            'lm_head':2, **{f'{lm}.layers.{i}': (0 if i < 8 else 1 if i < 20 else 2) for i in range(32)}}


def load_runtime():
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    import evaluation.models as models
    import evaluation.protocols as p
    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(3)
    assert torch.cuda.device_count()==3
    models.ROOT=p.ROOT=RESOURCE
    pretrained = Qwen3_5ForConditionalGeneration.from_pretrained
    def load(*args, **kwargs):
        kwargs.pop('max_memory', None)
        return pretrained(*args, **dict(kwargs, device_map=device_map()))
    with patch.object(Qwen3_5ForConditionalGeneration, 'from_pretrained', new=load):
        adapter=models.Qwen()
    model=adapter.model.requires_grad_(False)
    assert model.hf_device_map == device_map()
    assert {param.device.index for param in model.parameters() if param.is_cuda} == {0, 1, 2}
    assert all(param.is_cuda for param in model.parameters())
    import json
    old=read(HISTORY/'environment_0.json')
    current=json.loads(json.dumps(adapter.metadata))
    assert {k:v for k,v in current.items() if k!='device_map'} == {k:v for k,v in old.items() if k!='device_map'}
    return SimpleNamespace(torch=torch, p=p, payload=BaseModelOutputWithPooling, adapter=adapter,
                           model=model, rows=p.load_rows('spinbench'))


def worker():
    import fcntl
    manifest = read(OUT/'manifest.json')
    for s, digest in manifest['sources'].items():
        assert sha(ROOT/s) == digest, s
    plan = manifest['plan']
    first = list({v['kind']: v for v in reversed(plan)}.values())
    order = first + [v for v in plan if v not in first]
    done = sum((OUT/'rows'/f'{v["row_index"]:05d}.json').exists() for v in plan)
    def progress(i, phase, budget=None):
        write_json(OUT/'progress.json', dict(row=i, phase=phase, budget=budget,
            pid=os.getpid(), completed=done, expected=len(plan)))
    with (OUT/'model-parallel.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress(None, 'loading')
        rt = load_runtime()
        write_json(OUT/'environment.json', dict(adapter=rt.adapter.metadata, device_map=device_map(),
                   cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                   gpu_names=[rt.torch.cuda.get_device_name(i) for i in range(3)], pid=os.getpid()))
        for item in order:
            i = item['row_index']
            dest = OUT/'rows'/f'{i:05d}.json'
            if dest.exists():
                continue
            progress(i, 'encoding')
            write_json(dest, evaluate(rt, item, progress))
            done += 1
            print(f'{done}/{len(plan)} row {i} done', flush=True)
        progress(None, 'done')


def report():
    import hashlib
    import numpy as np
    import evaluation.protocols as p
    p.ROOT = RESOURCE
    from scripts.report_cross_task_image_shuffle import components
    from scripts.report_full_preprojector_gold_ig_recovery import paired
    manifest = read(OUT/'manifest.json')
    records = []
    image_hashes = {}
    for item in manifest['plan']:
        path = OUT/'rows'/f'{item["row_index"]:05d}.json'
        if path.exists():
            row = read(path)
            hashes = []
            for rel in row['images']:
                if rel not in image_hashes:
                    im = p.image(str(RESOURCE/'datasets/SpinBench'/rel))
                    h = hashlib.sha256()
                    h.update(str(im.size).encode())
                    h.update(im.tobytes())
                    image_hashes[rel] = h.hexdigest()
                hashes.append(image_hashes[rel])
            records.append(dict(row, image_hashes=hashes, scene_hints=[]))
    if not records:
        print('No finished rows yet.')
        return
    names = ('original_full','original_mean','reordered_full','reordered_mean')
    pairs = [paired(records, 'original_mean', 'original_full'), paired(records, 'reordered_mean', 'reordered_full'),
             paired(records, 'reordered_full', 'original_full')]
    vals = np.array([[int(r['conditions'][k]['terminal_correct']) for k in names] for r in records])
    d = vals[:,3] - vals[:,2] - vals[:,1] + vals[:,0]
    labels = np.array(components(records))
    groups = np.unique(labels)
    sums = np.array([d[labels==g].sum() for g in groups])
    sizes = np.array([(labels==g).sum() for g in groups])
    b = np.random.default_rng(20261119).integers(0, len(groups), (2000,len(groups)))
    ci = np.quantile(100*sums[b].sum(1)/sizes[b].sum(1), [.025,.975]).tolist() if len(groups)>1 else None
    summary = dict(n=len(records), expected=len(manifest['plan']), exclusions=manifest['exclusions'],
        conditions={k:dict(correct=int(vals[:,j].sum()), accuracy=float(vals[:,j].mean()),
            truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in records),
            no_terminal=sum(r['conditions'][k].get('mapped_original_letter',r['conditions'][k]['terminal_letter']) is None for r in records))
            for j,k in enumerate(names)},
        comparisons=pairs, gain_change_pp=float(100*d.mean()), gain_change_ci95_pp=ci)
    write_json(OUT/'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan','run','report'])
    args = parser.parse_args()
    if args.mode == 'plan':
        setup()
    elif args.mode == 'run':
        worker()
    else:
        report()
