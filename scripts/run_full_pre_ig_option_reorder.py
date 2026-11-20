"""Full SpinBench: freeze 1-step pre-projector Gold-IG and reorder options on GPU 1."""
import argparse
import fcntl
import json
import os
import traceback
from collections import Counter
from pathlib import Path

import run_pre_ig_option_reorder as pilot
from scripts.run_pre_ig_speed import Runtime, score
from evaluation.visual_ig import activation_offload, integrated_gradients, top_token_indices
from evaluation.entropy_ig_retention import retain_indices

ROOT, RESOURCE, HISTORY, SPEED = pilot.ROOT, pilot.RESOURCE, pilot.HISTORY, pilot.SPEED
OUT = ROOT/'results/full-pre-ig-option-reorder-20261119'
read, sha, write = pilot.read, pilot.sha, pilot.write_json


def setup():
    dataset = RESOURCE/'datasets/SpinBench/test.jsonl'
    hist = read(HISTORY/'manifest.json')
    speed = read(SPEED/'manifest.json')
    assert sha(dataset) == hist['dataset_sha256'] == speed['dataset_sha256']
    assert sha(HISTORY/'manifest.json') == speed['full_manifest_sha256']
    assert sha(Path(hist['modeling_source'])) == hist['modeling_source_sha256']
    speed_ids = set(speed['plan'])
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    assert len(rows) == 2739 and len(hist['plan']) == len(rows)
    plan, counts = [], Counter()
    for i,row in enumerate(rows):
        identity, permutation, *_ = pilot.balanced_permutations(row,i)
        spec = pilot.reorder(row, permutation)
        assert pilot.reorder(row, identity)['problem'] == row['problem']
        assert all(j != old for j,old in enumerate(permutation))
        assert hist['plan'][i]['row_index'] == i
        full = HISTORY/'rows'/f'{i:05d}.json'
        cached = SPEED/'rows'/f'{i:05d}.json'
        plan.append(dict(row_index=i, new_to_original=permutation, image_order=spec['image_order'],
                         kind=spec['kind'], full_sha256=sha(full), speed_sha256=sha(cached) if i in speed_ids else None))
        counts[spec['kind']] += 1
    sources = set(read(pilot.OUT/'manifest.json')['sources']) - {'scripts/launch_pre_ig_option_reorder.sh'}
    sources.update({'scripts/run_full_pre_ig_option_reorder.py','scripts/launch_full_pre_ig_option_reorder.sh'})
    for s in sources & hist['sources'].keys():
        assert sha(ROOT/s) == hist['sources'][s], s
    manifest = dict(plan=plan, plan_counts=dict(counts), exclusions=[], gpu=1, model=speed['model'],
        generation=speed['generation'], dataset_sha256=sha(dataset), full_manifest_sha256=sha(HISTORY/'manifest.json'),
        speed_manifest_sha256=sha(SPEED/'manifest.json'), sources={s:sha(ROOT/s) for s in sorted(sources)},
        mask_policy='Signed one-step right-endpoint IG of original-order gold logit; top half per image. Reuse 256 prior masks, compute remaining 2483; move candidate masks with images.',
        conditions=['original_full','original_mean','reordered_full','reordered_mean'])
    path = OUT/'manifest.json'
    if path.exists():
        assert read(path) == manifest
    else:
        for name in sources:
            dest = OUT/'source'/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
        write(path, manifest)
    print('Plan',len(plan),dict(counts),'existing one-step masks',len(speed_ids),flush=True)


def shuffled_generate(rt, spec, old, points, progress, name):
    torch, model = rt.torch, rt.model
    with torch.no_grad():
        feed = pilot.prepare(rt.adapter, rt.p.sample('spinbench',spec))
        order = spec['image_order']
        grids = old.image_grid_thw.tolist()
        assert feed.image_grid_thw.tolist() == [grids[j] for j in order]
        sizes = old.image_grid_thw.prod(-1).tolist()
        px = old.pixel_values.split(sizes)
        assert all(torch.equal(px[j], v) for j,v in zip(order,feed.pop('pixel_values').split([sizes[j] for j in order])))
        assert int(feed.mm_token_type_ids.eq(1).sum()) == sum(map(len,points))
        payload = rt.payload(pooler_output=tuple(points[j] for j in order))
        n = feed.input_ids.shape[1]
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos,int) else set(eos)
        attempts = []
        for budget in pilot.BUDGETS:
            progress(name,budget)
            assert n + budget <= model.config.text_config.max_position_embeddings
            model.model.rope_deltas = None
            ids = model.generate(**feed,mm_encoder_outputs={'image':payload},max_new_tokens=budget,
                                 do_sample=False,use_cache=True)[0,n:].tolist()
            ended = bool(ids and ids[-1] in eos)
            prediction = rt.adapter.processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            attempts.append(dict(prediction=prediction,generated_token_ids=ids, budget=budget,
                                 ended_with_eos=ended, budget_exhausted=not ended))
            if ended:
                break
    return dict(prediction=prediction,attempts=attempts,generation=dict(input_tokens=n,generated_tokens=len(ids),
                                                               budget=budget,budget_exhausted=not ended))


def evaluate(rt,item,hist,progress):
    i = item['row_index']
    full = HISTORY/'rows'/f'{i:05d}.json'
    cached = SPEED/'rows'/f'{i:05d}.json'
    row = rt.rows[i]
    assert sha(full) == item['full_sha256']
    spec = pilot.reorder(row,item['new_to_original'])
    assert spec['image_order'] == item['image_order']
    progress('encode')
    pre,scalar,generate,attr,refs,_,n,_ = rt.encode(i,hist)
    gold = attr['target_option']
    conditions = {'original_full':score(refs['baseline'],gold,str(full))}
    if item['speed_sha256']:
        assert sha(cached) == item['speed_sha256']
        saved = read(cached)
        kept = saved['masks']['1_top50']
        diagnostics = saved['diagnostics']['1']
        assert gold == saved['gold'] and row['images'] == saved['images'] and n == saved['input_tokens']
        assert refs['baseline']['attempts'] == saved['conditions']['baseline']['attempts']
        conditions['original_mean'] = saved['conditions']['1_top50']
        mask_source = str(cached)
    else:
        progress('one_step_gold_ig')
        with activation_offload():
            scores,diagnostics = integrated_gradients(pre,scalar,steps=1)
        kept = [top_token_indices(v,50).tolist() for v in scores]
        mask_source = 'one_step_gold_ig_on_gpu1'
        progress('original_mean')
        conditions['original_mean'] = score(generate(kept),gold,mask_source)
    torch = rt.torch
    with torch.no_grad():
        sizes = attr['post_tokens_per_image']
        merger = rt.model.model.visual.merger
        old = pilot.prepare(rt.adapter,rt.p.sample('spinbench',row))
        assert old.input_ids.shape[1] == n
        changed, audit = retain_indices(pre,kept)
        assert audit == conditions['original_mean']['retention']
        assert all(a['retained'] == a['tokens']//2 for a in audit)
        for name, feats in [('reordered_full',pre),('reordered_mean',changed)]:
            points = merger(torch.cat(feats)).split(sizes)
            pred = shuffled_generate(rt,spec,old,points,progress,name)
            letter, rule = pilot.explicit_terminal_letter(pred['prediction'])
            mapped = chr(65+spec['new_to_original'][ord(letter)-65]) if letter and letter in spec['letters'] else None
            conditions[name] = dict(pred,terminal_letter=letter,terminal_rule=rule,mapped_original_letter=mapped,
                                    terminal_correct=mapped==gold)
    return dict(**item,conditions=conditions,gold=gold,images=row['images'],
                reordered_images=spec['images'],original_prompt=row['problem'],reordered_prompt=spec['problem'],
                task=row['metadata']['task_type'],attribution_diagnostics=diagnostics,kept_indices=kept,
                kept_indices_new_slots=[kept[j] for j in spec['image_order']],mask_source=mask_source)


def report():
    import numpy as np
    pilot.OUT = OUT
    pilot.report()
    manifest = read(OUT/'manifest.json')
    paths = [OUT/'rows'/f'{i["row_index"]:05d}.json' for i in manifest['plan']]
    rows = [read(f) for f in paths if f.exists()]
    names = manifest['conditions']
    def counts(items):
        return dict(n=len(items), correct={k:sum(r['conditions'][k]['terminal_correct'] for r in items) for k in names},
                    truncated={k:sum(r['conditions'][k]['generation']['budget_exhausted'] for r in items) for k in names})
    write(OUT/'breakdown.json',dict(by_layout={k:counts([r for r in rows if r['kind']==k]) for k in manifest['plan_counts']},
                                   by_task={k:counts([r for r in rows if r['task']==k]) for k in sorted({r['task'] for r in rows})},
                                   all_conditions_finished=counts([r for r in rows if all(not r['conditions'][k]['generation']['budget_exhausted'] for k in names)])))
    if len(rows)==len(paths):
        summary = read(OUT/'summary.json')
        a,b,c = summary['comparisons']
        write(OUT/'completion.json',dict(complete=True,n=len(rows), gain_original_pp=a['gain_pp'],
              gain_reordered_pp=b['gain_pp'],gain_reordered_ci95_pp=b['ci95_pp'],gain_change_pp=summary['gain_change_pp']))
        lines = ['# SpinBench full option reorder','',f'{len(rows)} rows; fixed answer-blind permutation per row; same original-order mask.',
                 '', '| Condition | Correct | Accuracy | Truncated |','|---|---:|---:|---:|']
        for k,v in summary['conditions'].items():
            lines.append(f"| {k} | {v['correct']} | {100*v['accuracy']:.2f}% | {v['truncated']} |")
        lines += ['',f"Original gain: {a['gain_pp']:+.2f} pp. Reordered gain: {b['gain_pp']:+.2f} pp. Change: {summary['gain_change_pp']:+.2f} pp.",
                    f"Reordered gain 95% paired cluster interval: {b['ci95_pp']}. Baseline shift: {c['gain_pp']:+.2f} pp.",
                    'Masks use the gold label for original-order attribution only. See summary.json and breakdown.json.']
        (OUT/'report.md').write_text('\n'.join(lines)+'\n')


def run():
    manifest = read(OUT/'manifest.json')
    hist = read(HISTORY/'manifest.json')
    assert sha(HISTORY/'manifest.json') == manifest['full_manifest_sha256']
    for name,digest in manifest['sources'].items():
        assert sha(ROOT/name) == digest, name
    plan = manifest['plan']
    def path(item):
        return OUT/'rows'/f'{item["row_index"]:05d}.json'
    done = sum(path(item).exists() for item in plan)
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active = None
        def progress(phase,budget=None,**extra):
            write(OUT/'progress.json',dict(gpu=1,pid=os.getpid(),completed=done,expected=len(plan),
                row_index=active,phase=phase,budget=budget,**extra))
        try:
            progress('loading')
            rt = Runtime()
            write(OUT/'environment.json',dict(adapter=rt.adapter.metadata,physical_gpu=1,
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],name=rt.torch.cuda.get_device_name(0)))
            smoke = list({(v['kind'],bool(v['speed_sha256'])):v for v in reversed(plan)}.values())
            order = smoke + [v for v in plan if v not in smoke]
            for item in order:
                if path(item).exists():
                    continue
                active = item['row_index']
                write(path(item),evaluate(rt,item,hist,progress))
                done += 1
                progress('saved')
                print(f'{done}/{len(plan)} row {active} done',flush=True)
            active = None
            progress('summarizing')
            report()
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['plan','run','report'])
    {'plan':setup,'run':run,'report':report}[p.parse_args().mode]()
