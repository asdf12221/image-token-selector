"""Replay SpinBench Gold-IG masks with actual pre-merger gather and shorter LLM input."""
import argparse
import fcntl
import os

import run_spinbench_reordered_gold_ig_v2 as replay

pre = replay.pre
ROOT, read, write, sha = replay.ROOT, replay.read, replay.write, replay.sha
OUT = ROOT/'results/spinbench-pre-ig-prune-option-reorder-20261120'
KEY = 'reordered_prune'
REFS = ('reordered_full', 'reordered_mean')
UPSTREAM = 'UA-CVML/ReDiPrune@ba04aa4427f7473d348e800c43978501d4a44b04:LLaVA-NeXT/llavavid/model/llava_arch.py'


def groups_for_mask(n, m, kept):
    """Maximize overlap with the frozen Gold-IG mask under a half-group budget."""
    hits, priority = [0]*n, [0]*n
    assert len(set(kept)) == len(kept) == n*m//2
    for rank, index in enumerate(kept):
        assert 0 <= index < n*m
        j = index//m
        hits[j] += 1
        priority[j] += len(kept)-rank
    ranked = sorted(range(n), key=lambda j: (-hits[j], -priority[j], j))
    return sorted(ranked[:max(1, n//2)])


def setup():
    base = read(pre.OUT/'manifest.json')
    assert read(pre.OUT/'completion.json')['complete']
    sources = dict(base['sources'])
    for name in ('scripts/run_spinbench_pre_ig_prune.py', 'scripts/launch_spinbench_pre_ig_prune.sh',
                 'scripts/run_spinbench_reordered_gold_ig_v2.py',
                 'scripts/report_full_preprojector_gold_ig_recovery.py', 'scripts/report_cross_task_image_shuffle.py'):
        sources[name] = sha(ROOT/name)
    model = pre.HISTORY/'manifest.json'
    hist = read(model)
    data = pre.RESOURCE/'datasets/SpinBench/test.jsonl'
    modeling = type(ROOT)(hist['modeling_source'])
    assert sha(data) == base['dataset_sha256']
    assert sha(modeling) == hist['modeling_source_sha256']
    plan = []
    for item in base['plan']:
        path = pre.OUT/'rows'/f'{item["row_index"]:05d}.json'
        ref = read(path)
        assert all(ref[k] == item[k] for k in ('row_index', 'kind', 'new_to_original', 'image_order'))
        plan.append(dict(**item, reference_sha256=sha(path)))
    assert len(plan) == 2739
    smoke = [next(x for x in plan if x['kind']==k) for k in ('text','candidate_images','reference_images')]
    plan = smoke + [x for x in plan if x not in smoke]
    files = {str(p): sha(p) for p in (pre.OUT/'manifest.json', model, data, modeling)}
    manifest = dict(plan=plan, sources=sources, files=files, physical_gpu=3, model=base['model'],
        generation=base['generation'], upstream=UPSTREAM,
        group_policy='Per image, maximize overlap with the saved ranked one-step Gold-IG top-half mask. '
                     'Keep floor(half) of the original 2x2 merger groups, at least one. '
                     'Break ties by sum of descending rank weights of retained mask members, then original index.',
        deletion='Sort surviving groups in original spatial order and index_select before the merger. '
                 'Drop the corresponding decoder placeholders. Compact the causal sequence positions; '
                 'preserve the original reordered prompt three-axis MRoPE and continuation positions.')
    replay.verify(manifest)
    target = OUT/'manifest.json'
    if target.exists():
        assert read(target) == manifest
    else:
        for name in sources:
            dest = OUT/'source'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
        write(target, manifest)


def dest(item):
    return OUT/'rows'/f'{item["row_index"]:05d}.json'


def measure(rt, item, progress, smoke):
    i = item['row_index']
    source = pre.OUT/'rows'/f'{i:05d}.json'
    assert sha(source) == item['reference_sha256']
    ref = read(source)
    row = rt.rows[i]
    gold = row['answer'].strip()
    assert (gold, row['problem'], row['images']) == (ref['gold'], ref['original_prompt'], ref['images'])
    spec = pre.pilot.reorder(row, item['new_to_original'])
    order = spec['image_order']
    assert spec['problem'] == ref['reordered_prompt'] and order == item['image_order']
    torch, model = rt.torch, rt.model
    old = pre.pilot.prepare(rt.adapter, rt.p.sample('spinbench', row))
    feed = pre.pilot.prepare(rt.adapter, rt.p.sample('spinbench', spec))
    grids = old.image_grid_thw.tolist()
    assert feed.image_grid_thw.tolist() == [grids[j] for j in order]
    raw_sizes = old.image_grid_thw.prod(-1).tolist()
    pixels = old.pixel_values.split(raw_sizes)
    assert all(torch.equal(pixels[j], x)
               for j,x in zip(order,feed.pop('pixel_values').split([raw_sizes[j] for j in order])))
    ids, attn = feed.input_ids, feed.attention_mask
    n = ids.shape[-1]
    assert ids.shape[0] == 1 and bool(attn.all())
    baseline = ref['conditions']['reordered_full']
    assert all(ref['conditions'][k]['generation']['input_tokens'] == n for k in REFS)
    with torch.no_grad():
        m = model.config.vision_config.spatial_merge_size**2
        assert m == 4
        sizes = [s//m for s in raw_sizes]
        selected = [groups_for_mask(s, m, k) for s,k in zip(sizes,ref['kept_indices'],strict=True)]
        merger = model.model.visual.merger
        # Bypass the original full-grid projection: save the encoder output from
        # the merger input and return an unused shape-compatible stub.
        captured = []
        def skip_projection(module, args):
            captured.append(args[0])
            return module.linear_fc2.weight.new_empty((sum(sizes), module.linear_fc2.out_features))
        from unittest.mock import patch
        with patch.object(merger, 'forward', lambda x: skip_projection(merger, (x,))):
            model.model.get_image_features(old.pixel_values, old.image_grid_thw, return_dict=True)
        assert len(captured) == 1 and len(captured[0]) == sum(raw_sizes)
        features = captured[0].split(raw_sizes)
        visual = feed.mm_token_type_ids[0].eq(1).nonzero().flatten()
        assert torch.equal(visual, ids[0].eq(model.config.image_token_id).nonzero().flatten())
        assert len(visual) == sum(sizes)
        slots = visual.split([sizes[j] for j in order])
        rope, delta = model.model.get_rope_index(input_ids=ids,
            mm_token_type_ids=feed.mm_token_type_ids, image_grid_thw=feed.image_grid_thw, attention_mask=attn)
        assert bool((rope[..., -1]+1 == n+delta).all())
        eos = model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos,int) else set(eos)

        def generate(groups, phase):
            keep = torch.ones(n, dtype=torch.bool, device=ids.device)
            keep[visual] = False
            gathered = []
            for j, positions in zip(order, slots, strict=True):
                idx = torch.as_tensor(groups[j], device=ids.device, dtype=torch.long)
                keep[positions.index_select(0,idx)] = True
                x = features[j].reshape(sizes[j],m,-1)
                gathered.append(x.index_select(0,idx.to(x.device)).flatten(0,1))
            count = sum(len(g) for g in groups)
            assert sum(len(x) for x in gathered) == count*m
            points = merger(torch.cat(gathered)).split([len(groups[j]) for j in order])
            assert sum(map(len,points)) == count
            short = ids[:,keep]
            reduced = short.shape[1]
            assert reduced == n-len(visual)+count and bool(keep[-1])
            # Axis 0 is the causal sequence position; axes 1: are the original
            # multimodal rotary coordinates. generate increments each last value.
            pos = torch.cat([torch.arange(reduced, device=ids.device).view(1,1,-1), rope[:,:,keep]], 0)
            payload = rt.payload(pooler_output=points)
            attempts = []
            for budget in pre.pilot.BUDGETS:
                progress(phase,budget)
                assert n+budget <= model.config.text_config.max_position_embeddings
                model.model.rope_deltas = None
                tokens = model.generate(input_ids=short, attention_mask=attn[:,keep], position_ids=pos,
                    mm_encoder_outputs={'image':payload}, max_new_tokens=budget,
                    do_sample=False,use_cache=True)[0,reduced:].tolist()
                ended = bool(tokens and tokens[-1] in eos)
                prediction = rt.adapter.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
                attempts.append(dict(prediction=prediction,generated_token_ids=tokens,budget=budget,
                                     ended_with_eos=ended,budget_exhausted=not ended))
                if ended:
                    break
            return dict(prediction=prediction,attempts=attempts,generation=dict(input_tokens=reduced,
                generated_tokens=len(tokens),budget=budget,budget_exhausted=not ended))

        if smoke:
            full = generate([list(range(s)) for s in sizes], 'replay_keep_100')
            assert full['attempts'] == baseline['attempts'], (i, 'keep-100% differs from saved native generation')
        result = generate(selected, 'generate_pruned')
    letter, rule = pre.pilot.explicit_terminal_letter(result['prediction'])
    mapped = chr(65+item['new_to_original'][ord(letter)-65]) if letter and letter in spec['letters'] else None
    result.update(terminal_letter=letter, terminal_rule=rule, mapped_original_letter=mapped, terminal_correct=mapped==gold)
    return dict(row_index=i, kind=item['kind'], task=ref['task'], gold=gold, new_to_original=item['new_to_original'],
                image_order=order, image_hashes=row['images'], scene_hints=[], original_groups_per_image=sizes,
                kept_groups=selected, original_gold_mask_overlap=[sum(k//m in set(gs) for k in ks)
                    for gs,ks in zip(selected,ref['kept_indices'],strict=True)],
                reference_sha256=item['reference_sha256'], smoke_replay=smoke,
                conditions={**{k:ref['conditions'][k] for k in REFS}, KEY:result})


def summarize(plan):
    rows = [read(dest(i)) for i in plan if dest(i).exists()]
    if not rows:
        return
    write(OUT/'summary.json', dict(n=len(rows), expected=len(plan),
          comparisons=[replay.paired(rows,KEY,k) for k in REFS],
          total_groups=sum(sum(r['original_groups_per_image']) for r in rows),
          kept_groups=sum(sum(map(len,r['kept_groups'])) for r in rows),
          truncated={k:sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows) for k in (*REFS,KEY)}))
    if len(rows)==len(plan):
        write(OUT/'completion.json',dict(complete=True,n=len(rows)))


def run():
    manifest = read(OUT/'manifest.json')
    plan = manifest['plan']
    done = sum(dest(i).exists() for i in plan)
    item = {}
    def progress(phase,budget=None,**extra):
        write(OUT/'progress.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),
            physical_gpu=3,row_index=item.get('row_index'),pid=os.getpid(),**extra))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            replay.verify(manifest)
            rt = pre.Runtime()
            write(OUT/'environment.json',rt.adapter.metadata)
            for j,item in enumerate(plan):
                if dest(item).exists():
                    continue
                progress('encoding')
                write(dest(item),measure(rt,item,progress,j<3))
                done += 1
                progress('saved')
                print(f'{done}/{len(plan)} row {item["row_index"]}',flush=True)
                if done in {3,16,64,256} or done%512==0:
                    summarize(plan)
            summarize(plan)
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('plan','run','report'))
    mode = parser.parse_args().mode
    if mode == 'plan':
        setup()
    elif mode == 'run':
        run()
    else:
        summarize(read(OUT/'manifest.json')['plan'])
