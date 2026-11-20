"""SpinBench: Scale visual V projections by 2 after mean replacement, under the fixed SpinBench option reorder."""
import argparse
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import random

import run_full_pre_ig_option_reorder as pre
from evaluation.visual_value_projection import VisualValueProjection
from evaluation.entropy_ig_retention import retain_indices
from scripts.report_full_preprojector_gold_ig_recovery import paired

ROOT=pre.ROOT
OUT=ROOT/'results/spinbench-reordered-gold-ig-v2-20261120'
read,write,sha=pre.read,pre.write,pre.sha
KEYS=('original_full','original_mean','reordered_full','reordered_mean')
LAYERS=(3,7,11,15,19,23,27,31)
V='reordered_mean_v2'


def setup():
    mp=pre.OUT/'manifest.json'
    m=read(mp)
    assert read(pre.OUT/'completion.json')['complete']
    h=read(pre.HISTORY/'manifest.json')
    model=Path(h['modeling_source'])
    assert sha(model)==h['modeling_source_sha256']
    data=pre.RESOURCE/'datasets/SpinBench/test.jsonl'
    assert sha(data)==m['dataset_sha256']
    files={str(p):sha(p) for p in (mp,model,data)}
    sources=dict(m['sources'])
    for name in ('scripts/run_spinbench_reordered_gold_ig_v2.py','scripts/launch_spinbench_reordered_gold_ig_v2.sh',
                 'scripts/report_full_preprojector_gold_ig_recovery.py','scripts/report_cross_task_image_shuffle.py','evaluation/visual_value_projection.py'):
        sources[name]=sha(ROOT/name)
    plan=[]
    for i in m['plan']:
        path=pre.OUT/'rows'/f'{i["row_index"]:05d}.json'
        r=read(path)
        assert r['new_to_original']==i['new_to_original'] and set(r['conditions'])==set(KEYS)
        plan.append(dict(**i,reference_sha256=sha(path)))
    assert len(plan)==2739
    random.Random('spinbench-reordered-v2-20261120').shuffle(plan)
    pilot=[next(i for i in plan if i['kind']==kind) for kind in ('text','candidate_images','reference_images')]
    plan=pilot+[i for i in plan if i not in pilot]
    manifest=dict(plan=plan,sources=sources,files=files,physical_gpu=2,model=m['model'],generation=m['generation'],
                  method='Replay saved pre-projector Gold-IG mask. After mean replacement, scale V by two during prefill at each merged slot with at least one retained input row.')
    verify(manifest)
    target=OUT/'manifest.json'
    if target.exists():
        assert read(target)==manifest
    else:
        for name in sources:
            d=OUT/'source'/name
            d.parent.mkdir(parents=True,exist_ok=True)
            d.write_bytes((ROOT/name).read_bytes())
        write(target,manifest)
    print(f'Planned {len(plan)} paired SpinBench rows.',flush=True)


def verify(manifest):
    for root,items in ((ROOT,manifest['sources']),(Path('/'),manifest['files'])):
        for name,digest in items.items():
            assert sha(root/name)==digest,name


def dest(item):
    return OUT/'rows'/f'{item["row_index"]:05d}.json'


def measure(rt,item,progress,smoke):
    i=item['row_index']
    row=rt.rows[i]
    source=pre.OUT/'rows'/f'{i:05d}.json'
    assert sha(source)==item['reference_sha256']
    ref=read(source)
    gold=row['answer'].strip()
    assert (gold,row['problem'],row['images'])==(ref['gold'],ref['original_prompt'],ref['images'])
    spec=pre.pilot.reorder(row,item['new_to_original'])
    order=spec['image_order']
    assert spec['problem']==ref['reordered_prompt'] and order==item['image_order']
    torch,model=rt.torch,rt.model
    old=pre.pilot.prepare(rt.adapter,rt.p.sample('spinbench',row))
    feed=pre.pilot.prepare(rt.adapter,rt.p.sample('spinbench',spec))
    assert feed.image_grid_thw.tolist()==[old.image_grid_thw.tolist()[j] for j in order]
    grids=old.image_grid_thw.prod(-1).tolist()
    old_pixels=old.pixel_values.split(grids)
    assert all(torch.equal(old_pixels[j],x) for j,x in zip(order,feed.pop('pixel_values').split([grids[j] for j in order])))
    n=feed.input_ids.shape[1]
    baseline=ref['conditions']['reordered_mean']
    assert n==baseline['generation']['input_tokens']
    with torch.no_grad():
        encoded=model.model.get_image_features(old.pixel_values,old.image_grid_thw,return_dict=True)
        sizes=[len(x) for x in encoded.pooler_output]
        m=model.config.vision_config.spatial_merge_size**2
        assert m==4
        feat=encoded.last_hidden_state.split([s*m for s in sizes])
        changed,audit=retain_indices(feat,ref['kept_indices'])
        assert audit==ref['conditions']['original_mean']['retention']
        masked=model.model.visual.merger(torch.cat(changed)).split(sizes)
        visual=feed.mm_token_type_ids[0].eq(1).nonzero().flatten().tolist()
        assert len(visual)==sum(sizes)
        assert torch.equal(feed.input_ids[0,visual],torch.full_like(feed.input_ids[0,visual],model.config.image_token_id))
        positions=[]
        offset=0
        for j in order:
            groups=sorted({k//m for k in ref['kept_indices'][j]})
            positions.extend(visual[offset+k] for k in groups)
            offset+=sizes[j]
        assert len(positions)==len(set(positions)) and offset==len(visual)
        payload=rt.payload(pooler_output=tuple(masked[j] for j in order))
        eos=model.generation_config.eos_token_id
        eos={eos} if isinstance(eos,int) else set(eos)
        def generate(factor):
            attempts=[]
            for budget in pre.pilot.BUDGETS:
                progress('generate',budget,factor=factor)
                assert n+budget<=model.config.text_config.max_position_embeddings
                model.model.rope_deltas=None
                context=VisualValueProjection(model,positions,n,factor) if factor is not None else nullcontext()
                with context as hook:
                    ids=model.generate(**feed,mm_encoder_outputs={'image':payload},max_new_tokens=budget,
                                       do_sample=False,use_cache=True)[0,n:].tolist()
                audits=hook.audit if hook else []
                if hook:
                    assert tuple(a['layer'] for a in audits)==LAYERS
                    assert all(a['selected']==len(positions) for a in audits)
                ended=bool(ids and ids[-1] in eos)
                text=rt.adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
                attempts.append(dict(prediction=text,generated_token_ids=ids,budget=budget,ended_with_eos=ended,
                                     budget_exhausted=not ended,projection_audit=audits))
                if ended:
                    break
            return attempts
        if smoke:
            expected=[a['generated_token_ids'] for a in baseline['attempts']]
            for factor in (None,1):
                assert [a['generated_token_ids'] for a in generate(factor)]==expected,(i,factor,'replay mismatch')
        attempts=generate(2)
    a=attempts[-1]
    letter,rule=pre.pilot.explicit_terminal_letter(a['prediction'])
    mapped=chr(65+item['new_to_original'][ord(letter)-65]) if letter in tuple(spec['letters']) else None
    result=dict(prediction=a['prediction'],attempts=attempts,terminal_letter=letter,terminal_rule=rule,
                mapped_original_letter=mapped,terminal_correct=mapped==gold,
                generation=dict(input_tokens=n,generated_tokens=len(a['generated_token_ids']),budget=a['budget'],
                                budget_exhausted=a['budget_exhausted']))
    return dict(row_index=i,kind=item['kind'],task=ref['task'],gold=gold,new_to_original=item['new_to_original'],
                image_order=order,image_hashes=row['images'],scene_hints=[],selected_positions=positions,visual_slots=len(visual),
                reference_sha256=item['reference_sha256'],smoke_replay=smoke,
                conditions={'reordered_full':ref['conditions']['reordered_full'],'reordered_mean':baseline,V:result})


def summarize(plan):
    rows=[read(dest(i)) for i in plan if dest(i).exists()]
    if not rows:
        return
    refs=('reordered_full','reordered_mean')
    comps=[paired(rows,V,k) for k in refs]
    stats=dict(n=len(rows),expected=len(plan),comparisons=comps,
               mean_coverage=sum(len(r['selected_positions'])/r['visual_slots'] for r in rows)/len(rows),
               truncated={k:sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows) for k in (*refs,V)})
    write(OUT/'summary.json',stats)
    report=[f'# SpinBench reordered V×2 ({len(rows)}/{len(plan)})','',
            '| Reference | Reference accuracy | Mean + V×2 | Gain (pp) | 95% paired interval (pp) |',
            '|---|---:|---:|---:|---:|']
    for c in comps:
        ci=', '.join(f'{v:+.2f}' for v in c['ci95_pp']) if c['ci95_pp'] else 'N/A'
        report.append(f"| {c['reference']} | {100*c['reference_accuracy']:.2f}% | {100*c['accuracy']:.2f}% | {c['gain_pp']:+.2f} | {ci} |")
    report+=['', f"V×2 selected {100*stats['mean_coverage']:.2f}% of merged visual slots on average."]
    (OUT/'report.md').write_text('\n'.join(report)+'\n')
    if len(rows)==len(plan):
        write(OUT/'completion.json',dict(complete=True,n=len(rows)))


def run():
    m=read(OUT/'manifest.json')
    plan=m['plan'];done=sum(dest(i).exists() for i in plan);item={}
    def progress(phase,budget=None,**kw):
        write(OUT/'progress.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),physical_gpu=2,
                                      row_index=item.get('row_index'),pid=os.getpid(),**kw))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            verify(m)
            rt=pre.Runtime()
            assert tuple(i for i,t in enumerate(rt.model.config.text_config.layer_types) if t=="full_attention")==LAYERS
            write(OUT/'environment.json',rt.adapter.metadata)
            for j,item in enumerate(plan):
                if dest(item).exists():
                    continue
                progress('encoding')
                write(dest(item),measure(rt,item,progress,j<3))
                done+=1
                progress('saved')
                print(f'{done}/{len(plan)} row {item["row_index"]}',flush=True)
                if done in {3,16,64,256} or done%512==0:
                    summarize(plan)
            summarize(plan)
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','run','report'))
    mode=p.parse_args().mode
    if mode=='plan':
        setup()
    elif mode=='run':
        run()
    else:
        summarize(read(OUT/'manifest.json')['plan'])
