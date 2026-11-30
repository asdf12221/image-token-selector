"""Replay saved pre-projector Gold-IG masks and add V×2 on reordered prompts."""
import argparse
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import random

import run_cross_dataset_pre_ig_option_reorder as common
import run_full_cross_dataset_pre_ig_option_reorder as full
import run_more_pre_ig_option_reorder as more
from audit_cross_dataset_pre_ig_option_reorder import label_text_echo
from evaluation.visual_value_projection import VisualValueProjection

ROOT=common.ROOT
OUT=ROOT/'results/reordered-gold-ig-v-projection-20261120'
PARENTS={'cv_bench':full.OUT,'mmvp':more.OUT}
read,write,sha=common.read,common.write,common.sha
LAYERS=[3,7,11,15,19,23,27,31]
FULL,MEAN,V='reordered_full','reordered_mean','reordered_mean_v2'


def setup():
    sources={}
    files={}
    plan=[]
    gen={}
    for task,parent in PARENTS.items():
        manifest=read(parent/'manifest.json')
        sources.update(manifest['sources'])
        files.update(manifest['files'])
        files[str(parent/'manifest.json')]=sha(parent/'manifest.json')
        gen[task]=manifest['generation']
        items=[]
        for item in manifest['plan']:
            if item['task']!=task:
                continue
            path=parent/'rows'/task/f'{item["row_index"]:05d}.json'
            row=read(path)
            assert set(common.KEYS)==set(row['conditions']) and row['new_to_original']==item['new_to_original']
            items.append(dict(task=task,row_index=item['row_index'],history=str(path),history_sha256=sha(path)))
        assert len(items)=={'cv_bench':2638,'mmvp':300}[task]
        random.Random('reordered-v2-'+task).shuffle(items)
        plan.extend(items)
    # Interleave datasets, giving both identical preflight coverage.
    plan.sort(key=lambda x: x['row_index'])
    random.Random('reordered-v2-both').shuffle(plan)
    pilot=[next(i for i in plan if i['task']==task) for task in PARENTS]
    plan=pilot+[i for i in plan if i not in pilot]
    for name in ('scripts/run_reordered_gold_ig_v_projection.py','scripts/launch_reordered_gold_ig_v_projection.sh',
                 'evaluation/visual_value_projection.py'):
        sources[name]=sha(ROOT/name)
    manifest=dict(sources=sources,files=files,plan=plan,generation=gen,layers=LAYERS,factor=2,
                  selection='A merged group receives V x2 if at least one of its four pre-projector rows is retained.')
    full.verify(manifest)
    if (OUT/'manifest.json').exists():
        assert read(OUT/'manifest.json')==manifest
    else:
        for name in sources:
            dest=OUT/'source'/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
        write(OUT/'manifest.json',manifest)
    print(f'Planned {len(plan)} paired rows; first two replay saved outputs with no hook and with ×1.',flush=True)


def dest(i):
    return OUT/'rows'/i['task']/f'{i["row_index"]:05d}.json'


def apply_echo(c,history,task,letters):
    echo=(label_text_echo if task=='cv_bench' else more.echo)(c,history['reordered_prompt'],task,letters)
    mapped=letters[history['new_to_original'][letters.index(echo)]] if echo else None
    c['echo_correct']=c['terminal_correct'] or mapped==history['gold']


def measure(rt,item,row,progress,smoke):
    task,i=item['task'],item['row_index']
    source=Path(item['history'])
    assert sha(source)==item['history_sha256']
    h=read(source)
    mod=common if task=='cv_bench' else more
    reordered,order,letters=mod.permute(task,row,i)
    assert order==h['new_to_original']
    spec=common.p.sample(task,reordered)
    assert spec['content'][-1]['text']==h['reordered_prompt']
    image=spec['content'][0]['image']
    digest=hashlib.sha256(str(image.size).encode())
    digest.update(image.tobytes())
    assert [digest.hexdigest()]==h['image_hashes']
    assert (row['answer'].strip('()') if task=='cv_bench' else more.gold_for(task,row))==h['gold']
    torch,model=rt.torch,rt.model
    batch=common.base.prepare(rt.adapter,spec)
    feed={k:v for k,v in batch.items() if k!='pixel_values'}
    n=feed['input_ids'].shape[1]
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    tok=rt.adapter.processor.tokenizer
    with torch.no_grad():
        encoded=model.model.get_image_features(batch.pixel_values,batch.image_grid_thw,return_dict=True)
        sizes=[len(x) for x in encoded.pooler_output]
        m=model.config.vision_config.spatial_merge_size**2
        assert m==4 and len(sizes)==len(h['retention'])
        pre=tuple(encoded.last_hidden_state.split([m*s for s in sizes]))
        keep=[r['kept_indices'] for r in h['retention']]
        changed,audit=common.retain_indices(pre,keep)
        assert audit==h['retention']
        masked=tuple(model.model.visual.merger(torch.cat([x.to(encoded.pooler_output[0].dtype) for x in changed])).split(sizes))
        visual=feed['mm_token_type_ids'][0].eq(1).nonzero().flatten().tolist()
        assert len(visual)==sum(sizes)
        assert all(int(feed['input_ids'][0,j])==model.config.image_token_id for j in visual)
        selected,occupancy,offset=[],[],0
        for size,indices in zip(sizes,keep):
            counts=[0]*size
            for j in indices:
                counts[j//m]+=1
            occupancy.append([counts.count(j) for j in range(m+1)])
            selected.extend(visual[offset+j] for j,k in enumerate(counts) if k)
            offset+=size
        assert n==h['conditions'][MEAN]['generation']['input_tokens']

        def generate(factor):
            attempts=[]
            for budget in common.base.BUDGETS:
                progress('generate',factor=factor,budget=budget)
                model.model.rope_deltas=None
                hook=VisualValueProjection(model,selected,n,factor) if factor is not None else contextlib.nullcontext()
                with hook as projection:
                    ids=model.generate(**feed,mm_encoder_outputs={'image':rt.payload(pooler_output=masked)},
                        do_sample=False,use_cache=True,max_new_tokens=budget)[0,n:].tolist()
                if projection:
                    assert [a['layer'] for a in projection.audit]==LAYERS
                ended=bool(ids and ids[-1] in eos)
                text=tok.decode(ids,skip_special_tokens=True).strip()
                attempts.append(dict(prediction=text,generated_token_ids=ids,budget=budget,ended_with_eos=ended,
                                     budget_exhausted=not ended,projection_audit=projection.audit if projection else []))
                if ended:
                    break
            return attempts

        if smoke:
            expected=[a['generated_token_ids'] for a in h['conditions'][MEAN]['attempts']]
            for factor in (None,1.0):
                assert [a['generated_token_ids'] for a in generate(factor)]==expected, (task,i,factor,'historical replay mismatch')
        attempts=generate(2.0)
    final=attempts[-1]
    text=final['prediction']
    letter,rule=common.base.explicit_terminal_letter(text)
    mapped=letters[order[letters.index(letter)]] if letter in tuple(letters) else None
    c=dict(prediction=text,attempts=attempts,terminal_letter=letter,terminal_rule=rule,mapped_original_letter=mapped,
           terminal_correct=mapped==h['gold'],generation=dict(input_tokens=n,generated_tokens=len(final['generated_token_ids']),
              budget=final['budget'],budget_exhausted=final['budget_exhausted']))
    conditions={FULL:h['conditions'][FULL],MEAN:h['conditions'][MEAN],V:c}
    for v in conditions.values():
        apply_echo(v,h,task,letters)
    return dict(task=task,row_index=i,history_sha256=item['history_sha256'],gold=h['gold'],new_to_original=order,
                image_hashes=h['image_hashes'],scene_hints=h['scene_hints'],positions=selected,visual_positions=len(visual),
                occupancy_by_image=occupancy,conditions=conditions,smoke_replay=smoke)


def summarize(plan):
    results={}
    for task in PARENTS:
        items=[i for i in plan if i['task']==task]
        rows=[read(dest(i)) for i in items if dest(i).exists()]
        if rows:
            results[task]=dict(n=len(rows),expected=len(items),
                comparisons={field:[common.paired(rows,V,k,field=field) for k in (MEAN,FULL)]
                             for field in ('echo_correct','terminal_correct')},
                mean_v_coverage=sum(len(r['positions'])/r['visual_positions'] for r in rows)/len(rows),
                truncated={k:sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows) for k in (FULL,MEAN,V)})
    write(OUT/'summary.json',results)
    if len(results)==len(PARENTS) and all(r['n']==r['expected'] for r in results.values()):
        write(OUT/'completion.json',dict(complete=True,rows=len(plan)))


def run():
    manifest=read(OUT/'manifest.json')
    plan=manifest['plan']
    done=sum(dest(i).exists() for i in plan)
    item={}
    def progress(phase,**kw):
        write(OUT/'progress.json',dict(phase=phase,completed=done,expected=len(plan),physical_gpu=2,pid=os.getpid(),
                                      task=item.get('task'),row_index=item.get('row_index'),**kw))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            full.verify(manifest)
            rt=common.Runtime()
            assert [i for i,layer in enumerate(rt.model.config.text_config.layer_types) if layer=='full_attention']==LAYERS
            rows={task:common.p.load_rows(task) for task in PARENTS}
            write(OUT/'environment.json',rt.adapter.metadata)
            for j,item in enumerate(plan):
                target=dest(item)
                if target.exists():
                    continue
                progress('prepare')
                write(target,measure(rt,item,rows[item['task']][item['row_index']],progress,j<2))
                done+=1
                progress('saved')
                print(f'{done}/{len(plan)} {item["task"]} row {item["row_index"]}',flush=True)
                if done in {2,16,64,256} or done%512==0:
                    summarize(plan)
            summarize(plan)
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['plan','run','report'])
    mode=ap.parse_args().mode
    if mode=='plan':
        setup()
    elif mode=='run':
        run()
    else:
        summarize(read(OUT/'manifest.json')['plan'])
