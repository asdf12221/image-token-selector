"""MMSI-Bench: frozen pre-projector Gold-IG after text choice reorder."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import random
import re

import run_cross_dataset_pre_ig_option_reorder as common
import run_full_cross_dataset_pre_ig_option_reorder as checks

ROOT,RESOURCE,base,p=common.ROOT,common.RESOURCE,common.base,common.p
OUT=ROOT/'results/mmsi-pre-ig-option-reorder-offload-20261120'
TASK='mmsi_bench'
DATA=RESOURCE/'datasets/MMSI-Bench/MMSI_Bench.parquet'
LETTERS='ABCD'
KEYS=common.KEYS
read,write,sha,paired=common.read,common.write,common.sha,common.paired
activation_offload,integrated_gradients,top_token_indices=common.activation_offload,common.integrated_gradients,common.top_token_indices
retain_indices=common.retain_indices


def options(row):
    head,tail=row['question'].split('\nOptions: ',1)
    matches=list(re.finditer(r'(?<!\S)([A-D]):[ ]+',tail))
    assert ''.join(x[1] for x in matches)==LETTERS and matches[0].start()==0, row['id']
    spans=[]
    choices=[]
    for j,m in enumerate(matches):
        end=matches[j+1].start() if j<3 else len(tail)
        value=tail[m.end():end]
        body=re.fullmatch(r'(.*?)([,;.]?\s*)',value,re.S)
        spans.append((m.end(),m.end()+len(body[1])))
        choices.append(body[1])
    assert all(choices), row['id']
    return head,tail,choices,spans


def permute(task,row,i):
    head,tail,choices,spans=options(row)
    assert task==TASK
    assert not re.search(r'\b(?:option|choice)\s+[A-D]\b',head,re.I),row['id']
    fixed=[j for j,v in enumerate(choices) if re.search(r'\b(?:none|all) of the above\b',v,re.I)]
    cycle=[j for j in range(4) if j not in fixed]
    assert len(cycle)>=2
    random.Random(f'mmsi-order-20261120:{i}').shuffle(cycle)
    order=list(range(4))
    for j,k in zip(cycle,cycle[1:]+cycle[:1]):
        order[j]=k
    for j,(start,end) in reversed(list(enumerate(spans))):
        tail=tail[:start]+choices[order[j]]+tail[end:]
    moved=dict(row,question=head+'\nOptions: '+tail)
    assert options(moved)[2]==[choices[j] for j in order]
    return moved,order,LETTERS


def label_text(text,choices):
    def norm(s):
        return ' '.join(s.strip().rstrip('.').casefold().split())
    last=next((line for line in reversed(text.splitlines()) if line.strip()),'').strip().strip('`* ')
    match=re.fullmatch(r'(?:(?:final )?answer(?: is|:)?\s+|option\s+)?(?:\(([A-D])\)|([A-D])\s*[:.)])\s*(.+)',last,re.I)
    if match:
        letter=(match[1] or match[2]).upper()
        if norm(match[3])==norm(choices[LETTERS.index(letter)]):
            return letter
    return None


@contextmanager
def ig_weight_offload(model, enabled, device):
    if not enabled:
        yield
        return
    # These frozen modules are not used during the attribution pass; the
    # single requested output logit uses a cloned row of the LM head.
    modules=(model.model.visual.blocks,model.lm_head)
    try:
        for module in modules:
            module.to('cpu')
        yield
    finally:
        for module in modules:
            module.to(device)


def measure(rt,item,row,progress):
    torch,model=rt.torch,rt.model
    task,i=item['task'],item['row_index']
    perm,order,letters=permute(task,row,i)
    assert order==item['new_to_original']
    origspec,newsp=p.sample(task,row),p.sample(task,perm)
    orig,new=base.prepare(rt.adapter,origspec),base.prepare(rt.adapter,newsp)
    assert torch.equal(orig.pixel_values,new.pixel_values) and torch.equal(orig.image_grid_thw,new.image_grid_thw)
    hashes=[]
    for part in origspec['content'][:-1]:
        image=part['image']
        h=hashlib.sha256(str(image.size).encode())
        h.update(image.tobytes())
        hashes.append(h.hexdigest())
    assert len(hashes)==item['images']
    gold=row['answer'].strip().upper()
    tok=rt.adapter.processor.tokenizer
    ids=tok.encode(gold,add_special_tokens=False)
    assert len(ids)==1
    token=ids[0]
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    with torch.no_grad():
        encoded=model.model.get_image_features(orig.pixel_values,orig.image_grid_thw,return_dict=True)
        full=tuple(encoded.pooler_output)
        sizes=[len(x) for x in full]
        m=model.config.vision_config.spatial_merge_size**2
        assert m==4
        pre=tuple(encoded.last_hidden_state.split([m*s for s in sizes]))
        feeds=[{k:v for k,v in x.items() if k!='pixel_values'} for x in (orig,new)]
        aff=dict(feeds[0])
        aff['position_ids'],_=model.model.get_rope_index(input_ids=aff['input_ids'],mm_token_type_ids=aff['mm_token_type_ids'],
                                                       image_grid_thw=aff['image_grid_thw'],attention_mask=aff['attention_mask'])
    def project(points):
        return tuple(model.model.visual.merger(torch.cat([x.to(full[0].dtype) for x in points])).split(sizes))
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(project(pre),full))
    device=pre[0].device
    offloaded=len(sizes)>=5 or sum(sizes)>=3500
    head=model.lm_head
    weight=head.weight[token:token+1].detach().clone()
    bias=None if head.bias is None else head.bias[token:token+1].detach().clone()
    def scalar(points):
        hs=model.model(**aff,mm_encoder_outputs={'image':rt.payload(pooler_output=project(points))},
                       use_cache=False,return_dict=True).last_hidden_state[:,-1:,:]
        return torch.nn.functional.linear(hs,weight,bias).float().reshape(())
    progress('one_step_gold_ig',offloaded=offloaded)
    with ig_weight_offload(model,offloaded,device), activation_offload():
        scores,diagnostics=integrated_gradients(pre,scalar,steps=1)
    kept=[top_token_indices(v,50).tolist() for v in scores]
    conditions={}
    with torch.no_grad():
        changed,retention=retain_indices(pre,kept)
        masked=project(changed)
        for name,(feed,points) in zip(KEYS,[(feeds[0],full),(feeds[0],masked),(feeds[1],full),(feeds[1],masked)]):
            n=feed['input_ids'].shape[1]
            assert int(feed['mm_token_type_ids'].eq(1).sum())==sum(sizes)
            attempts=[]
            for budget in base.BUDGETS:
                progress(name,budget)
                model.model.rope_deltas=None
                assert n+budget<=model.config.text_config.max_position_embeddings
                ids=model.generate(**feed,mm_encoder_outputs={'image':rt.payload(pooler_output=points)},
                                   do_sample=False,use_cache=True,max_new_tokens=budget)[0,n:].tolist()
                text=tok.decode(ids,skip_special_tokens=True).strip()
                ended=bool(ids and ids[-1] in eos)
                attempts.append(dict(prediction=text,generated_token_ids=ids,budget=budget,ended_with_eos=ended,budget_exhausted=not ended))
                if ended:
                    break
            letter,rule=base.explicit_terminal_letter(text)
            mapped=(letters[order[letters.index(letter)]] if name.startswith('reordered') else letter) if letter in tuple(letters) else None
            choices=options(perm if name.startswith('reordered') else row)[2]
            echo_label=letter if letter in tuple(letters) else None
            if echo_label is None and ended:
                echo_label=label_text(text,choices)
            echo_mapped=letters[order[letters.index(echo_label)]] if echo_label and name.startswith('reordered') else echo_label
            target=letters[order.index(letters.index(gold))] if name.startswith('reordered') else gold
            official=p.module(task).msr_process_results(dict(row,answer=target),[text])['average']
            conditions[name]=dict(echo_correct=echo_mapped==gold,echo_mapped=echo_mapped,
                official_correct=bool(official['score']),official_missing='note' in official,prediction=text,attempts=attempts,terminal_letter=letter,terminal_rule=rule,
                mapped_original_letter=mapped,terminal_correct=mapped==gold,generation=dict(input_tokens=n,
                    generated_tokens=len(ids),budget=budget,budget_exhausted=not ended))
    return dict(**item,gold=gold,image_hashes=hashes,scene_hints=[],
        original_prompt=origspec['content'][-1]['text'],reordered_prompt=newsp['content'][-1]['text'],
        diagnostics=diagnostics,ig_weight_offload=offloaded,retention=retention,conditions=conditions)


def setup():
    import pyarrow.parquet as pq
    parent=read(common.OUT/'manifest.json')
    prior=read(base.HISTORY/'manifest.json')
    model=Path(prior['modeling_source'])
    assert sha(model)==prior['modeling_source_sha256']
    digest=sha(DATA)
    assert digest==next(x['lfs']['oid'] for x in read(DATA.parent/'download_manifest.json')['files'] if x['path']==DATA.name)
    sources=dict(parent['sources'])
    for name in ('scripts/run_mmsi_pre_ig_option_reorder_offload.py','scripts/launch_mmsi_pre_ig_option_reorder.sh',
                 'scripts/run_full_cross_dataset_pre_ig_option_reorder.py','scripts/audit_cross_dataset_pre_ig_option_reorder.py',
                 'evaluation/reference/lmms/mmsi_bench/utils.py','evaluation/reference/lmms/mmsi_bench/msr_bench.yaml'):
        sources[name]=sha(ROOT/name)
    rows=pq.read_table(DATA,columns=['id','question','answer','question_type','images']).to_pylist()
    plan=[]
    for i,r in enumerate(rows):
        moved,order,_=permute(TASK,r,i)
        assert r['answer'] in tuple(LETTERS) and moved['question']!=r['question']
        choices=options(r)[2]
        plan.append(dict(task=TASK,row_index=i,dataset_id=r['id'],images=len(r['images']),
                         stratum=r['question_type'],new_to_original=order,
                         fixed_position=any(j==k for j,k in enumerate(order)),
                         duplicate_options=len(set(choices))<4,
                         ambiguous_gold=choices.count(choices[LETTERS.index(r['answer'])])>1))
    assert len(plan)==len({x['dataset_id'] for x in plan})==1000
    random.Random('mmsi-row-order-20261120').shuffle(plan)
    # Include the largest multi-image inputs in the initial smoke test.
    pilot=next(x for x in plan if x['images']==max(y['images'] for y in plan))
    plan.remove(pilot)
    plan.insert(1,pilot)
    manifest=dict(plan=plan,physical_gpu=7,sources=sources,files={str(DATA):digest,str(model):sha(model)},
                  model=parent['model'],generation=parent['generation'])
    checks.verify(manifest)
    dest=OUT/'manifest.json'
    if dest.exists():
        assert read(dest)==manifest
    else:
        for name in sources:
            snap=OUT/'source'/name
            snap.parent.mkdir(parents=True,exist_ok=True)
            snap.write_bytes((ROOT/name).read_bytes())
        write(dest,manifest)
    print(f"Planned {len(plan)} MMSI rows; fixed semantic option in {sum(x['fixed_position'] for x in plan)}; image counts {dict(Counter(x['images'] for x in plan))}",flush=True)


def path(item):
    return OUT/'rows'/f'{item["row_index"]:05d}.json'


def summarize(plan):
    rows=[read(path(item)) for item in plan if path(item).exists()]
    if not rows:
        return
    fields=['terminal_correct','echo_correct','official_correct']
    pairs=[(KEYS[1],KEYS[0]),(KEYS[3],KEYS[2])]
    results={f:[paired(rows,x,y,field=f) for x,y in pairs] for f in fields}
    subset=[r for r in rows if not r['fixed_position']]
    strict_subset={f:paired(subset,*pairs[1],field=f) for f in fields} if subset else {}
    clean=[r for r in subset if not r['duplicate_options']]
    clean_pairs={f:paired(clean,*pairs[1],field=f) for f in fields} if clean else {}
    out=dict(n=len(rows),expected=len(plan),fixed_position=sum(r['fixed_position'] for r in rows),
             duplicate_options=sum(r['duplicate_options'] for r in rows),
             ambiguous_gold=sum(r['ambiguous_gold'] for r in rows),
             comparisons=results,without_fixed_option=strict_subset,unique_choices_full_reorder=clean_pairs,
             conditions={k:dict(truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows),
                 no_terminal=sum(r['conditions'][k]['mapped_original_letter'] is None for r in rows),
                 no_letter_or_echo=sum(r['conditions'][k]['echo_mapped'] is None for r in rows),
                 official_missing=sum(r['conditions'][k]['official_missing'] for r in rows)) for k in KEYS})
    write(OUT/'summary.json',out)
    lines=[f'# MMSI-Bench frozen Gold-IG: {len(rows)}/{len(plan)}','',
           '| Scoring | Original full → mean | Original gain | Reordered full → mean | Reordered gain (95% paired CI) |',
           '|---|---:|---:|---:|---:|']
    for field,(a,b) in results.items():
        fmt=lambda v:f"{100*v['reference_accuracy']:.2f}% → {100*v['accuracy']:.2f}%"
        ci=', '.join(f'{v:+.2f}' for v in b['ci95_pp']) if b['ci95_pp'] else 'n/a'
        lines.append(f"| {field} | {fmt(a)} | {a['gain_pp']:+.2f} pp | {fmt(b)} | {b['gain_pp']:+.2f} pp [{ci}] |")
    lines+=['',
            'Truncated by condition: '+', '.join('{}={}'.format(k,v['truncated']) for k,v in out['conditions'].items())+'.',
            f"{out['fixed_position']} rows keep their “None of the above” option in its original slot.",
            f"{out['duplicate_options']} rows have repeated option text; {out['ambiguous_gold']} repeat a gold choice. The summary includes a sensitivity analysis excluding repeated options and fixed slots.",
            'Gold labels are used to construct the frozen mask. Statistics use a paired bootstrap grouped by shared image hashes.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    if len(rows)==len(plan):
        write(OUT/'completion.json',dict(complete=True,rows=len(rows)))


def run():
    manifest=read(OUT/'manifest.json')
    plan=manifest['plan']
    done=sum(path(i).exists() for i in plan)
    item={}
    def progress(phase,budget=None,**kw):
        write(OUT/'progress.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),physical_gpu=7,
             row_index=item.get('row_index'),pid=os.getpid(),**kw))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('validating')
            checks.verify(manifest)
            progress('loading')
            rt=common.Runtime()
            rows=p.load_rows(TASK)
            write(OUT/'environment.json',dict(physical_gpu=7,adapter=rt.adapter.metadata,cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
            for item in plan:
                dst=path(item)
                if dst.exists():
                    continue
                row=rows[item['row_index']]
                assert row['id']==item['dataset_id']
                progress('encoding')
                write(dst,measure(rt,item,row,progress))
                done+=1
                progress('saved')
                print(f"{done}/{len(plan)} row={item['row_index']} images={item['images']}",flush=True)
                if done in {16,64,256,512,768}:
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
