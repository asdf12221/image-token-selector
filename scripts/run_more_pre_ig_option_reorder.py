"""Frozen original-prompt pre-projector Gold-IG on standard 3DSRBench and MMVP."""
import argparse
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import random
import re

import run_cross_dataset_pre_ig_option_reorder as common
import run_full_cross_dataset_pre_ig_option_reorder as report

ROOT,RESOURCE=common.ROOT,common.RESOURCE
OUT=ROOT/'results/more-pre-ig-option-reorder-20261120'
TASKS={'3dsrbench':0,'mmvp':7}
FILES={'3dsrbench':RESOURCE/'datasets/3DSRBench/3dsrbench_v1_vlmevalkit.tsv',
       'mmvp':RESOURCE/'datasets/MMVP/evaluation.jsonl'}
base,p=common.base,common.p
read,write,sha=common.read,common.write,common.sha
KEYS=common.KEYS
Runtime=common.Runtime
activation_offload,integrated_gradients,top_token_indices=common.activation_offload,common.integrated_gradients,common.top_token_indices
retain_indices=common.retain_indices


def rows_for(task):
    if task=='mmvp':
        return p.load_rows(task)
    csv.field_size_limit(2**30)
    with FILES[task].open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    images={r['index']:r['image'] for r in rows}
    for r in rows:
        visited=set()
        while r['image'] in images and len(r['image'])<64:
            assert r['image'] not in visited
            visited.add(r['image'])
            r['image']=images[r['image']]
        assert len(r['image'])>=64
        for k in 'ABCD':
            if not r[k] or r[k].lower()=='nan':
                r[k]=None
    return rows


def gold_for(task,row):
    return row['answer'].strip().upper() if task=='3dsrbench' else p.module(task)._normalize_answer(row['Correct Answer'])


def permute(task,row,i):
    if task=='3dsrbench':
        letters=''.join(k for k in 'ABCD' if row[k] is not None)
        assert letters=='ABCD'[:len(letters)]
        choices=[row[k] for k in letters]
    else:
        choices=p.module(task)._parse_options(row['Options'])
        letters='AB'
    assert len(choices)==len(letters)==len(set(choices)) and 2<=len(choices)<=4
    cycle=list(range(len(choices)))
    random.Random(f'more-order-20261120:{task}:{i}').shuffle(cycle)
    order=[cycle[(cycle.index(j)+1)%len(cycle)] for j in range(len(choices))]
    moved=[choices[j] for j in order]
    if task=='3dsrbench':
        new=dict(row,**dict(zip(letters,moved)))
    else:
        new=dict(row,Options=moved)
    assert all(j!=k for j,k in enumerate(order))
    return new,order,letters


def setup():
    prev=read(common.OUT/'manifest.json')
    sources=dict(prev['sources'])
    for f in ('scripts/run_more_pre_ig_option_reorder.py','scripts/launch_more_pre_ig_option_reorder.sh',
              'scripts/run_full_cross_dataset_pre_ig_option_reorder.py','scripts/audit_cross_dataset_pre_ig_option_reorder.py'):
        sources[f]=sha(ROOT/f)
    previous_model=read(base.HISTORY/'manifest.json')
    model_file=Path(previous_model['modeling_source'])
    assert sha(model_file)==previous_model['modeling_source_sha256']
    files={str(f):sha(f) for f in [*FILES.values(),model_file,*(RESOURCE/'evaluation/reference/lmms'/t/'utils.py' for t in TASKS)]}
    plan=[]
    for task in TASKS:
        rows=rows_for(task)
        group=[]
        for i,row in enumerate(rows):
            _,order,letters=permute(task,row,i)
            assert gold_for(task,row) in letters
            group.append(dict(task=task,row_index=i,new_to_original=order,
                              stratum=row['category'] if task=='3dsrbench' else 'visual_discrimination'))
        random.Random(f'more-pre-ig-row-order:{task}').shuffle(group)
        plan.extend(group)
        print(task,len(rows),flush=True)
    manifest=dict(model=prev['model'],generation=prev['generation'],sources=sources,files=files,plan=plan,physical_gpus=TASKS)
    report.verify(manifest)
    dest=OUT/'manifest.json'
    if dest.exists():
        assert read(dest)==manifest
    else:
        write(dest,manifest)
        for s in sources:
            d=OUT/'source'/s
            d.parent.mkdir(parents=True,exist_ok=True)
            d.write_bytes((ROOT/s).read_bytes())


def scene_hints(task,row):
    if task=='mmvp':
        return common.scene_hints(task,row)
    return [row['image_url']] if row.get('image_url') else []


def measure(rt,item,row,progress):
    torch,model=rt.torch,rt.model
    task,i=item['task'],item['row_index']
    perm,order,letters=permute(task,row,i)
    assert order==item['new_to_original']
    origspec,newsp=p.sample(task,row),p.sample(task,perm)
    orig,new=base.prepare(rt.adapter,origspec),base.prepare(rt.adapter,newsp)
    assert torch.equal(orig.pixel_values,new.pixel_values) and torch.equal(orig.image_grid_thw,new.image_grid_thw)
    image=origspec['content'][0]['image']
    h=hashlib.sha256(str(image.size).encode());h.update(image.tobytes())
    gold=gold_for(task,row)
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
    def scalar(points):
        hs=model.model(**aff,mm_encoder_outputs={'image':rt.payload(pooler_output=project(points))},
                       use_cache=False,return_dict=True).last_hidden_state[:,-1:,:]
        head=model.lm_head
        return torch.nn.functional.linear(hs,head.weight[token:token+1],
            None if head.bias is None else head.bias[token:token+1]).float().reshape(())
    progress('one_step_gold_ig')
    with activation_offload():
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
            conditions[name]=dict(prediction=text,attempts=attempts,terminal_letter=letter,terminal_rule=rule,
                mapped_original_letter=mapped,terminal_correct=mapped==gold,generation=dict(input_tokens=n,
                    generated_tokens=len(ids),budget=budget,budget_exhausted=not ended))
    return dict(**item,gold=gold,image_hashes=[h.hexdigest()],scene_hints=scene_hints(task,row),
        original_prompt=origspec['content'][-1]['text'],reordered_prompt=newsp['content'][-1]['text'],
        diagnostics=diagnostics,retention=retention,conditions=conditions)


def echo(v,prompt,task,letters):
    if v['mapped_original_letter'] is not None or v['generation']['budget_exhausted']:
        return None
    options={}
    for letter in letters:
        match=re.findall(rf'(?m)^{letter}\. (.+)$',prompt)
        if len(match)!=1:
            return None
        text=match[0]
        if task=='mmvp' and letter==letters[-1]:
            text=text.removesuffix("Answer with the option's letter from the given choices directly.")
        options[letter]=text
    m=re.fullmatch(r'(?:\(([A-D])\)|([A-D])[.)])\s+(.+)',v['prediction'].strip().strip('`* '))
    if m:
        k=m[1] or m[2]
        norm=lambda s:' '.join(s.strip().rstrip('.').casefold().split())
        if k in options and norm(m[3])==norm(options[k]):
            return k
    return None


def report_all(task=None):
    report.OUT=OUT
    report.GPUS=TASKS
    report.label_text_echo=echo
    manifest=read(OUT/'manifest.json')
    with (OUT/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for t in [task] if task else TASKS:
            report.report_task(t,manifest)
        report.finalize()


def run(task):
    report.OUT=OUT
    manifest=read(OUT/'manifest.json')
    plan=[i for i in manifest['plan'] if i['task']==task]
    done=sum(report.path(i).exists() for i in plan)
    i={}
    def progress(phase,budget=None,**extra):
        write(OUT/f'progress-{task}.json',dict(phase=phase,budget=budget,completed=done,
            expected=len(plan),physical_gpu=TASKS[task],row_index=i.get('row_index'),pid=os.getpid(),**extra))
    with (OUT/f'{task}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('validating')
            report.verify(manifest)
            assert os.environ['MORE_IG_GPU']==str(TASKS[task])
            progress('loading')
            rt=Runtime()
            rows=rows_for(task)
            assert len(rows)==len(plan)
            write(OUT/f'environment-{task}.json',dict(physical_gpu=TASKS[task],adapter=rt.adapter.metadata,
                cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
            for i in plan:
                dst=report.path(i)
                if dst.exists():
                    continue
                progress('encode')
                write(dst,measure(rt,i,rows[i['row_index']],progress))
                done+=1
                progress('saved')
                print(f'{task} {done}/{len(plan)} row {i["row_index"]}',flush=True)
                if done in {64,256,1024}:
                    report_all(task)
            report_all(task)
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=['plan','run','report']);a.add_argument('--task',choices=tuple(TASKS))
    args=a.parse_args()
    if args.mode=='run':
        run(args.task)
    elif args.mode=='plan':
        setup()
    else:
        report_all(args.task)
