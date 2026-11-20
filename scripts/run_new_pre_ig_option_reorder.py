"""Compare original image and frozen pre-IG mean filling on BLINK and MultihopSpatial."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re

import run_cross_dataset_pre_ig_option_reorder as common
from scripts.report_cross_task_image_shuffle import components

ROOT, RESOURCE = common.ROOT, common.RESOURCE
p, base = common.p, common.base
read, write, sha = common.read, common.write, common.sha
OUT = ROOT/'results/new-datasets-pre-ig-option-reorder-20261120'
GPUS = {'blink':2, 'multihopspatial':3}
KEYS = ('reordered_full','reordered_mean')
DIRS = {'blink':('BLINK','val-*.parquet'),'multihopspatial':('MultihopSpatial','test-*.parquet')}
NAMES = {'blink':'BLINK','multihopspatial':'MultihopSpatial'}


def files(task):
    folder,pat = DIRS[task]
    return sorted((RESOURCE/'datasets'/folder).rglob(pat))


def rows(task,meta=False):
    import pyarrow.parquet as pq
    for f in files(task):
        parquet=pq.ParquetFile(f)
        cols=[k for k in parquet.schema_arrow.names if not meta or not re.fullmatch(r'image(?:_\d+)?',k)]
        for batch in parquet.iter_batches(batch_size=16,columns=cols):
            for r in batch.to_pylist():
                if task=='blink':
                    r['sub_task']=f.parent.name
                yield r


def norm(text):
    return ' '.join(text.strip().rstrip('.').split()).casefold()


def permute(task,r,i):
    if task=='blink':
        prompt=r['prompt']
        matches=list(re.finditer(r'(?m)^\(([A-F])\)[ \t]+([^\n]+)',prompt))
        options=list(r['choices'])
        displayed=[m[2].strip() for m in matches]
        assert [norm(x) for x in displayed]==[norm(x) for x in options],(i,r['sub_task'],displayed,options)
        gold=r['answer'].strip().strip('()').upper()
    else:
        q=r['question']
        section=re.search(r'<choice>(.*?)</choice>',q)
        if section is None and r['id']==3057:
            section=re.search(r'<choice>(.*?)/choice>',q)
        if section is None and r['id']==4445:
            section=re.search(r'((?i:\(a\).*?))\. And provide the bounding box',q)
        assert section,(i,r['id'])
        prompt=section[1]
        matches=list(re.finditer(r'(?i)\(([a-d])\)\s*',prompt))
        displayed=[prompt[m.end():matches[j+1].start() if j+1<len(matches) else len(prompt)].strip().rstrip(',').rstrip()
                   for j,m in enumerate(matches)]
        options=displayed
        a=re.fullmatch(r'\(([a-d])\)\s*(.+)',r['answer'],re.I)
        assert a
        gold=a[1].upper()
        # Preserve the benchmark letter even when the released answer caption
        # differs. Flag these rows for a predeclared sensitivity comparison.
    l='ABCDEF'[:len(options)]
    assert 2<=len(options)<=6 and ''.join(m[1].upper() for m in matches)==l and gold in l
    perm=list(range(len(l)))
    random.Random(f'new-pre-ig-20261120:{task}:{i}').shuffle(perm)
    order=[perm[(perm.index(j)+1)%len(perm)] for j in range(len(l))]
    assert all(j!=k for j,k in enumerate(order))
    new_gold=l[order.index(l.index(gold))]
    moved=[displayed[j] for j in order]
    assert norm(moved[l.index(new_gold)])==norm(displayed[l.index(gold)])
    if task=='blink':
        q=prompt
        for match,value in reversed(list(zip(matches,moved,strict=True))):
            q=q[:match.start(2)]+value+q[match.end(2):]
        assert [norm(m[2]) for m in re.finditer(r'(?m)^\(([A-F])\)[ \t]+([^\n]+)',q)]==list(map(norm,moved))
        out=dict(r,prompt=q,choices=[options[j] for j in order],answer=f'({new_gold})')
    else:
        updated=', '.join(f'({a.lower()}) {o}' for a,o in zip(l,moved,strict=True))
        q=q[:section.start(1)]+updated+q[section.end(1):]
        out=dict(r,question=q,answer=f'({new_gold.lower()}) {moved[l.index(new_gold)]}')
    return out,order,l,gold,moved


def setup():
    prior=read(common.OUT/'manifest.json')
    sources=dict(prior['sources'])
    for name in ('scripts/run_new_pre_ig_option_reorder.py','scripts/launch_new_pre_ig_option_reorder.sh'):
        sources[name]=sha(ROOT/name)
    fileset={k:v for k,v in prior['files'].items() if 'modeling_qwen3' in k}
    for task in GPUS:
        ref=Path(p.REF)/task
        for f in [*files(task), *sorted(ref.glob('utils.py')), *sorted(ref.glob('_default_template_yaml'))]:
            fileset[str(f)]=sha(f)
    plan=[]
    for task in GPUS:
        local=[]
        seen=set()
        for i,r in enumerate(rows(task,meta=True)):
            _,order,letters,gold,moved=permute(task,r,i)
            uid=r['idx'] if task=='blink' else r['id']
            assert uid not in seen,(task,i,uid)
            seen.add(uid)
            label_issue=(task=='multihopspatial' and (uid in (3057,4445) or
                 norm(r['answer'][3:])!=norm(moved[order.index(letters.index(gold))])))
            local.append(dict(task=task,row_index=i,uid=uid,order=order,
                              stratum=common.stratum(task,r),label_issue=label_issue))
        plan.extend(local)
        print(task,len(local),dict(Counter(i['stratum'] for i in local)),flush=True)
    m=dict(sources=sources,files=fileset,plan=plan,model=prior['model'],generation=prior['generation'],physical_gpus=GPUS)
    verify(m)
    target=OUT/'manifest.json'
    if target.exists():
        assert read(target)==m
    else:
        for name in sources:
            f=OUT/'source'/name
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes((ROOT/name).read_bytes())
        write(target,m)


def verify(m):
    for name,digest in m['sources'].items():
        assert sha(ROOT/name)==digest,name
    for name,digest in m['files'].items():
        assert sha(Path(name))==digest,name


def exact_choice(pred,letters,options):
    # For structured Multihop answers this only examines the answer field.
    lines=[line for line in pred.splitlines() if re.match(r'^\s*Answer\s*:',line,re.I)]
    line=re.sub(r'^\s*Answer\s*:\s*','',lines[0],flags=re.I) if len(lines)==1 else pred.strip()
    if len(lines)>1:
        return None
    match=re.fullmatch(r'\(([A-F])\)\s+(.+)|([A-F])[.)]\s+(.+)',line.strip().strip('`* '),re.I)
    if match:
        l=(match[1] or match[3]).upper()
        if l in letters and norm(match[2] or match[4])==norm(options[letters.index(l)]):
            return l
    return None


def grade(task,doc,text,letters,options,order,gold,ended):
    ref=p.module(task)
    raw=p.score(task,doc,text)
    if task=='blink':
        letter,rule=base.explicit_terminal_letter(text)
        benchmark=raw['blink_acc']
        official=benchmark['pred_parsed']
    else:
        # Ignore lines with fields other than Answer. Require one explicit field.
        fields=re.findall(r'(?im)^[ \t]*Answer[ \t]*:[ \t]*(\S[^\n]*)$',text)
        letter,rule=base.explicit_terminal_letter(fields[0]) if len(fields)==1 else (None,'missing_or_ambiguous_field')
        benchmark=raw['mcq_acc']
        official=(ref._extract_choice_letter(ref._parse_mcq_answer(text)) or '').upper()
    l=tuple(letters)
    remap=lambda a: letters[order[letters.index(a)]] if a in l else None
    assert (remap(official)==gold)==benchmark.get('is_correct',benchmark.get('mcq_correct'))
    echo=exact_choice(text,letters,options) if ended and remap(letter) is None else None
    iou=benchmark.get('iou')
    return dict(terminal_letter=letter,terminal_rule=rule,mapped_original_letter=remap(letter),
        terminal_correct=remap(letter)==gold,echo_letter=echo,echo_correct=remap(letter or echo)==gold,
        official_letter=official,official_correct=remap(official)==gold,iou=iou,
        grounded_correct=remap(official)==gold and iou is not None and iou>=.5,
        official_word_prefix=task=='blink' and bool(re.match(r'^\s*\(?[A-Za-z][A-Za-z]',text)))


def measure(rt,item,row,progress):
    task,i=item['task'],item['row_index']
    shuffled,order,letters,gold,options=permute(task,row,i)
    assert item['order']==order
    origspec,newspec=p.sample(task,row),p.sample(task,shuffled)
    assert origspec['content'][-1]['text']!=newspec['content'][-1]['text']
    torch,model=rt.torch,rt.model
    original,new=(base.prepare(rt.adapter,s) for s in (origspec,newspec))
    assert torch.equal(original.pixel_values,new.pixel_values) and torch.equal(original.image_grid_thw,new.image_grid_thw)
    hashes=[]
    for c in origspec['content'][:-1]:
        image=c['image']
        h=hashlib.sha256(str(image.size).encode());h.update(image.tobytes());hashes.append(h.hexdigest())
    if task=='multihopspatial':
        shuffled=dict(shuffled,image=newspec['content'][0]['image'])
    tok=rt.adapter.processor.tokenizer
    t,=tok.encode(gold,add_special_tokens=False)
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    with torch.no_grad():
        enc=model.model.get_image_features(original.pixel_values,original.image_grid_thw,return_dict=True)
        full=tuple(enc.pooler_output)
        sizes=[len(a) for a in full]
        m=model.config.vision_config.spatial_merge_size**2
        assert m==4
        points=tuple(enc.last_hidden_state.split([s*m for s in sizes]))
        aff={k:v for k,v in original.items() if k!='pixel_values'}
        aff['position_ids'],_=model.model.get_rope_index(input_ids=original.input_ids,
            mm_token_type_ids=original.mm_token_type_ids,image_grid_thw=original.image_grid_thw,attention_mask=original.attention_mask)
        feed={k:v for k,v in new.items() if k!='pixel_values'}
        assert int(feed['mm_token_type_ids'].eq(1).sum())==sum(sizes)
    def proj(x):
        return tuple(model.model.visual.merger(torch.cat([a.to(full[0].dtype) for a in x])).split(sizes))
    def scalar(x):
        hs=model.model(**aff,mm_encoder_outputs={'image':rt.payload(pooler_output=proj(x))},
                      use_cache=False,return_dict=True).last_hidden_state[:,-1:,:]
        head=model.lm_head
        return torch.nn.functional.linear(hs,head.weight[t:t+1],
                 None if head.bias is None else head.bias[t:t+1]).float().reshape(())
    assert not any('answer' in k for k in aff)
    progress('gold_ig')
    with common.activation_offload():
        scores,diag=common.integrated_gradients(points,scalar,steps=1)
    kept=[common.top_token_indices(x,50).tolist() for x in scores]
    del aff,original
    results={}
    n=new.input_ids.shape[1]
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(proj(points),full,strict=True))
        changed,audit=common.retain_indices(points,kept)
        for name,feat in zip(KEYS,(full,proj(changed)),strict=True):
            attempts=[]
            for budget in base.BUDGETS:
                progress(name,budget)
                assert n+budget<=model.config.text_config.max_position_embeddings
                model.model.rope_deltas=None
                ids=model.generate(**feed,mm_encoder_outputs={'image':rt.payload(pooler_output=feat)},
                    do_sample=False,use_cache=True,max_new_tokens=budget)[0,n:].tolist()
                ended=bool(ids and ids[-1] in eos)
                assert ended or len(ids)==budget
                text=tok.decode(ids,skip_special_tokens=True).strip()
                attempts.append(dict(generated_token_ids=ids,prediction=text,budget=budget,ended_with_eos=ended))
                if ended:
                    break
            results[name]=dict(prediction=text,attempts=attempts,
                  generation=dict(input_tokens=n,generated_tokens=len(ids),budget=budget,budget_exhausted=not ended),
                  **grade(task,shuffled,text,letters,options,order,gold,ended))
    return dict(**item,gold=gold,image_hashes=hashes,scene_hints=[],retention=audit,diagnostics=diag,
                original_prompt=origspec['content'][-1]['text'],reordered_prompt=newspec['content'][-1]['text'],conditions=results)


def dest(i):
    return OUT/'rows'/i['task']/f'{i["row_index"]:05d}.json'


def report(task,plan):
    rs=[read(dest(i)) for i in plan if dest(i).exists()]
    if not rs:
        return
    fields=['terminal_correct','echo_correct','official_correct']+(['grounded_correct'] if task=='multihopspatial' else [])
    pairs={f:common.paired(rs,KEYS[1],KEYS[0],field=f) for f in fields}
    stats={k:dict(truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rs),
                  unresolved=sum(r['conditions'][k]['mapped_original_letter'] is None for r in rs),
                  prefix_words=sum(r['conditions'][k]['official_word_prefix'] for r in rs),
                  prefix_word_score_without_echo=sum(r['conditions'][k]['official_word_prefix'] and r['conditions'][k]['official_correct'] and not r['conditions'][k]['echo_correct'] for r in rs))
           for k in KEYS}
    if task=='multihopspatial':
        for k in KEYS:
            iou=[r['conditions'][k]['iou'] for r in rs if r['conditions'][k]['official_correct'] and r['conditions'][k]['iou'] is not None]
            stats[k]['avg_iou_on_correct_with_valid_box']=sum(iou)/len(iou) if iou else None
    by={g:[dict(n=len(z),correct={k:sum(r['conditions'][k][f] for r in z) for k in KEYS},field=f) for f in fields]
        for g in sorted({r['stratum'] for r in rs}) for z in [[r for r in rs if r['stratum']==g]]}
    clean=[r for r in rs if not r['label_issue']]
    sensitivity={f:common.paired(clean,KEYS[1],KEYS[0],field=f) for f in fields} if clean and len(clean)!=len(rs) else None
    write(OUT/f'summary-{task}.json',dict(n=len(rs),expected=len(plan),scores=pairs,diagnostics=stats,by_stratum=by,
        label_issue_count=sum(r['label_issue'] for r in rs),without_label_issues=sensitivity))
    if len(rs)==len(plan):
        write(OUT/f'completion-{task}.json',dict(complete=True,n=len(rs)))


def run(task):
    m=read(OUT/'manifest.json')
    plan=[i for i in m['plan'] if i['task']==task]
    done=sum(dest(i).exists() for i in plan)
    item={}
    def progress(phase,budget=None,**kw):
        write(OUT/f'progress-{task}.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),
           row_index=item.get('row_index'),task=task,physical_gpu=GPUS[task],pid=os.getpid(),**kw))
    with (OUT/f'worker-{task}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            verify(m)
            progress('loading')
            rt=common.Runtime()
            write(OUT/f'environment-{task}.json',rt.adapter.metadata)
            for item,row in zip(plan,rows(task),strict=True):
                assert (row['idx'] if task=='blink' else row['id'])==item['uid']
                if dest(item).exists():
                    continue
                progress('encoding')
                write(dest(item),measure(rt,item,row,progress))
                done+=1
                progress('saved')
                print(f'{task} {done}/{len(plan)} row {item["row_index"]}',flush=True)
                if done in (3,16,64,256) or done%512==0:
                    report(task,plan)
            report(task,plan)
            progress('done')
        except Exception as e:
            progress('failed',error=repr(e))
            raise


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('plan','run','report'))
    a.add_argument('--task',choices=GPUS)
    x=a.parse_args()
    if x.mode=='plan':
        setup()
    elif x.mode=='run':
        run(x.task)
    else:
        m=read(OUT/'manifest.json')
        for t in ([x.task] if x.task else GPUS):
            report(t,[i for i in m['plan'] if i['task']==t])
