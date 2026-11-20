"""Paired SpinBench open answering with the original-order one-step Gold-IG mask."""
import argparse
from collections import Counter
import fcntl
import hashlib
import os
from pathlib import Path
import random
import re

import run_full_pre_ig_option_reorder as parent
from evaluation.option_permutation import layout
from evaluation.entropy_ig_retention import retain_indices
from scripts.report_full_preprojector_gold_ig_recovery import paired

ROOT,RESOURCE=parent.ROOT,parent.RESOURCE
OUT=ROOT/'results/spinbench-no-options-pre-ig-20261120'
DATA=RESOURCE/'datasets/SpinBench/test.jsonl'
read,write,sha=parent.read,parent.write,parent.sha
KEYS=('open_full','open_mean')
FORMAT='Answer with a short word or phrase that directly answers the question.'


def open_question(row):
    text=re.sub(r'Only answer[^\n]*','',row['problem'],flags=re.I)
    a,b=list(re.finditer(r'\b([AB])[.:][ \t]*',text))
    assert [a[1],b[1]]==['A','B']
    end=text.find('\n',b.end())
    if end<0:
        end=len(text)
    options=[text[a.end():b.start()].strip().rstrip(',').strip(),text[b.end():end].strip()]
    assert all(options) and options[0]!=options[1]
    stem=text[:a.start()].rstrip()
    replacements={
        'From your viewpoint as the observer, the person turned to the':'From your viewpoint as the observer, which way did the person turn?',
        'The person turned their head to their own':'From the person’s own perspective, which way did they turn their head?',
        "Looking at the person from the camera's position, they turned to the":"Looking at the person from the camera's position, which way did they turn?",
    }
    last=stem.split('\n')[-1]
    if last in replacements:
        stem=stem[:-len(last)]+replacements[last]
    # Remove inline direction alternatives while preserving the reference object and perspective.
    stem=re.sub(r'\bis (.+?) (?:on the left or right of|to the left or right of) (.+?)\?',
                r'where is \1 relative to \2?',stem,flags=re.I)
    stem=re.sub(r'\bwhere is\b',lambda m:'Where is' if not stem[:m.start()].strip() or stem[:m.start()].rstrip().endswith('<image>') else 'where is',stem,flags=re.I)
    tail=text[end:].strip()
    question=stem+('\n'+tail if tail else '')+'\n'+FORMAT
    assert question.count('<image>')==len(row['images']) and not re.search(r'\b[AB][.:]\s',question)
    assert '?' in stem, repr(stem)
    return question,options


def norm(s):
    s=s.casefold().strip().replace('’',"'").replace('-',' ')
    s=re.sub(r"(?<!\w)('s|s')\b",'',s)
    s=re.sub(r'[^\w\s]',' ',s)
    s=' '.join(s.split())
    s=re.sub(r'\b(?:counter|anti) clockwise\b|\banticlockwise\b','counterclockwise',s)
    s=re.sub(r'^the\s+','',s)
    return s


DIRECTIONS={
    'left':('left','to the left','on the left','leftward','leftwards','left side'),
    'right':('right','to the right','on the right','rightward','rightwards','right side'),
    'clockwise':('clockwise','clockwise direction'),
    'counterclockwise':('counterclockwise','counterclockwise direction'),
    'front':('front','forward','forwards','toward the viewer','towards the viewer','toward the camera','towards the camera'),
    'back':('back','backward','backwards','away from the viewer','away from the camera'),
    'in front of':('in front of','in front','front'),
    'behind':('behind','in the back','in back'),
}


def parse(text,options,exhausted):
    if exhausted:
        return None,'truncated'
    s=norm(text)
    s=re.sub(r'^(?:final answer|answer)(?: is)?\s+','',s)
    if len(s)==1 and s in 'ab':
        return None,'letter_only'
    normalized=[norm(x) for x in options]
    forms=[{x,*DIRECTIONS.get(x,())} for x in normalized]
    hits=[i for i,pos in enumerate(forms) if s in pos]
    if len(hits)==1:
        return hits[0],'exact_or_predefined_alias'
    return None,'needs_review'


def setup():
    h=read(parent.OUT/'manifest.json')
    history=read(parent.HISTORY/'manifest.json')
    sources=dict(h['sources'])
    for path in ('scripts/run_spinbench_no_options_pre_ig.py','scripts/launch_spinbench_no_options_pre_ig.sh',
                 'scripts/report_full_preprojector_gold_ig_recovery.py','scripts/report_cross_task_image_shuffle.py'):
        sources[path]=sha(ROOT/path)
    assert sha(DATA)==h['dataset_sha256']
    model=Path(history['modeling_source'])
    assert sha(model)==history['modeling_source_sha256']
    from evaluation import protocols
    protocols.ROOT=RESOURCE
    rows=protocols.load_rows('spinbench')
    plan=[]
    excluded=Counter()
    for i,row in enumerate(rows):
        kind,_=layout(row)
        if kind!='text':
            excluded[kind]+=1
            continue
        prompt,opts=open_question(row)
        path=parent.OUT/'rows'/f'{i:05d}.json'
        saved=read(path)
        assert saved['original_prompt']==row['problem'] and saved['images']==row['images'] and saved['gold']==row['answer']
        assert saved['kept_indices'] and len(saved['kept_indices'])==len(row['images'])
        plan.append(dict(row_index=i,task=saved['task'],open_prompt=prompt,options=opts,
                         history=str(path),history_sha256=sha(path)))
    random.Random('spinbench-open-pre-ig-20261120').shuffle(plan)
    assert len(plan)+sum(excluded.values())==len(rows)==2739
    manifest=dict(plan=plan,excluded_image_candidates=dict(excluded),physical_gpu=2,sources=sources,
                  files={str(DATA):sha(DATA),str(model):sha(model),str(parent.OUT/'manifest.json'):sha(parent.OUT/'manifest.json')},
                  model=h['model'],generation=h['generation'],
                  method='Remove text alternatives; keep original view order and wording/perspective; use original-prompt one-step pre-projector Gold-IG mask.')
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
    print(f"Planned {len(plan)} SpinBench open question pairs; excluded image-choice layouts {dict(excluded)}",flush=True)


def verify(manifest):
    for root,files in ((ROOT,manifest['sources']),(Path('/'),manifest['files'])):
        for name,digest in files.items():
            assert sha(root/name)==digest,name


def dest(item):
    return OUT/'rows'/f'{item["row_index"]:05d}.json'


def measure(rt,item,history,progress,smoke):
    i=item['row_index']
    row=rt.rows[i]
    path=Path(item['history'])
    assert sha(path)==item['history_sha256']
    saved=read(path)
    assert list(open_question(row))==[item['open_prompt'],item['options']]
    assert saved['gold']==row['answer']
    torch,model=rt.torch,rt.model
    pre,_,_,attr,_,_,_,_=rt.encode(i,history)
    old=parent.pilot.prepare(rt.adapter,rt.p.sample('spinbench',row))
    spec=dict(row,problem=item['open_prompt'],image_order=list(range(len(row['images']))))
    siz=attr['post_tokens_per_image']
    gold=ord(saved['gold'])-65
    with torch.no_grad():
        changed,audit=retain_indices(pre,saved['kept_indices'])
        assert audit==saved['conditions']['original_mean']['retention']
        merger=model.model.visual.merger
        result={}
        for key,points in zip(KEYS,(pre,changed)):
            projected=merger(torch.cat(points)).split(siz)
            result[key]=c=parent.shuffled_generate(rt,spec,old,projected,progress,key)
            idx,rule=parse(c['prediction'],item['options'],c['generation']['budget_exhausted'])
            c.update(scoring=rule,answer_index=idx,strict_correct=idx==gold if idx is not None else False)
        if smoke:
            prefilled=parent.pilot.prepare(rt.adapter,rt.p.sample('spinbench',spec))
            feed_length=prefilled.input_ids.shape[1]
            max_new=result['open_full']['attempts'][0]['budget']
            model.model.rope_deltas=None
            tokens=model.generate(**prefilled,do_sample=False,use_cache=True,max_new_tokens=max_new)[0,feed_length:].tolist()
            assert tokens==result['open_full']['attempts'][0]['generated_token_ids'],'Native and cached open full diverged'
    h=hashlib.sha256
    return dict(row_index=i,task=item['task'],image_hashes=[h(x.encode()).hexdigest() for x in row['images']],
                scene_hints=[],gold_answer=item['options'][gold],open_prompt=item['open_prompt'],
                history_sha256=item['history_sha256'],options_hidden_from_model=item['options'],retention=audit,
                conditions=result,native_cached_check=smoke)


def summarize(plan):
    rows=[read(dest(i)) for i in plan if dest(i).exists()]
    if not rows:
        return
    def brief(items):
        by={k:Counter(r['conditions'][k]['scoring'] for r in items) for k in KEYS}
        known=[r for r in items if all(r['conditions'][k]['answer_index'] is not None for k in KEYS)]
        diff=paired(items,'open_mean','open_full',field='strict_correct')
        lower=upper=0
        for r in items:
            a,b=[r['conditions'][k] for k in KEYS]
            lower+=int(b['strict_correct'])-int(a['strict_correct'] or a['answer_index'] is None)
            upper+=int(b['strict_correct'] or b['answer_index'] is None)-int(a['strict_correct'])
        return dict(n=len(items),scoring=by,conservative_pair=diff,paired_known=len(known),
                    gain_bounds_with_all_unresolved_pp=[100*lower/len(items),100*upper/len(items)])
    stats=brief(rows)
    write(OUT/'summary.json',dict(expected=len(plan),**stats,by_task={
        t:brief([r for r in rows if r['task']==t]) for t in sorted({r['task'] for r in rows})}))
    # Stable opaque IDs and mixed condition order for an independent review.
    review=[]
    key=[]
    for r in rows:
        for k in KEYS:
            c=r['conditions'][k]
            if c['scoring']!='needs_review':
                continue
            rid=hashlib.sha256(f"spinbench-open-review:{r['row_index']}:{k}".encode()).hexdigest()[:20]
            review.append(dict(id=rid,prompt=r['open_prompt'],reference=r['gold_answer'],prediction=c['prediction']))
            key.append(dict(id=rid,row_index=r['row_index'],condition=k))
    write(OUT/'review-blinded.json',sorted(review,key=lambda r:r['id']))
    write(OUT/'review-key.json',sorted(key,key=lambda r:r['id']))
    if len(rows)==len(plan):
        write(OUT/'completion.json',dict(inference_complete=True,rows=len(rows),needs_review=len(review)))


def run():
    manifest=read(OUT/'manifest.json');plan=manifest['plan']
    done=sum(dest(i).exists() for i in plan)
    item={}
    def progress(phase,budget=None,**kw):
        write(OUT/'progress.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),physical_gpu=2,
                                      row_index=item.get('row_index'),pid=os.getpid(),**kw))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            verify(manifest)
            history=read(parent.HISTORY/'manifest.json')
            rt=parent.Runtime()
            write(OUT/'environment.json',rt.adapter.metadata)
            for j,item in enumerate(plan):
                if dest(item).exists():
                    continue
                progress('encoding')
                write(dest(item),measure(rt,item,history,progress,j<2))
                done+=1
                progress('saved')
                print(f'{done}/{len(plan)} SpinBench row {item["row_index"]}',flush=True)
                if done in {2,16,64,256} or done%256==0:
                    summarize(plan)
            summarize(plan)
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('plan','run','report'))
    mode=ap.parse_args().mode
    if mode=='plan':
        setup()
    elif mode=='run':
        run()
    else:
        summarize(read(OUT/'manifest.json')['plan'])
