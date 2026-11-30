"""Full paired CV-Bench and EmbSpatial validation of the SpinBench pruning rule."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import run_full_cross_dataset_pre_ig_option_reorder as history
from run_spinbench_pre_ig_prune import groups_for_mask
from audit_cross_dataset_pre_ig_option_reorder import label_text_echo, norm
from scripts.report_cross_task_image_shuffle import components

base = history.sampled
ROOT = base.ROOT
OUT = ROOT/'results/full-cross-dataset-pre-ig-prune-20261120'
TASKS = {'cv_bench': 2, 'embspatial': 3}
FULL, MEAN, MATCH, PRUNE = 'reordered_full','reordered_mean','reordered_group_mean','reordered_prune'
CONDS = (FULL, MEAN, MATCH, PRUNE)
FIELDS = ('terminal_correct','echo_correct','official_correct')
read, write, sha = history.read, history.write, history.sha


def dest(item):
    return OUT/'rows'/item['task']/f'{item["row_index"]:05d}.json'


def setup():
    mp = history.OUT/'manifest.json'
    old = read(mp)
    assert read(history.OUT/'completion.json')['complete']
    sources = dict(old['sources'])
    for name in ('run_cross_dataset_pre_ig_prune.py','launch_cross_dataset_pre_ig_prune.sh',
                 'run_spinbench_pre_ig_prune.py','run_spinbench_reordered_gold_ig_v2.py',
                 'run_full_pre_ig_option_reorder.py'):
        name = 'scripts/'+name
        sources[name] = sha(ROOT/name)
    files = {**old['files'],str(mp):sha(mp)}
    ref = base.RESOURCE/'evaluation/reference/lmms'
    for task in TASKS:
        for f in sorted((ref/task).glob('*')):
            if f.is_file():
                files[str(f)] = sha(f)
    plan = []
    for task in TASKS:
        local = [i for i in old['plan'] if i['task']==task]
        assert len(local)==old['full_dataset_sizes'][task]
        pilots = [next(i for i in local if i['stratum']==s) for s in sorted({i['stratum'] for i in local})]
        for i in pilots + [i for i in local if i not in pilots]:
            plan.append(dict(**i, reference_sha256=sha(history.path(i)), smoke=i in pilots))
    manifest = dict(plan=plan, sources=sources, files=files, physical_gpus=TASKS,
                    generation=old['generation'],model=old['model'],conditions=CONDS,
                    group_rule='Same as SpinBench: maximize overlap with frozen ranked patch mask; keep half the original merger groups.',
                    matched_control='Keep exactly the pruned groups unchanged; substitute the original per-image mean for each patch of other groups.',
                    scoring='Strict terminal, strict plus matching option echo, and vendored reference parser. CV-Bench logs micro and reference source-weighted results.')
    history.verify(manifest)
    target = OUT/'manifest.json'
    if target.exists():
        assert read(target)==manifest
    else:
        for name in sources:
            f = OUT/'source'/name
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes((ROOT/name).read_bytes())
        write(target,manifest)


def score_output(task,row,prompt,order,options,gold,c):
    letters='ABCDEF'[:len(order)]
    terminal,rule=base.base.explicit_terminal_letter(c['prediction'])
    slot = letters.index(terminal) if terminal in tuple(letters) else None
    mapped=letters[order[slot]] if slot is not None else None
    expected = dict(terminal_letter=terminal, terminal_rule=rule,mapped_original_letter=mapped,
                    terminal_correct=mapped==gold)
    if 'terminal_correct' in c:
        assert all(c[k]==v for k,v in expected.items())
    echo=label_text_echo({**c,**expected},prompt,task,letters)
    # Independently match against the actual shuffled dataset options.
    match=re.fullmatch(r'\(([A-F])\)\s+(.+)' if task=='cv_bench' else r'([A-F])\)\s+(.+)',
                       c['prediction'].strip().strip('`* '))
    independent=(match[1] if slot is None and not c['generation']['budget_exhausted'] and match
                 and match[1] in letters and norm(match[2])==norm(options[letters.index(match[1])]) else None)
    assert echo==independent
    new_slot=order.index(letters.index(gold))
    shifted=dict(row,answer=f'({letters[new_slot]})' if task=='cv_bench' else new_slot)
    official=base.p.score(task,shifted,c['prediction'])[f'{task}_acc']['is_correct']
    prefix=base.p.module(task)._extract_answer_letter(c['prediction'])
    assert official==(prefix==letters[new_slot])
    return dict(c,**expected,echo_letter=echo,echo_correct=mapped==gold or
                (echo is not None and letters[order[letters.index(echo)]]==gold),
                official_letter=prefix, official_correct=official,
                official_word_prefix=bool(re.match(r'^\s*\(?[A-Za-z][A-Za-z]',c['prediction'])))


def measure(rt,item,row,progress):
    assert sha(history.path(item))==item['reference_sha256']
    h=read(history.path(item))
    task,i=item['task'],item['row_index']
    shuffled,order,letters=base.permute(task,row,i)
    s0,s1=base.p.sample(task,row),base.p.sample(task,shuffled)
    gold=row['answer'].strip('()') if task=='cv_bench' else chr(65+row['answer'])
    assert (h['gold'],h['new_to_original'],h['original_prompt'],h['reordered_prompt'])==(gold,order,s0['content'][-1]['text'],s1['content'][-1]['text'])
    assert order==item['new_to_original']
    opt='choices' if task=='cv_bench' else 'answer_options'
    options=shuffled[opt]
    # Validate the indexed ground truth by value, independent of the direction used by the scorer.
    assert options.index(row[opt][letters.index(gold)])==order.index(letters.index(gold))
    image=s1['content'][0]['image']
    digest=hashlib.sha256(str(image.size).encode())
    digest.update(image.tobytes())
    assert [digest.hexdigest()]==h['image_hashes']
    torch,model=rt.torch,rt.model
    batch=base.base.prepare(rt.adapter,s1)
    ids,attn=batch.input_ids,batch.attention_mask
    n=ids.shape[-1]
    assert ids.shape[0]==1 and bool(attn.all())
    assert all(h['conditions'][k]['generation']['input_tokens']==n for k in (FULL,MEAN))
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    tok=rt.adapter.processor.tokenizer
    with torch.no_grad():
        m=model.config.vision_config.spatial_merge_size**2
        raw=int(batch.image_grid_thw.prod().item())
        assert m==4 and len(batch.image_grid_thw)==len(h['retention'])==1 and raw%m==0
        size=raw//m
        chosen=groups_for_mask(size,m,h['retention'][0]['kept_indices'])
        visual=batch.mm_token_type_ids[0].eq(1).nonzero().flatten()
        assert len(visual)==size and torch.equal(visual,ids[0].eq(model.config.image_token_id).nonzero().flatten())
        rope,delta=model.model.get_rope_index(input_ids=ids,mm_token_type_ids=batch.mm_token_type_ids,
                                             image_grid_thw=batch.image_grid_thw,attention_mask=attn)
        assert bool((rope[..., -1]+1==n+delta).all())
        merger=model.model.visual.merger
        captured=[]
        def capture(x):
            captured.append(x)
            return merger.linear_fc2.weight.new_empty((size,merger.linear_fc2.out_features))
        with patch.object(merger,'forward',capture):
            model.model.get_image_features(batch.pixel_values,batch.image_grid_thw,return_dict=True)
        assert len(captured)==1 and len(captured[0])==raw
        x=captured[0]
        idx=torch.tensor(chosen,dtype=torch.long,device=x.device)
        patch_groups=x.reshape(size,m,-1)
        kept=patch_groups.index_select(0,idx)
        mean=x.float().mean(0).to(x.dtype)
        filled=mean.expand_as(patch_groups).clone()
        filled.index_copy_(0,idx,kept)
        cut=torch.ones(n,dtype=torch.bool,device=ids.device)
        cut[visual]=False
        cut[visual.index_select(0,idx)]=True
        assert int(cut.sum())==n-size+len(chosen) and bool(cut[-1])

        def generate(name,feats,keep):
            pts=merger(feats)
            short=ids[:,keep]
            reduced=short.shape[1]
            assert int(short.eq(model.config.image_token_id).sum())==len(pts)
            pos=torch.cat([torch.arange(reduced,device=ids.device).view(1,1,-1),rope[:,:,keep]],0)
            attempts=[]
            for budget in base.base.BUDGETS:
                progress(name,budget)
                assert n+budget<=model.config.text_config.max_position_embeddings
                model.model.rope_deltas=None
                tokens=model.generate(input_ids=short,attention_mask=attn[:,keep],position_ids=pos,
                    mm_encoder_outputs={'image':rt.payload(pooler_output=(pts,))},max_new_tokens=budget,
                    do_sample=False,use_cache=True)[0,reduced:].tolist()
                ended=bool(tokens and tokens[-1] in eos)
                pred=tok.decode(tokens,skip_special_tokens=True).strip()
                attempts.append(dict(prediction=pred,generated_token_ids=tokens,budget=budget,
                                     ended_with_eos=ended,budget_exhausted=not ended))
                if ended:
                    break
            return dict(prediction=pred,attempts=attempts,generation=dict(input_tokens=reduced,
                generated_tokens=len(tokens),budget=budget,budget_exhausted=not ended))

        all_slots=torch.ones_like(cut)
        if item['smoke']:
            replay=generate('keep_100_replay',x,all_slots)
            assert replay=={k:h['conditions'][FULL][k] for k in replay},(task,i,'full replay mismatch')
            changed,audit=base.retain_indices((x,),[h['retention'][0]['kept_indices']])
            assert audit==h['retention']
            replay=generate('patch_mean_replay',changed[0],all_slots)
            assert replay=={k:h['conditions'][MEAN][k] for k in replay},(task,i,'patch mean replay mismatch')
        cond={FULL:h['conditions'][FULL],MEAN:h['conditions'][MEAN],
              PRUNE:generate(PRUNE,kept.flatten(0,1),cut),
              MATCH:generate(MATCH,filled.flatten(0,1),all_slots)}
    for k,v in cond.items():
        for a,b in zip(v['attempts'],base.base.BUDGETS):
            assert a['budget']==b
            assert a['prediction']==tok.decode(a['generated_token_ids'],skip_special_tokens=True).strip()
            assert a['ended_with_eos']==bool(a['generated_token_ids'] and a['generated_token_ids'][-1] in eos)
            assert a['budget_exhausted'] != a['ended_with_eos']
            assert len(a['generated_token_ids'])<=b
        assert v['prediction']==v['attempts'][-1]['prediction']
        assert v['generation']['budget_exhausted']==v['attempts'][-1]['budget_exhausted']
        cond[k]=score_output(task,row,h['reordered_prompt'],order,options,gold,v)
    return dict(task=task,row_index=i,stratum=item['stratum'],source=row.get('source',row.get('data_source')),
                gold=gold,new_to_original=order,image_hashes=h['image_hashes'],scene_hints=h['scene_hints'],
                reference_sha256=item['reference_sha256'],smoke=item['smoke'],original_groups=size,kept_groups=chosen,
                conditions=cond)


def weighted(rows,field):
    import numpy as np
    weights={'ADE20K':.25,'COCO':.25,'Omni3D':.5}
    labels=np.array(components(rows))
    _,idx=np.unique(labels,return_inverse=True)
    n=int(idx.max())+1
    src=np.array([r['source'] for r in rows])
    if not all(s in src for s in weights):
        return None
    vals=np.array([[r['conditions'][k][field] for k in CONDS] for r in rows],dtype=float)
    draws=np.random.default_rng(20261120).integers(0,n,(2000,n)) if n>1 else None
    stats=np.zeros(len(CONDS))
    boot=np.zeros((2000,len(CONDS))) if draws is not None else None
    valid=np.ones(2000,dtype=bool)
    for s,w in weights.items():
        keep=src==s
        stats+=w*vals[keep].mean(0)
        if draws is not None:
            ns=np.bincount(idx[keep],minlength=n)[draws].sum(1)
            valid &= ns>0
            for j in range(len(CONDS)):
                sums=np.bincount(idx[keep],weights=vals[keep,j],minlength=n)[draws].sum(1)
                boot[:,j]+=w*sums/np.maximum(ns,1)
    comparisons={}
    for a,b in ((PRUNE,FULL),(PRUNE,MEAN),(PRUNE,MATCH),(MATCH,FULL),(MEAN,FULL)):
        j,k=CONDS.index(a),CONDS.index(b)
        comparisons[f'{a}_vs_{b}']=dict(gain_pp=100*float(stats[j]-stats[k]),
            ci95_pp=np.quantile(100*(boot[valid,j]-boot[valid,k]),[.025,.975]).tolist()
            if draws is not None and valid.any() else None)
    return dict(accuracy=dict(zip(CONDS,stats.tolist())),comparisons=comparisons)


def report(task,manifest):
    plan=[i for i in manifest['plan'] if i['task']==task]
    rows=[read(dest(i)) for i in plan if dest(i).exists()]
    if not rows:
        return
    pairs=((PRUNE,FULL),(PRUNE,MEAN),(PRUNE,MATCH),(MATCH,FULL),(MEAN,FULL))
    out=dict(n=len(rows),expected=len(plan),smoke_passed=sum(r['smoke'] for r in rows),
             source_sizes=dict(Counter(r['source'] for r in rows)),
             visual_retention=sum(len(r['kept_groups']) for r in rows)/sum(r['original_groups'] for r in rows),
             input_tokens={k:sum(r['conditions'][k]['generation']['input_tokens'] for r in rows)/len(rows) for k in CONDS},
             truncation={k:sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows) for k in CONDS},
             no_terminal={k:sum(r['conditions'][k]['mapped_original_letter'] is None for r in rows) for k in CONDS},
             official_word_prefix={k:sum(r['conditions'][k]['official_word_prefix'] for r in rows) for k in CONDS},
             micro={f:[base.paired(rows,a,b,field=f) for a,b in pairs] for f in FIELDS},
             subtask={s:{k:sum(r['conditions'][k]['terminal_correct'] for r in rows if r['stratum']==s)/
                 sum(r['stratum']==s for r in rows) for k in CONDS} for s in sorted({r['stratum'] for r in rows})})
    if task=='cv_bench':
        out['source_weighted']={f:weighted(rows,f) for f in FIELDS}
    write(OUT/f'summary-{task}.json',out)


def run(task):
    m=read(OUT/'manifest.json')
    plan=[i for i in m['plan'] if i['task']==task]
    done=sum(dest(i).exists() for i in plan)
    item={}
    def progress(phase,budget=None,**kw):
        write(OUT/f'progress-{task}.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),
            row_index=item.get('row_index'),task=task,physical_gpu=TASKS[task],pid=os.getpid(),**kw))
    with (OUT/f'worker-{task}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            history.verify(m)
            progress('loading')
            rt=base.Runtime()
            assert json.loads(json.dumps(rt.adapter.metadata))==read(history.OUT/f'environment-{task}.json')['adapter']
            write(OUT/f'environment-{task}.json',rt.adapter.metadata)
            rows=base.p.load_rows(task)
            assert len(rows)==len(plan)
            for item in plan:
                if dest(item).exists():
                    continue
                progress('encoding')
                write(dest(item),measure(rt,item,rows[item['row_index']],progress))
                done+=1
                progress('saved')
                print(f'{task} {done}/{len(plan)} row {item["row_index"]}',flush=True)
                if done in {4,6,16,64,256} or done%512==0:
                    report(task,m)
            report(task,m)
            progress('done')
        except Exception as e:
            progress('failed',error=repr(e))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','run','report'))
    p.add_argument('--task',choices=TASKS)
    args=p.parse_args()
    if args.mode=='plan':
        setup()
    elif args.mode=='run':
        run(args.task)
    else:
        report(args.task,read(OUT/'manifest.json'))
