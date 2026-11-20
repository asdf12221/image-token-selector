"""Test frozen original-order one-step pre-projector Gold-IG on two local benchmarks."""
import argparse
import collections
import fcntl
import hashlib
import os
from pathlib import Path
import random
import re

import run_pre_ig_option_reorder as base
from evaluation import protocols as p
from evaluation.entropy_ig_retention import retain_indices
from evaluation.image_shuffle_tasks import scene_hints, stratum
from evaluation.visual_ig import activation_offload, integrated_gradients, top_token_indices
from scripts.run_pre_ig_speed import Runtime
from scripts.report_full_preprojector_gold_ig_recovery import paired

ROOT, RESOURCE = base.ROOT, base.RESOURCE
OUT = ROOT/'results/cross-dataset-pre-ig-option-reorder-20261120'
TASKS = ('cv_bench','embspatial')
KEYS = ('original_full','original_mean','reordered_full','reordered_mean')
N = 256
read, write, sha = base.read, base.write_json, base.sha
p.ROOT = RESOURCE


def permute(task,row,i):
    options = row['choices'] if task=='cv_bench' else row['answer_options']
    assert len(options)==len(set(options)) and 2<=len(options)<=6
    letters = 'ABCDEF'[:len(options)]
    cycle = list(range(len(options)))
    random.Random(f'cross-dataset-reorder-20261120:{task}:{i}').shuffle(cycle)
    order = [cycle[(cycle.index(j)+1)%len(cycle)] for j in range(len(cycle))]
    assert sorted(order)==list(range(len(options))) and all(j!=k for j,k in enumerate(order))
    new = [options[j] for j in order]
    if task=='cv_bench':
        tail = '\n'.join(f'({k}) {v}' for k,v in zip(letters,options))
        assert row['prompt'].endswith('\n'+tail)
        return dict(row,choices=new,prompt=row['prompt'][:-len(tail)]+'\n'.join(f'({k}) {v}' for k,v in zip(letters,new))),order,letters
    return dict(row,answer_options=new),order,letters


def select(task,rows):
    groups = collections.defaultdict(list)
    for i,row in enumerate(rows):
        groups[stratum(task,row)].append(i)
    # Proportional allocation by largest remainder, independent of gold and predictions.
    counts = {k:len(v)*N//len(rows) for k,v in groups.items()}
    leftover = N-sum(counts.values())
    for k in sorted(groups,key=lambda k:(-(len(groups[k])*N%len(rows)),k))[:leftover]:
        counts[k] += 1
    assert set(counts.values()) and min(counts.values())>0
    rng = random.Random('cross-dataset-sampling-20261120:'+task)
    ids = [i for k in sorted(groups) for i in rng.sample(groups[k],counts[k])]
    rng.shuffle(ids)
    return ids,counts


def setup():
    files = [RESOURCE/'datasets/CV-Bench'/f'test_{k}.parquet' for k in ('2d','3d')]
    files.append(RESOURCE/'datasets/EmbSpatial-Bench/embspatial_bench.json')
    files += [RESOURCE/'evaluation/reference/lmms'/k/'utils.py' for k in TASKS]
    sources = [Path(__file__), ROOT/'scripts/launch_cross_dataset_pre_ig_option_reorder.sh']
    sources += [ROOT/f for f in ('scripts/run_pre_ig_speed.py','scripts/run_pre_ig_option_reorder.py',
        'scripts/run_visual_ig_ablation.py','scripts/audit_cross_task_image_shuffle.py',
        'scripts/report_full_preprojector_gold_ig_recovery.py','scripts/report_cross_task_image_shuffle.py',
        'evaluation/protocols.py','evaluation/models.py','evaluation/image_shuffle_tasks.py',
        'evaluation/entropy_ig_retention.py','evaluation/visual_ig.py')]
    rows, plans, counts, inventory = {}, {}, {}, {}
    for task in TASKS:
        rows[task] = p.load_rows(task)
        inventory[task] = len(rows[task])
        ids,counts[task] = select(task,rows[task])
        plans[task] = []
        for i in ids:
            row=rows[task][i]
            spec,order,letters=permute(task,row,i)
            gold=row['answer'].strip('()') if task=='cv_bench' else chr(65+row['answer'])
            assert gold in letters
            a,b=p.sample(task,row),p.sample(task,spec)
            assert a['content'][-1]['text']!=b['content'][-1]['text']
            plans[task].append(dict(task=task,row_index=i,stratum=stratum(task,row),new_to_original=order))
        print(task,inventory[task],counts[task],flush=True)
    order=[j for pair in zip(*(plans[k] for k in TASKS)) for j in pair]
    hist=read(base.HISTORY/'manifest.json')
    modeled=Path(hist['modeling_source'])
    assert sha(modeled)==hist['modeling_source_sha256']
    manifest=dict(plan=order,full_dataset_sizes=inventory,strata=counts,generation=hist['generation'],
        model=hist['model'], files={str(f):sha(f) for f in [*files,modeled]},
        sources={str(f.resolve().relative_to(ROOT)):sha(f) for f in sources})
    dest=OUT/'manifest.json'
    if dest.exists():
        assert read(dest)==manifest
    else:
        for filename in manifest['sources']:
            snap=OUT/'source'/filename
            snap.parent.mkdir(parents=True,exist_ok=True)
            snap.write_bytes((ROOT/filename).read_bytes())
        write(dest,manifest)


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
    gold=row['answer'].strip('()') if task=='cv_bench' else chr(65+row['answer'])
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


def path(item):
    return OUT/'rows'/item['task']/f'{item["row_index"]:05d}.json'


def report():
    import numpy as np
    from scripts.report_cross_task_image_shuffle import components
    manifest=read(OUT/'manifest.json')
    result={}
    for task in TASKS:
        rows=[read(path(i)) for i in manifest['plan'] if i['task']==task and path(i).exists()]
        if not rows:
            continue
        comparisons=[paired(rows,method,ref) for method,ref in [(KEYS[1],KEYS[0]),(KEYS[3],KEYS[2]),(KEYS[2],KEYS[0])]]
        v=np.array([[int(r['conditions'][k]['terminal_correct']) for k in KEYS] for r in rows])
        d=v[:,3]-v[:,2]-v[:,1]+v[:,0]
        clusters=np.array(components(rows)); grp=np.unique(clusters)
        sums=np.array([d[clusters==g].sum() for g in grp]); sizes=np.array([(clusters==g).sum() for g in grp])
        b=np.random.default_rng(20261120).integers(0,len(grp),(2000,len(grp)))
        ci=np.quantile(100*sums[b].sum(1)/sizes[b].sum(1),[.025,.975]).tolist() if len(grp)>1 else None
        result[task]=dict(n=len(rows),expected=N, comparisons=comparisons, gain_change_pp=float(100*d.mean()), gain_change_ci95_pp=ci,
           conditions={k:dict(correct=int(v[:,j].sum()),accuracy=float(v[:,j].mean()),
                truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows),
                no_terminal=sum(r['conditions'][k]['mapped_original_letter'] is None for r in rows)) for j,k in enumerate(KEYS)})
    write(OUT/'summary.json',result)
    if len(result)==len(TASKS) and all(v['n']==N for v in result.values()):
        lines=['# Frozen one-step Gold-IG after option reorder','',
               'Stratified samples of 256 questions per dataset. Candidate order is selected without answers.','',
               '| Dataset | Original full | Original mean | Original gain | Reordered full | Reordered mean | Reordered gain (95% paired interval) |','|---|---:|---:|---:|---:|---:|---:|']
        for k,x in result.items():
            u=[x['conditions'][c]['accuracy']*100 for c in KEYS]; a,b,_=x['comparisons']; lo,hi=b['ci95_pp']
            lines.append(f"| {k} | {u[0]:.2f}% | {u[1]:.2f}% | {a['gain_pp']:+.2f} pp | {u[2]:.2f}% | {u[3]:.2f}% | {b['gain_pp']:+.2f} pp [{lo:.2f}, {hi:.2f}] |")
        (OUT/'report.md').write_text('\n'.join(lines)+'\n')
        write(OUT/'completion.json',dict(complete=True,rows=sum(v['n'] for v in result.values())))


def run(task_filter,gpu):
    manifest=read(OUT/'manifest.json')
    for s,d in manifest['sources'].items():
        assert sha(ROOT/s)==d,s
    for s,d in manifest['files'].items():
        assert sha(Path(s))==d,s
    plan=[i for i in manifest['plan'] if i['task']==task_filter]
    done=collections.Counter(i['task'] for i in plan if path(i).exists())
    item={}
    def progress(phase,budget=None,**extra):
        write(OUT/f'progress-{task_filter}.json',dict(phase=phase,budget=budget,completed=int(done[task_filter]),expected=N,physical_gpu=gpu,
                                       task=item.get('task'),row_index=item.get('row_index'),pid=os.getpid(),**extra))
    with (OUT/f'worker-{task_filter}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            rt=Runtime()
            write(OUT/f'environment-{task_filter}.json',dict(cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],physical_gpu=gpu,
                gpu_name=rt.torch.cuda.get_device_name(),adapter=rt.adapter.metadata))
            rows={task_filter:p.load_rows(task_filter)}
            for item in plan:
                dest=path(item)
                if dest.exists():
                    continue
                task,i=item['task'],item['row_index']
                progress('encode')
                write(dest,measure(rt,item,rows[task][i],progress))
                done[task]+=1
                print(f'{task} {done[task]}/{N}, row {i}',flush=True)
            with (OUT/'report.lock').open('a') as report_lock:
                fcntl.flock(report_lock,fcntl.LOCK_EX)
                report()
            progress('done')
        except Exception as e:
            progress('failed',error=repr(e));raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('plan','run','report'))
    ap.add_argument('--task',choices=TASKS)
    ap.add_argument('--gpu',type=int,choices=(2,3))
    args=ap.parse_args()
    if args.mode=='run':
        assert args.task and args.gpu is not None
        run(args.task,args.gpu)
    else:
        {'plan':setup,'report':report}[args.mode]()
