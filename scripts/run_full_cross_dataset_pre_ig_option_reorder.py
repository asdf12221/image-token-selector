"""Run the same frozen-mask experiment on every CV-Bench and EmbSpatial-Bench row."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import random

import run_cross_dataset_pre_ig_option_reorder as sampled
from audit_cross_dataset_pre_ig_option_reorder import label_text_echo
from scripts.report_cross_task_image_shuffle import components

OUT=sampled.ROOT/'results/full-cross-dataset-pre-ig-option-reorder-20261120'
GPUS={'cv_bench':2,'embspatial':3}
KEYS=sampled.KEYS
read,write,sha=sampled.read,sampled.write,sampled.sha


def path(item):
    return OUT/'rows'/item['task']/f'{item["row_index"]:05d}.json'


def verify(manifest):
    for parent,entries in ((sampled.ROOT,manifest['sources']), (Path('/'),manifest['files'])):
        for name,digest in entries.items():
            assert sha(parent/name)==digest, name


def setup():
    parent_path=sampled.OUT/'manifest.json'
    parent=read(parent_path)
    verify(parent)
    assert read(sampled.OUT/'completion.json')['complete']
    old={(i['task'],i['row_index']):i for i in parent['plan']}
    sources=dict(parent['sources'])
    for name in ('run_full_cross_dataset_pre_ig_option_reorder.py','launch_full_cross_dataset_pre_ig_option_reorder.sh',
                 'audit_cross_dataset_pre_ig_option_reorder.py'):
        name='scripts/'+name
        sources[name]=sha(sampled.ROOT/name)
    plan=[]
    counts={}
    for task in sampled.TASKS:
        rows=sampled.p.load_rows(task)
        assert len(rows)==parent['full_dataset_sizes'][task]
        counts[task]=Counter()
        local=[]
        for i,row in enumerate(rows):
            _,order,letters=sampled.permute(task,row,i)
            gold=row['answer'].strip('()') if task=='cv_bench' else chr(65+row['answer'])
            assert gold in letters
            item=dict(task=task,row_index=i,stratum=sampled.stratum(task,row),new_to_original=order)
            counts[task][item['stratum']]+=1
            if (task,i) in old:
                assert item==old[task,i]
                f=sampled.path(item)
                r=read(f)
                assert all(r[k]==v for k,v in item.items()) and r['gold']==gold and set(r['conditions'])==set(KEYS)
                item['sampled_row_sha256']=sha(f)
            local.append(item)
        random.Random(f'full-cross-dataset-order-20261120:{task}').shuffle(local)
        plan.extend(local)
    assert len(old)==512 and sum('sampled_row_sha256' in x for x in plan)==512
    manifest=dict(parent_manifest_sha256=sha(parent_path),sources=sources,files=parent['files'],
        model=parent['model'],generation=parent['generation'],full_dataset_sizes=parent['full_dataset_sizes'],
        strata=counts,plan=plan,physical_gpus=GPUS)
    target=OUT/'manifest.json'
    if target.exists():
        assert read(target)==manifest
    else:
        for filename in sources:
            snap=OUT/'source'/filename
            snap.parent.mkdir(parents=True,exist_ok=True)
            snap.write_bytes((sampled.ROOT/filename).read_bytes())
        write(target,manifest)
    for i in plan:
        if 'sampled_row_sha256' in i and not path(i).exists():
            f=sampled.path(i)
            assert sha(f)==i['sampled_row_sha256']
            r=read(f)
            write(path(i),dict(r,sampled_row_sha256=i['sampled_row_sha256']))
    print('Prepared full plan',manifest['full_dataset_sizes'],'reused 512',flush=True)


def collect(rows):
    return {k:dict(correct=sum(r['conditions'][k]['terminal_correct'] for r in rows),
        accuracy=sum(r['conditions'][k]['terminal_correct'] for r in rows)/len(rows),
        truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows),
        no_terminal=sum(r['conditions'][k]['mapped_original_letter'] is None for r in rows)) for k in KEYS}


def report_task(task,manifest):
    import numpy as np
    plan=[i for i in manifest['plan'] if i['task']==task]
    rows=[read(path(i)) for i in plan if path(i).exists()]
    if not rows:
        return
    counts=collect(rows)
    echoes=Counter()
    for r in rows:
        order=r['new_to_original']
        letters='ABCDEF'[:len(order)]
        for k,v in r['conditions'].items():
            shuffled=k.startswith('reordered')
            label=label_text_echo(v,r['reordered_prompt' if shuffled else 'original_prompt'],task,letters)
            mapped=letters[order[letters.index(label)]] if label and shuffled else label
            v['echo_correct']=v['terminal_correct'] or mapped==r['gold']
            if label:
                echoes[k]+=1
    labels=np.array(components(rows))
    groups=np.unique(labels)
    delta=np.array([int(r['conditions'][KEYS[3]]['terminal_correct'])-int(r['conditions'][KEYS[2]]['terminal_correct'])
                    -int(r['conditions'][KEYS[1]]['terminal_correct'])+int(r['conditions'][KEYS[0]]['terminal_correct']) for r in rows])
    sums=np.array([delta[labels==g].sum() for g in groups])
    sizes=np.array([(labels==g).sum() for g in groups])
    draws=np.random.default_rng(20261120).integers(0,len(groups),(2000,len(groups)))
    paired=sampled.paired
    out=dict(n=len(rows),expected=len(plan),counts=counts,
        comparisons=[paired(rows,KEYS[j],KEYS[i]) for i,j in [(0,1),(2,3),(0,2)]],
        echo_comparisons=[paired(rows,KEYS[j],KEYS[i],field='echo_correct') for i,j in [(0,1),(2,3)]],
        echoes=dict(echoes),gain_change_pp=float(100*delta.mean()),
        gain_change_ci95_pp=np.quantile(100*sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975]).tolist() if len(groups)>1 else None,
        by_stratum={k:collect([r for r in rows if r['stratum']==k]) for k in sorted({r['stratum'] for r in rows})})
    write(OUT/f'summary-{task}.json',out)
    return out


def finalize():
    paths={k:OUT/f'summary-{k}.json' for k in GPUS}
    if not all(p.exists() for p in paths.values()):
        return
    out={k:read(p) for k,p in paths.items()}
    if not all(r['n']==r['expected'] for r in out.values()):
        return
    lines=['# Full cross-dataset frozen pre-projector Gold-IG after choice reorder','',
           '| Dataset | N | Original gain | Reordered full | Reordered mean | Reordered gain (95% paired CI) | Reordered gain with option echoes |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for task,r in out.items():
        d=r['counts'];a,b,_=r['comparisons'];e=r['echo_comparisons'][1]
        ci=', '.join(f'{x:+.2f}' for x in b['ci95_pp'])
        lines.append(f"| {task} | {r['n']} | {a['gain_pp']:+.2f} pp | {100*d[KEYS[2]]['accuracy']:.2f}% | {100*d[KEYS[3]]['accuracy']:.2f}% | {b['gain_pp']:+.2f} pp [{ci}] | {e['gain_pp']:+.2f} pp |")
    lines+=['','One fixed answer-blind reordering per question. Original-prompt Gold-IG remains frozen. Sampled predictions reused only for the 512 identical configurations. See summary.json for all four columns, truncations and strata.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'summary.json',out)
    write(OUT/'completion.json',dict(complete=True,rows=sum(r['n'] for r in out.values())))


def run(task):
    manifest=read(OUT/'manifest.json')
    plan=[r for r in manifest['plan'] if r['task']==task]
    done=sum(path(r).exists() for r in plan)
    item={}
    gpu=GPUS[task]
    def progress(phase,budget=None,**extra):
        write(OUT/f'progress-{task}.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),
            row_index=item.get('row_index'),task=task,physical_gpu=gpu,pid=os.getpid(),**extra))
    with (OUT/f'worker-{task}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('validating')
            verify(manifest)
            assert sha(sampled.OUT/'manifest.json')==manifest['parent_manifest_sha256']
            progress('loading')
            rt=sampled.Runtime()
            assert os.environ['CROSS_DATASET_FULL_GPU']==str(gpu)
            prior=read(sampled.OUT/f'environment-{task}.json')
            write(OUT/f'environment-{task}.json',dict(physical_gpu=gpu,uuid=os.environ['CUDA_VISIBLE_DEVICES'],adapter=rt.adapter.metadata))
            assert read(OUT/f'environment-{task}.json')['adapter']==prior['adapter']
            rows=sampled.p.load_rows(task)
            assert len(rows)==len(plan)
            for item in plan:
                dest=path(item)
                if dest.exists():
                    continue
                progress('encoding')
                write(dest,sampled.measure(rt,item,rows[item['row_index']],progress))
                done+=1
                progress('saved')
                print(f'{task} {done}/{len(plan)} row {item["row_index"]}',flush=True)
            progress('summarizing')
            report_task(task,manifest)
            with (OUT/'report.lock').open('a') as report_lock:
                fcntl.flock(report_lock,fcntl.LOCK_EX)
                finalize()
            progress('done')
        except Exception as exc:
            progress('failed',error=repr(exc))
            raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['plan','run','report'])
    ap.add_argument('--task',choices=tuple(GPUS))
    args=ap.parse_args()
    if args.mode=='plan':
        setup()
    elif args.mode=='run':
        run(args.task)
    else:
        manifest=read(OUT/'manifest.json')
        for task in GPUS:
            report_task(task,manifest)
        finalize()
