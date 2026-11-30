"""SpinBench full paired shuffle of within-image post-merger tokens."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import random

import run_full_pre_ig_option_reorder as spin
from scripts.report_full_preprojector_gold_ig_recovery import paired

ROOT,RESOURCE=spin.ROOT,spin.RESOURCE
OUT=ROOT/'results/spinbench-post-projector-shuffle-20261120'
DATA=RESOURCE/'datasets/SpinBench/test.jsonl'
read,write,sha=spin.read,spin.write,spin.sha
SEED=20261120
BASE,SHUFFLE='baseline','shuffle'


def permutation(n,row,image):
    seed=hashlib.sha256(f'spinbench-post-merger:{SEED}:{row}:{image}'.encode()).digest()
    order=list(range(n))
    random.Random(seed).shuffle(order)
    return order


def setup():
    original=read(spin.OUT/'manifest.json')
    old=read(spin.HISTORY/'manifest.json')
    sources=dict(original['sources'])
    for name in ('scripts/run_spinbench_post_projector_shuffle.py','scripts/launch_spinbench_post_projector_shuffle.sh',
                 'scripts/report_full_preprojector_gold_ig_recovery.py','scripts/report_cross_task_image_shuffle.py'):
        sources[name]=sha(ROOT/name)
    assert sha(DATA)==original['dataset_sha256']
    model=Path(old['modeling_source'])
    assert sha(model)==old['modeling_source_sha256']
    files={str(DATA):sha(DATA),str(model):sha(model),str(spin.OUT/'manifest.json'):sha(spin.OUT/'manifest.json'),
           str(spin.HISTORY/'manifest.json'):sha(spin.HISTORY/'manifest.json')}
    plan=[]
    for x in original['plan']:
        plan.append(dict(row_index=x['row_index'],baseline_sha256=x['full_sha256'],kind=x['kind']))
    assert len(plan)==2739
    random.Random('spinbench-post-projector-20261120').shuffle(plan)
    pilot=[next(i for i in plan if i['kind']==kind) for kind in ('text','candidate_images','reference_images')]
    plan=pilot+[i for i in plan if i not in pilot]
    manifest=dict(plan=plan,model=original['model'],generation=original['generation'],physical_gpu=1,seed=SEED,
                  protocol='Each image independently permuted after merger. Input IDs, image groups, grids and RoPE slots remain fixed.',
                  sources=sources,files=files)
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
    print(f'Planned {len(plan)} SpinBench pairs; one fixed shuffle per image.',flush=True)


def verify(manifest):
    for root,files in ((ROOT,manifest['sources']),(Path('/'),manifest['files'])):
        for name,digest in files.items():
            assert sha(root/name)==digest,name


def dest(item):
    return OUT/'rows'/f'{item["row_index"]:05d}.json'


def measure(rt,item,history,progress,smoke):
    i=item['row_index']
    row=rt.rows[i]
    f=spin.HISTORY/'rows'/f'{i:05d}.json'
    assert sha(f)==item['baseline_sha256']
    cached=read(f)
    torch,model=rt.torch,rt.model
    gold=row['answer'].strip()
    assert cached['gold']==gold and cached['prompt']==row['problem'] and cached['images']==row['images']
    old=spin.pilot.prepare(rt.adapter,rt.p.sample('spinbench',row))
    assert old.image_grid_thw.tolist()==cached['image_grid_thw']
    spec=dict(row,image_order=list(range(len(row['images']))))
    n=old.input_ids.shape[1]
    with torch.no_grad():
        encoded=model.model.get_image_features(old.pixel_values,old.image_grid_thw,return_dict=True)
        full=tuple(encoded.pooler_output)
        sizes=[len(x) for x in full]
        assert sizes==cached['post_tokens_per_image']
        baseline=cached['conditions']['baseline']
        assert baseline['generation']['input_tokens']==n
        assert [x['budget'] for x in baseline['attempts']]==list(spin.pilot.BUDGETS[:len(baseline['attempts'])])
        if smoke:
            actual=spin.shuffled_generate(rt,spec,old,full,progress,'replay_baseline')
            assert actual['attempts']==baseline['attempts'], f'Baseline replay mismatch on {i}'
        shuffle=[]
        orders=[]
        for j,points in enumerate(full):
            order=permutation(len(points),i,j)
            assert sorted(order)==list(range(len(points)))
            shuffled=points.index_select(0,torch.tensor(order,device=points.device))
            if smoke:
                inverse=torch.tensor(sorted(range(len(order)),key=order.__getitem__),device=points.device)
                assert torch.equal(shuffled.index_select(0,inverse),points)
            shuffle.append(shuffled)
            orders.append(order)
        altered=spin.shuffled_generate(rt,spec,old,tuple(shuffle),progress,SHUFFLE)
    conditions={BASE:spin.score(baseline,gold,str(f)),SHUFFLE:spin.score(altered,gold,'post_projector_shuffle')}
    for v in conditions.values():
        v['official_correct']=bool(rt.p.score('spinbench',row,v['prediction'])['correct'])
    return dict(**item,task=row['metadata']['task_type'],gold=gold,images=row['images'],
                image_hashes=[hashlib.sha256(x.encode()).hexdigest() for x in row['images']],scene_hints=[],
                grid=cached['image_grid_thw'],tokens_per_image=sizes,permutation=orders,conditions=conditions,baseline_replayed=smoke)


def summarize(plan):
    rows=[read(dest(i)) for i in plan if dest(i).exists()]
    if not rows:
        return
    def stats(items,official=True):
        counts={k:dict(truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in items),
                       unresolved=sum(r['conditions'][k]['terminal_letter'] is None for r in items)) for k in (BASE,SHUFFLE)}
        fields=('terminal_correct','official_correct') if official else ('terminal_correct',)
        return dict(n=len(items),counts=counts,comparisons={field:paired(items,SHUFFLE,BASE,field=field) for field in fields})
    clean=[r for r in rows if not any(c['generation']['budget_exhausted'] for c in r['conditions'].values())]
    summary=dict(expected=len(plan),**stats(rows),untruncated_pairs=stats(clean) if clean else None,
                 by_task={t:stats([r for r in rows if r['task']==t],False) for t in sorted({r['task'] for r in rows})},
                 by_layout={t:stats([r for r in rows if r['kind']==t],False) for t in sorted({r['kind'] for r in rows})})
    write(OUT/'summary.json',summary)
    report=[f'# SpinBench: post-projector token shuffle ({len(rows)}/{len(plan)})','',
            '| Scoring | Original | Shuffled | Change (pp) | 95% paired cluster interval |','|---|---:|---:|---:|---:|']
    for field,d in summary['comparisons'].items():
        ci=' / '.join(f'{x:+.2f}' for x in d['ci95_pp']) if d['ci95_pp'] else 'N/A'
        report.append(f"| {field} | {100*d['reference_accuracy']:.2f}% | {100*d['accuracy']:.2f}% | {d['gain_pp']:+.2f} | {ci} |")
    report+=['','Raw generations, truncation sensitivity and per-task results are saved in rows/ and summary.json.',
             'The paired interval resamples groups linked by shared image paths. One fixed permutation per image.']
    (OUT/'report.md').write_text('\n'.join(report)+'\n')
    if len(rows)==len(plan):
        write(OUT/'completion.json',dict(complete=True,rows=len(rows)))


def run():
    manifest=read(OUT/'manifest.json')
    plan=manifest['plan']
    done=sum(dest(i).exists() for i in plan)
    item={}
    def progress(phase,budget=None,**kw):
        write(OUT/'progress.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),physical_gpu=1,
                                      row_index=item.get('row_index'),pid=os.getpid(),**kw))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            verify(manifest)
            history=read(spin.HISTORY/'manifest.json')
            rt=spin.Runtime()
            write(OUT/'environment.json',rt.adapter.metadata)
            for j,item in enumerate(plan):
                if dest(item).exists():
                    continue
                progress('encoding')
                write(dest(item),measure(rt,item,history,progress,j<3))
                done+=1
                progress('saved')
                print(f'{done}/{len(plan)} SpinBench row {item["row_index"]}',flush=True)
                if done in {3,16,64,256} or done%256==0:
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
