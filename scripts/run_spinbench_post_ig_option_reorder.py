"""SpinBench: project first, then select Gold-IG tokens and evaluate fixed option reorder."""
import argparse
import fcntl
import os
from pathlib import Path
import random

import run_full_pre_ig_option_reorder as pre
from evaluation.visual_ig import activation_offload, integrated_gradients, top_token_indices
from evaluation.entropy_ig_retention import retain_indices
from scripts.report_full_preprojector_gold_ig_recovery import paired

ROOT=pre.ROOT
OUT=ROOT/'results/spinbench-post-ig-option-reorder-20261120'
read,write,sha=pre.read,pre.write,pre.sha
KEYS=('original_full','original_mean','reordered_full','reordered_mean')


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
    for name in ('scripts/run_spinbench_post_ig_option_reorder.py','scripts/launch_spinbench_post_ig_option_reorder.sh',
                 'scripts/report_full_preprojector_gold_ig_recovery.py','scripts/report_cross_task_image_shuffle.py'):
        sources[name]=sha(ROOT/name)
    plan=[]
    for i in m['plan']:
        path=pre.OUT/'rows'/f'{i["row_index"]:05d}.json'
        r=read(path)
        assert r['new_to_original']==i['new_to_original'] and set(r['conditions'])==set(KEYS)
        plan.append(dict(**i,reference_sha256=sha(path)))
    assert len(plan)==2739
    random.Random('spinbench-post-ig-reorder-20261120').shuffle(plan)
    pilot=[next(i for i in plan if i['kind']==kind) for kind in ('text','candidate_images','reference_images')]
    plan=pilot+[i for i in plan if i not in pilot]
    manifest=dict(plan=plan,sources=sources,files=files,physical_gpu=1,model=m['model'],generation=m['generation'],
                  method='One-step signed Gold-IG at projector output, original order only. Keep top half per image and mean-fill the rest. Freeze features across reorder.')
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
    torch,model=rt.torch,rt.model
    i=item['row_index'];row=rt.rows[i]
    p=pre.OUT/'rows'/f'{i:05d}.json'
    assert sha(p)==item['reference_sha256']
    ref=read(p)
    gold=row['answer'].strip()
    assert ref['gold']==gold and ref['original_prompt']==row['problem'] and ref['images']==row['images']
    spec=pre.pilot.reorder(row,item['new_to_original'])
    assert spec['image_order']==item['image_order'] and spec['problem']==ref['reordered_prompt']
    old=pre.pilot.prepare(rt.adapter,rt.p.sample('spinbench',row))
    identity=dict(row,image_order=list(range(len(row['images']))))
    n=old.input_ids.shape[1]
    with torch.no_grad():
        encoded=model.model.get_image_features(old.pixel_values,old.image_grid_thw,return_dict=True)
        post=tuple(encoded.pooler_output)
        del encoded
        assert len(post)==len(row['images'])
        feed={k:v for k,v in old.items() if k!='pixel_values'}
        feed['position_ids'],_=model.model.get_rope_index(input_ids=old.input_ids,mm_token_type_ids=old.mm_token_type_ids,
                                                           image_grid_thw=old.image_grid_thw,attention_mask=old.attention_mask)
        token,=rt.adapter.processor.tokenizer.encode(gold,add_special_tokens=False)
    def scalar(points):
        visual=rt.payload(pooler_output=tuple(x.to(post[0].dtype) for x in points))
        hs=model.model(**feed,mm_encoder_outputs={'image':visual},use_cache=False,return_dict=True).last_hidden_state[:,-1:,:]
        head=model.lm_head
        return torch.nn.functional.linear(hs,head.weight[token:token+1],None if head.bias is None else head.bias[token:token+1]).float().reshape(())
    if smoke:
        for prompt,name in ((identity,'original_full'),(spec,'reordered_full')):
            replay=pre.shuffled_generate(rt,prompt,old,post,progress,'replay_'+name)
            assert replay['attempts']==ref['conditions'][name]['attempts'],(i,name,'baseline replay mismatch')
    assert ref['conditions']['original_full']['generation']['input_tokens']==n
    progress('one_step_post_gold_ig')
    with activation_offload():
        scores,diagnostics=integrated_gradients(post,scalar,steps=1)
    kept=[top_token_indices(v,50).tolist() for v in scores]
    with torch.no_grad():
        changed,retention=retain_indices(post,kept)
    conditions={k:ref['conditions'][k] for k in ('original_full','reordered_full')}
    for prompt,k in ((identity,'original_mean'),(spec,'reordered_mean')):
        c=pre.shuffled_generate(rt,prompt,old,changed,progress,k)
        letter,rule=pre.pilot.explicit_terminal_letter(c['prediction'])
        mapped=letter
        if k=='reordered_mean':
            mapped=chr(65+item['new_to_original'][ord(letter)-65]) if letter in tuple(spec['letters']) else None
        conditions[k]=dict(c,terminal_letter=letter,terminal_rule=rule,mapped_original_letter=mapped,terminal_correct=mapped==gold)
    return dict(row_index=i,kind=item['kind'],task=ref['task'],new_to_original=item['new_to_original'],
                image_order=item['image_order'],reference_sha256=item['reference_sha256'],gold=gold,
                image_hashes=[str(x) for x in row['images']],scene_hints=[],retention=retention,
                diagnostics=diagnostics,baseline_replay=smoke,conditions=conditions)


def summarize(plan):
    rows=[read(dest(i)) for i in plan if dest(i).exists()]
    if not rows:
        return
    for r in rows:
        h=pre.OUT/'rows'/f'{r["row_index"]:05d}.json'
        assert sha(h)==r['reference_sha256']
        for k in ('original_mean','reordered_mean'):
            r['conditions']['pre_'+k]=read(h)['conditions'][k]
    pairs=[('original_mean','original_full'),('reordered_mean','reordered_full'),
           ('original_mean','pre_original_mean'),('reordered_mean','pre_reordered_mean')]
    comps=[paired(rows,x,y) for x,y in pairs]
    by={}
    for k in sorted({r['kind'] for r in rows}):
        sel=[r for r in rows if r['kind']==k]
        by[k]=[paired(sel,x,y) for x,y in pairs]
    trunc={k:sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows) for k in rows[0]['conditions']}
    write(OUT/'summary.json',dict(n=len(rows),expected=len(plan),comparisons=comps,truncated=trunc,by_layout=by))
    md=[f'# SpinBench post-projector Gold-IG option reorder ({len(rows)}/{len(plan)})','',
        '| Intervention vs reference | Reference | Intervention | Gain (pp) | 95% paired interval (pp) |',
        '|---|---:|---:|---:|---:|']
    for c in comps:
        ci=', '.join(f'{v:+.2f}' for v in c['ci95_pp']) if c['ci95_pp'] else 'N/A'
        md.append(f"| {c['method']} vs {c['reference']} | {100*c['reference_accuracy']:.2f}% | {100*c['accuracy']:.2f}% | {c['gain_pp']:+.2f} | {ci} |")
    md+=['','Gold is used only to target the original-order attribution and score outputs. The option order is shared with the pre-projector campaign.',
         'Truncated outputs and per-layout results are in summary.json.']
    (OUT/'report.md').write_text('\n'.join(md)+'\n')
    if len(rows)==len(plan):
        write(OUT/'completion.json',dict(complete=True,n=len(rows)))


def run():
    m=read(OUT/'manifest.json')
    plan=m['plan'];done=sum(dest(i).exists() for i in plan);item={}
    def progress(phase,budget=None,**kw):
        write(OUT/'progress.json',dict(phase=phase,budget=budget,completed=done,expected=len(plan),physical_gpu=1,
                                      row_index=item.get('row_index'),pid=os.getpid(),**kw))
    with (OUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            progress('loading')
            verify(m)
            rt=pre.Runtime()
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
