"""Offline audit of residual oracle Gold-positive failures and gold50 controls."""
import collections
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/gold-ig-failure-analysis-20261116'
RESOURCE=Path('/home/jingyue/icml2027')

def load(path):return json.loads(path.read_text())
def jsonl(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def explicit_answer(text):
    patterns=[r'<answer>\s*([ABCDYN])\s*</answer>',
        r'(?:final\s+answer|correct\s+(?:answer|option|image)|answer)\s*(?:is\s*)?[:：=]?\s*\*{0,2}\(?([ABCDYN])\b',
        r'^\s*\*{0,2}\(?([ABCDYN])\)?[.。]?\*{0,2}\s*$']
    for pattern in patterns:
        hits=re.findall(pattern,text,re.I|re.M)
        if hits:return hits[-1].upper()
    return None

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dataset=jsonl(RESOURCE/'datasets/SpinBench/test.jsonl')
    base={r['row_index']:r for r in jsonl(ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl')}
    top50={r['row_index']:r for r in jsonl(ROOT/'results/visual-ig-spinbench-50steps-20261102/experiments/gold_keep_050/predictions.jsonl')}
    records=[]
    for i,row in enumerate(dataset):
        raw=load(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json')
        main=raw['conditions']['main'];rand=raw['conditions']['matched_random']
        attr=load(ROOT/f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{i:05d}.json')
        paired=load(ROOT/f'results/ig-gold-wrong-confidence-20261103/rows/{i:05d}/result.json')
        gold=row['answer'].strip();m=main['measure'];o=raw['original_measure']
        assert attr['row_index']==i and attr['target_option']==gold
        letters=m['option_letters'];g=letters.index(gold)
        z=np.array(m['option_logits']);oz=np.array(o['option_logits'])
        wrong=max((k for k in range(len(z)) if k!=g),key=lambda k:z[k])
        a=np.concatenate(attr['scores']);keep=a>0
        assert sum(r['retained'] for r in main['retention'])==int(keep.sum())
        for vec,ret in zip(attr['scores'],main['retention']):
            assert ret['kept_indices']==np.flatnonzero(np.array(vec)>0).tolist()
        predicted=attr['score_mean_baseline']+float(a[keep].sum())
        controls={str(c['keep_percent']):dict(candidate_correct=c['candidate_correct'],gold_probability=c['gold_probability'],margin=c['gold_minus_best_wrong_logit']) for c in paired['conditions'] if c['target']=='gold'}
        bad=not main['score']['correct'];b=bool(base[i]['score']['correct'])
        group=('lost' if b else 'persistent_wrong') if bad else ('stable_correct' if b else 'rescued')
        explicit=explicit_answer(main['prediction'])
        r=dict(row_index=i,task=row['metadata']['task_type'],dataset_type=row['metadata'].get('dataset_type'),gold=gold,group=group,
            baseline_correct=b,positive_correct=not bad,top50_correct=bool(top50[i]['score']['correct']),random_correct=bool(rand['score']['correct']),
            candidate_correct=m['candidate_correct'],candidate_prediction=m['candidate_prediction'],parsed=main['score']['parsed'],
            gold_probability=m['gold_probability'],original_gold_probability=o['gold_probability'],margin=float(z[g]-z[wrong]),
            original_candidate_probability_mass=paired['baseline_full']['candidate_probability_mass'],
            original_margin=float(oz[g]-max(np.delete(oz,g))),gold_logit_delta=float(z[g]-oz[g]),
            best_masked_competitor=letters[wrong],fixed_competitor_logit_delta=float(z[wrong]-oz[wrong]),
            retained_fraction=float(keep.mean()),tokens=len(a),image_count=len(row['images']),
            generated_tokens=main['generation']['generated_tokens'],budget_exhausted=main['generation']['budget_exhausted'],
            explicit_answer=explicit,explicit_answer_correct=explicit==gold if explicit else None,
            ig_positive_sum=float(a[keep].sum()),ig_negative_sum=float(a[~keep].sum()),
            subset_additive_gold_prediction=predicted,actual_gold_logit=float(z[g]),subset_error=float(z[g]-predicted),
            completeness_residual=float(attr['completeness_residual']),gold_original_cache_delta=float(oz[g]-attr['score_original']),
            controls=controls,problem=row['problem'],metadata=row['metadata'],images=row['images'],prediction=main['prediction'],
            baseline_prediction=base[i]['prediction'],top50_prediction=top50[i]['prediction'])
        records.append(r)
    def summarize(rr):
        out=dict(count=len(rr))
        for key in ['baseline_correct','positive_correct','top50_correct','random_correct','candidate_correct','budget_exhausted']:
            out[key]=sum(r[key] for r in rr)
        out['unparsed']=sum(r['parsed'] is None for r in rr)
        out['explicit_answer_present']=sum(r['explicit_answer'] is not None for r in rr)
        out['explicit_answer_correct']=sum(r['explicit_answer_correct'] is True for r in rr)
        out['candidate_right_generation_wrong']=sum(r['candidate_correct'] and not r['positive_correct'] for r in rr)
        out['gold_logit_increased']=sum(r['gold_logit_delta']>0 for r in rr)
        out['gold_logit_increased_but_margin_decreased']=sum(r['gold_logit_delta']>0 and r['margin']<r['original_margin'] for r in rr)
        out['gold_probability_increased']=sum(r['gold_probability']>r['original_gold_probability'] for r in rr)
        for key in ['gold_probability','original_gold_probability','original_candidate_probability_mass','margin','original_margin','gold_logit_delta','fixed_competitor_logit_delta','retained_fraction','image_count','tokens','ig_positive_sum']:
            v=np.array([r[key] for r in rr]);out[key]=dict(mean=float(v.mean()),median=float(np.median(v))) if len(v) else None
        out['mean_abs_subset_error']=float(np.mean([abs(r['subset_error']) for r in rr])) if rr else None
        out['mean_abs_completeness_residual']=float(np.mean([abs(r['completeness_residual']) for r in rr])) if rr else None
        out['positive_candidate_wrong_but_some_cached_budget_right']=sum(not r['candidate_correct'] and any(v['candidate_correct'] for v in r['controls'].values()) for r in rr)
        out['positive_candidate_wrong_but_all_cached_budget_wrong']=sum(not r['candidate_correct'] and not any(v['candidate_correct'] for v in r['controls'].values()) for r in rr)
        out['cached_budget_candidate_correct']={k:sum(r['controls'][k]['candidate_correct'] for r in rr) for k in ['10','25','50','75']}
        return out
    failures=[r for r in records if not r['positive_correct']]
    report=dict(questions=len(records),groups={g:summarize([r for r in records if r['group']==g]) for g in ['stable_correct','rescued','persistent_wrong','lost']},
        all=summarize(records),failures=summarize(failures),tasks={t:summarize([r for r in records if r['task']==t]) for t in sorted(set(r['task'] for r in records))},
        failure_probability_bins={label:sum(lo<=r['gold_probability']<hi for r in failures) for label,lo,hi in [('below_0.1',0,.1),('0.1_to_0.4',.1,.4),('0.4_to_0.6',.4,.6),('0.6_to_0.9',.6,.9),('at_least_0.9',.9,1.0001)]},
        top50_crosscheck=dict(top50_failures=sum(not r['top50_correct'] for r in records),
            both_fail=sum(not r['top50_correct'] and not r['positive_correct'] for r in records),
            positive_fail_top50_right=sum(r['top50_correct'] and not r['positive_correct'] for r in records),
            top50_fail_positive_right=sum(not r['top50_correct'] and r['positive_correct'] for r in records)),
        max_original_gold_cache_delta=max(abs(r['gold_original_cache_delta']) for r in records),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='Offline oracle failure diagnosis. Cached budget candidate correctness is first-letter ranking, not free generation. Alternate explicit parsing is diagnostic only; official scores unchanged. No causal attribution to task reasoning from aggregate errors alone.')
    save(OUT/'rows.json',records);save(OUT/'failures.json',failures);save(OUT/'summary.json',report)
    print(json.dumps({k:report[k] for k in ['questions','groups','failures','failure_probability_bins','max_original_gold_cache_delta']},indent=2))
    print('TASKS')
    for t,s in sorted(report['tasks'].items(),key=lambda x:x[1]['count']-x[1]['positive_correct'],reverse=True):
        print(t,s['count'],s['positive_correct'],'failed',s['count']-s['positive_correct'],'budget',s['budget_exhausted'])

if __name__=='__main__':main()
