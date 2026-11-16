"""Audit mapped answers, completion and label-blind selection of option-order runs."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from evaluation.option_permutation import assess,balanced_permutations,transform,votes

ROOT=Path(__file__).resolve().parents[1];RESOURCE=Path('/home/jingyue/icml2027')
CONDITIONS=['full','frozen_gold_positive']
STAGES=['identity','vote','reviewed']

def read(p):return json.loads(p.read_text())
def jsonl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def write(p,r):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n');temp.replace(p)
def answer(c,stage):return c['trials'][0]['mapped_answer'] if stage=='identity' else c['vote']['winner'] if stage=='vote' else c['selected_answer']

def main(args):
    out=args.output;manifest=read(out/'manifest.json');data=jsonl(RESOURCE/'datasets/SpinBench/test.jsonl')
    for path,digest in manifest['sources'].items():
        assert hashlib.sha256((out/'sources'/path).read_bytes()).hexdigest()==digest
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,'Running source changed: '+path
    assert hashlib.sha256((RESOURCE/'datasets/SpinBench/test.jsonl').read_bytes()).hexdigest()==manifest['dataset_sha256']
    rows=[read(p) for p in sorted((out/'rows').glob('*.json'))]
    ids=[r['row_index'] for r in rows]
    assert len(ids)==len(set(ids)) and set(ids)<=set(manifest['indices'])
    if args.final:assert ids==manifest['indices'],'Full coverage required.'
    oldfull={r['row_index']:r for r in jsonl(ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl')}
    oldpositive={r['row_index']:r for r in read(ROOT/'results/gold-ig-failure-analysis-20261116/rows.json')}
    counts={condition:dict(first_invalid=Counter(),remaining_invalid=Counter(),review_invalid=Counter(),attempts=0,trials=0,retries=0,reviewed_questions=0) for condition in CONDITIONS}
    compact=[]
    for row in rows:
        i=row['row_index'];source=data[i];gold=source['answer'];perms=balanced_permutations(source,i)
        hist=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json')
        assert row['mask_features_sha256']==hist['features_sha256'] and row['mask_attribution_sha256']==hist['attribution_sha256']
        labels=list('ABCD'[:len(perms)])
        for condition in CONDITIONS:
            c=row['conditions'][condition];trials=c['trials'];counter=counts[condition]
            assert len(trials)==len(perms)
            for k,t in enumerate(trials):
                spec=transform(source,perms[k]);assert t['new_to_original']==perms[k] and t['image_order']==spec['image_order']
                assert t['quality']==assess(t['prediction'],labels,t['budget_exhausted'])
                expected=chr(65+perms[k][ord(t['quality']['answer'])-65]) if t['quality']['valid'] else None
                assert expected==t['mapped_answer']
                assert 1<=len(t['attempts'])<=2
                assert t['attempts'][-1]['prediction']==t['prediction']
                for attempt in t['attempts']:
                    assert attempt['quality']==assess(attempt['prediction'],labels,attempt['budget_exhausted'])
                counter['trials']+=1;counter['attempts']+=len(t['attempts']);counter['retries']+=len(t['attempts'])-1
                counter['first_invalid'].update(t['attempts'][0]['quality']['errors'])
                counter['remaining_invalid'].update(t['quality']['errors'])
            assert c['vote']==votes(trials)
            review=c['review'];assert review['quality']==assess(review['prediction'],labels,review['budget_exhausted'])
            counter['reviewed_questions']+=1;counter['review_invalid'].update(review['quality']['errors'])
            chosen=review['quality']['answer'] if review['quality']['valid'] else c['vote']['winner']
            assert chosen==c['selected_answer']
            for stage,key in [('identity','identity_score'),('vote','vote_score'),('reviewed','score')]:
                assert c[key]==dict(correct=answer(c,stage)==gold,parsed=answer(c,stage))
        compact.append(dict(row_index=i,task=row['task'],gold=gold,problem=source['problem'],images=source['images'],
            old_positive_correct=oldpositive[i]['positive_correct'],old_full_correct=oldfull[i]['score']['correct'],conditions=row['conditions']))

    def statistics(rr,condition):
        result=dict(count=len(rr),stages={})
        historical=lambda r:oldfull[r['row_index']]['score']['correct'] if condition=='full' else oldpositive[r['row_index']]['positive_correct']
        for stage in STAGES:
            correct=lambda r:answer(r['conditions'][condition],stage)==data[r['row_index']]['answer']
            n=sum(correct(r) for r in rr)
            answered=sum(answer(r['conditions'][condition],stage) is not None for r in rr)
            result['stages'][stage]=dict(correct=n,accuracy=n/len(rr) if rr else None,
                abstained=len(rr)-answered,coverage=answered/len(rr) if rr else None,accuracy_when_answered=n/answered if answered else None,
                gained_vs_historical=sum(correct(r) and not historical(r) for r in rr),lost_vs_historical=sum(not correct(r) and historical(r) for r in rr))
        result['historical_correct']=sum(historical(r) for r in rr)
        result['unanimous_valid']=sum(not r['conditions'][condition]['vote']['needs_review'] for r in rr)
        result['vote_disagreement']=sum(r['conditions'][condition]['vote']['disagreement'] for r in rr)
        result['invalid_review_fallback']=sum(r['conditions'][condition]['selection_source']!='review' for r in rr)
        result['review_changed_unanimous']=sum(not r['conditions'][condition]['vote']['needs_review'] and r['conditions'][condition]['selected_answer']!=r['conditions'][condition]['vote']['winner'] for r in rr)
        for before in ['identity','vote']:
            key='review_vs_'+before
            result[key]=dict(gained=sum(answer(r['conditions'][condition],'reviewed')==data[r['row_index']]['answer'] and answer(r['conditions'][condition],before)!=data[r['row_index']]['answer'] for r in rr),
                lost=sum(answer(r['conditions'][condition],'reviewed')!=data[r['row_index']]['answer'] and answer(r['conditions'][condition],before)==data[r['row_index']]['answer'] for r in rr))
        result['order_behavior']={}
        for label,test in [
            ('same_displayed_letter',lambda c:all(t['quality']['valid'] for t in c['trials']) and len({t['quality']['answer'] for t in c['trials']})==1),
            ('same_original_candidate',lambda c:all(t['quality']['valid'] for t in c['trials']) and len({t['mapped_answer'] for t in c['trials']})==1),
            ('tied_vote',lambda c:c['vote']['winner'] is None),
        ]:
            subset=[r for r in rr if test(r['conditions'][condition])]
            result['order_behavior'][label]=dict(count=len(subset),identity_correct=sum(answer(r['conditions'][condition],'identity')==data[r['row_index']]['answer'] for r in subset),
                reviewed_correct=sum(answer(r['conditions'][condition],'reviewed')==data[r['row_index']]['answer'] for r in subset))
        return result

    cohorts=dict(all=rows,historical_positive_failures=[r for r in rows if not oldpositive[r['row_index']]['positive_correct']],
        historical_positive_correct=[r for r in rows if oldpositive[r['row_index']]['positive_correct']],
        previous_regressions=[r for r in rows if oldpositive[r['row_index']]['group']=='lost'],
        face_own=[r for r in rows if r['task']=='face_rotation_classification_own_perspective'],
        mental=[r for r in rows if r['task']=='infinigen_mental_rotation'])
    report=dict(completed=len(rows),expected=manifest['expected'],complete=ids==manifest['indices'],
        cohorts={name:{condition:statistics(rr,condition) for condition in CONDITIONS} for name,rr in cohorts.items()},
        quality=counts,tasks={task:{condition:statistics([r for r in rows if r['task']==task],condition) for condition in CONDITIONS} for task in sorted(set(r['task'] for r in rows))},
        warning='New output protocol, longer budgets, BF16 batching and same-model review. Compare stages under the NEW protocol to isolate permutation/review effects. Frozen Gold masks are original-prompt oracle masks, not recomputed Gold IG. Partial aggregates are task-order biased. Structural quality does not guarantee semantic correctness.')
    if args.final:
        from scripts.analyze_positive_ig_activations import image_components
        groups=np.array(image_components(data));unique=np.unique(groups)
        report['bootstrap']=dict(unit='shared-image connected component',clusters=len(unique),resamples=3000,seed=20261116)
        rng=np.random.default_rng(20261116);bootstrap=rng.integers(0,len(unique),size=(3000,len(unique)))
        membership={g:k for k,g in enumerate(unique)}
        sizes=np.bincount([membership[g] for g in groups],minlength=len(unique))
        report['cluster_bootstrap_ci95_pp']={}
        for condition in CONDITIONS:
            values={stage:np.array([answer(r['conditions'][condition],stage)==data[r['row_index']]['answer'] for r in rows],dtype=int) for stage in STAGES}
            report['cluster_bootstrap_ci95_pp'][condition]={}
            for before,after in [('identity','vote'),('identity','reviewed'),('vote','reviewed')]:
                difference=values[after]-values[before]
                sums=np.bincount([membership[g] for g in groups],weights=difference,minlength=len(unique))
                delta=100*sums[bootstrap].sum(1)/sizes[bootstrap].sum(1)
                report['cluster_bootstrap_ci95_pp'][condition][before+'_to_'+after]=np.quantile(delta,[.025,.975]).tolist()
        report['mask_vs_full']={}
        for stage in STAGES:
            base=np.array([answer(r['conditions']['full'],stage)==data[r['row_index']]['answer'] for r in rows],dtype=int)
            masked=np.array([answer(r['conditions']['frozen_gold_positive'],stage)==data[r['row_index']]['answer'] for r in rows],dtype=int)
            difference=masked-base
            sums=np.bincount([membership[g] for g in groups],weights=difference,minlength=len(unique))
            delta=100*sums[bootstrap].sum(1)/sizes[bootstrap].sum(1)
            report['mask_vs_full'][stage]=dict(gained=int((difference==1).sum()),lost=int((difference==-1).sum()),
                delta_pp=float(100*difference.mean()),cluster_ci95_pp=np.quantile(delta,[.025,.975]).tolist())
        audit=dict(complete=True,questions=len(rows),trials_per_condition=manifest['permutation_trials'],
            permutations_balanced_verified=True,image_and_label_mappings_verified=True,all_final_scores_recomputed=True,
            every_question_reviewed=True,selection_recomputed_without_labels=True,sources_and_dataset_sha_verified=True)
        write(out/'audit.json',audit)
        write(out/'review_records.json',compact)
        # Descriptive checks only: the running, precommitted selection is unchanged.
        diagnostics={}
        for condition in CONDITIONS:
            outputs=[t for r in rows for t in r['conditions'][condition]['trials']]
            reviews=[r['conditions'][condition]['review'] for r in rows]
            diagnostics[condition]=dict(
                trial_displayed_letters=dict(Counter(t['quality']['answer'] for t in outputs if t['quality']['valid'])),
                trial_original_candidates=dict(Counter(t['mapped_answer'] for t in outputs if t['quality']['valid'])),
                final_trial_over_70_words=sum(len(re.findall(r'\b\w+\b',t['quality']['rationale']))>70 for t in outputs),
                review_over_70_words=sum(len(re.findall(r'\b\w+\b',t['quality']['rationale']))>70 for t in reviews),
                total_generated_tokens=sum(a['generated_tokens'] for t in outputs for a in t['attempts'])+sum(t['generated_tokens'] for t in reviews),
                final_trial_token_quantiles=np.quantile([t['generated_tokens'] for t in outputs],[0,.5,.9,1]).tolist(),
                review_token_quantiles=np.quantile([t['generated_tokens'] for t in reviews],[0,.5,.9,1]).tolist())
        write(out/'output_diagnostics.json',diagnostics)
        with (out/'selected_answers.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['row_index','task','gold']+[c+'_'+s for c in CONDITIONS for s in STAGES])
            for r in rows:writer.writerow([r['row_index'],r['task'],data[r['row_index']]['answer']]+[answer(r['conditions'][c],s) for c in CONDITIONS for s in STAGES])
    write(out/'summary.json',report)
    print(json.dumps({k:report[k] for k in ['completed','expected','complete','cohorts','quality']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results/balanced-options-full-20261116');p.add_argument('--final',action='store_true');main(p.parse_args())
