"""Read-only attribution analysis; writes aggregate statistics and a figure."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/gold-ig-distribution-20261115'
ATTR = ROOT / 'results/visual-ig-spinbench-50steps-20261102/attributions'

def readlines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]

def quant(a):
    return {str(p): float(np.quantile(a, p/100)) for p in (0,1,5,10,25,50,75,90,95,99,100)}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = readlines(Path('/home/jingyue/icml2027/datasets/SpinBench/test.jsonl'))
    base = {r['row_index']:r['score']['correct'] for r in readlines(ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl')}
    gold = {r['row_index']:r['score']['correct'] for r in readlines(ROOT/'results/visual-ig-spinbench-50steps-20261102/experiments/gold_keep_050/predictions.jsonl')}
    flat, normalized, image_positive, concentration, images, records = [], [], [], [], [], []
    ks = (.01,.05,.1,.2,.5)
    sign_counts = dict(tokens=0, positive=0, zero=0, kept=0, kept_positive=0, replaced=0, replaced_negative=0)
    targets = {'same': [0,0], 'different': [0,0]}
    mass = dict(positive=0.,negative=0.,kept_positive=0.,replaced_negative=0.)
    for i in range(len(data)):
        a = json.loads((ATTR/'gold'/f'{i:05d}.json').read_text())
        m = json.loads((ATTR/'model'/f'{i:05d}.json').read_text())
        all_scores = np.concatenate([np.asarray(s, dtype=float) for s in a['scores']])
        model_scores = np.concatenate([np.asarray(s, dtype=float) for s in m['scores']])
        bucket = targets['same' if a['target_token_id'] == m['target_token_id'] else 'different']
        bucket[0] += int(np.sum((all_scores>0)==(model_scores>0)))
        bucket[1] += len(all_scores)
        for j, arr in enumerate(a['scores']):
            s = np.asarray(arr, dtype=float)
            order = np.argsort(-s, kind='stable'); keep = order[:len(s)//2]; replace = order[len(s)//2:]
            sign_counts['tokens'] += len(s); sign_counts['positive'] += int((s>0).sum()); sign_counts['zero'] += int((s==0).sum())
            sign_counts['kept'] += len(keep); sign_counts['kept_positive'] += int((s[keep]>0).sum())
            sign_counts['replaced'] += len(replace); sign_counts['replaced_negative'] += int((s[replace]<0).sum())
            mass['positive'] += float(s[s>0].sum()); mass['negative'] -= float(s[s<0].sum())
            mass['kept_positive'] += float(s[keep][s[keep]>0].sum())
            mass['replaced_negative'] -= float(s[replace][s[replace]<0].sum())
            absolute = np.sort(np.abs(s))[::-1]
            shares = [float(absolute[:max(1,int(np.ceil(len(s)*k)))].sum()/absolute.sum()) for k in ks]
            concentration.append(shares); image_positive.append(float((s>0).mean()))
            flat.append(s); normalized.append(s/np.mean(np.abs(s)))
            images.append(dict(row_index=i,image_index=j,tokens=len(s),positive_fraction=float((s>0).mean()),
                signed_sum=float(s.sum()),abs_sum=float(np.abs(s).sum()),abs_top_shares=shares))
        delta=a['score_original']-a['score_mean_baseline']; l1=float(np.abs(all_scores).sum())
        records.append(dict(row_index=i, task=data[i]['metadata']['task_type'],tokens=len(all_scores),
            positive=int((all_scores>0).sum()), positive_fraction=float((all_scores>0).mean()),
            abs_sum=l1, signed_sum=float(all_scores.sum()), cancellation_ratio=1-abs(float(all_scores.sum()))/l1,
            residual=float(a['completeness_residual']), delta=delta,
            residual_over_l1=abs(float(a['completeness_residual']))/l1,
            baseline_correct=base[i], gold50_correct=gold[i]))
    flat=np.concatenate(flat); normalized=np.concatenate(normalized); conc=np.asarray(concentration)
    tasks=[]
    for task in sorted(set(r['task'] for r in records)):
        rs=[r for r in records if r['task']==task]
        tasks.append(dict(task=task,count=len(rs),tokens=sum(r['tokens'] for r in rs),
            positive_fraction=sum(r['positive'] for r in rs)/sum(r['tokens'] for r in rs),
            baseline_accuracy=np.mean([r['baseline_correct'] for r in rs]).item(),
            gold50_accuracy=np.mean([r['gold50_correct'] for r in rs]).item(),
            delta_pp=100*np.mean([int(r['gold50_correct'])-int(r['baseline_correct']) for r in rs]).item()))
    groups={}
    for name,rs in [('baseline_correct',[r for r in records if r['baseline_correct']]),
                    ('baseline_wrong',[r for r in records if not r['baseline_correct']]),
                    ('fixed',[r for r in records if not r['baseline_correct'] and r['gold50_correct']]),
                    ('broken',[r for r in records if r['baseline_correct'] and not r['gold50_correct']])]:
        groups[name]=dict(count=len(rs),positive_fraction=sum(r['positive'] for r in rs)/sum(r['tokens'] for r in rs),
            median_cancellation=float(np.median([r['cancellation_ratio'] for r in rs])))
    summary=dict(questions=len(records),image_occurrences=len(images),sign_counts=sign_counts,
        attribution_mass=mass,positive_mass_coverage=mass['kept_positive']/mass['positive'],
        negative_mass_removed=mass['replaced_negative']/mass['negative'],
        positive_fraction=sign_counts['positive']/sign_counts['tokens'],
        retained_positive_fraction=sign_counts['kept_positive']/sign_counts['kept'],
        replaced_negative_fraction=sign_counts['replaced_negative']/sign_counts['replaced'],
        raw_score_quantiles=quant(flat),absolute_score_quantiles=quant(np.abs(flat)),
        normalized_score_quantiles=quant(normalized),
        image_positive_fraction_quantiles=quant(image_positive),
        images_positive_fraction_40_to_60=float(np.mean((np.asarray(image_positive)>=.4)&(np.asarray(image_positive)<=.6))),
        absolute_mass_concentration={str(k):dict(mean=float(conc[:,j].mean()),median=float(np.median(conc[:,j]))) for j,k in enumerate(ks)},
        cancellation_ratio_quantiles=quant([r['cancellation_ratio'] for r in records]),
        completeness_abs_residual_quantiles=quant([abs(r['residual']) for r in records]),
        completeness_residual_over_l1_quantiles=quant([r['residual_over_l1'] for r in records]),
        completeness_delta_abs_quantiles=quant([abs(r['delta']) for r in records]),
        gold_model_sign_agreement={k:dict(agree=v[0],tokens=v[1],fraction=v[0]/v[1]) for k,v in targets.items()},
        groups=groups,tasks=tasks)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'per_question.json').write_text(json.dumps(records,indent=2)+'\n')
    (OUT/'per_image.json').write_text(json.dumps(images,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    clipped=normalized[np.abs(normalized)<=8]
    axes[0,0].hist(clipped,bins=160,color='#377eb8');axes[0,0].axvline(0,color='black',lw=1)
    axes[0,0].set(title='Signed attribution / per-image mean |IG| (zoom to +/-8)',xlabel='Normalized signed IG',ylabel='Token count')
    axes[0,1].hist(image_positive,bins=40,color='#4daf4a');axes[0,1].axvline(.5,color='black',ls='--')
    axes[0,1].set(title='Positive fraction per image occurrence',xlabel='Positive token fraction',ylabel='Image count')
    axes[1,0].plot(np.asarray(ks)*100,conc.mean(0)*100,'o-',label='Mean across images');axes[1,0].plot([0,50],[0,50],'--',color='gray',label='Uniform magnitude')
    axes[1,0].set(title='Concentration of absolute attribution',xlabel='Top tokens by |IG| (%)',ylabel='Fraction of total |IG| (%)');axes[1,0].legend()
    axes[1,1].scatter([t['positive_fraction']*100 for t in tasks],[t['delta_pp'] for t in tasks],s=[max(15,t['count']) for t in tasks],alpha=.65)
    axes[1,1].axhline(0,color='gray');axes[1,1].set(title='Task differences (dot size = question count)',xlabel='Pooled positive tokens (%)',ylabel='Gold50 - full accuracy (pp)')
    fig.tight_layout();fig.savefig(OUT/'distribution.png',dpi=180);fig.savefig(OUT/'distribution.pdf');plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
