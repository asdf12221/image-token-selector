"""Summarize paired reordered full-image versus mean-replacement predictions."""
import argparse
import json
from pathlib import Path
import numpy as np

TASKS={'spinbench':128,'cv_bench':128,'embspatial':128,'blink':128,'mmvp':300,'3dsrbench':128}

def summarize(rows,key):
    full,mean=np.array([[r['conditions'][label][key] for r in rows] for label in ('full','mean')],dtype=int)
    delta=mean-full
    rng=np.random.default_rng(20261124)
    draws=rng.choice(delta,size=(5000,len(delta)),replace=True).mean(axis=1)
    low,high=np.quantile(draws,[.025,.975])*100
    return (f'{full.mean()*100:.2f}% → {mean.mean()*100:.2f}%',
            f'{100*delta.mean():+.2f} [{low:+.2f}, {high:+.2f}]',
            f'{(delta==1).sum()}/{(delta==-1).sum()}')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    args=ap.parse_args()
    out=args.directory
    lines=['# Reordered pre-projector Gold-IG mean replacement','',
           '128 fixed-seed examples per benchmark, with all 300 MMVP questions. All models receive the same selected rows and permutations. Accuracy is per question. Intervals are paired question bootstrap intervals. Predictions use a 256-token limit. Gold-IG uses the original-order gold label.','',
           '| Model | Task | Done | Strict accuracy | Strict gain pp (95% CI) | Exact accuracy | Exact gain pp (95% CI) | Corrected / regressed (exact) | Truncated full / mean |',
           '|---|---|---:|---|---|---|---|---:|---:|']
    panels=sorted(out.glob('*/scores'))
    for model in panels:
        for task,expected in TASKS.items():
            rows=[json.loads(p.read_text()) for p in sorted((model/task).glob('[0-9]*.json'))]
            if rows:
                strict,strict_delta,_=summarize(rows,'strict_correct')
                exact,exact_delta,flips=summarize(rows,'exact_correct')
                trunc='/'.join(str(sum(r['conditions'][k]['truncated'] for r in rows)) for k in ('full','mean'))
                cells=(strict,strict_delta,exact,exact_delta,flips,trunc)
            else:
                cells=('—',)*6
            lines.append('| '+' | '.join((model.parent.name,task,f'{len(rows)}/{expected}',*cells))+' |')
    dest=out/'report.md'
    temp=dest.with_suffix('.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(dest)

if __name__=='__main__':
    main()
