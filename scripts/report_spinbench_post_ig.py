from collections import Counter
from pathlib import Path
import json
from math import comb
from paired_answer import read_answer
root=Path('results/spinbench-q35-hybrid')
key=Path('Qwen3.5-9B/scores/spinbench')
source=Path('results/multimodel-reordered-pre-ig-20261124')/key
cnt=Counter()
for f in sorted((root/'post_ig_mean'/key).glob('*.json')):
    d=json.loads(f.read_text())
    p=json.loads((source/f.name).read_text())
    assert d['gold']==p['gold'] and d['permutation']==p['permutation'] and d['reordered_gold']==p['reordered_gold']
    post=d['conditions']['post_mean']
    full=d['conditions']['full']
    old=p['conditions']['mean']
    pre=read_answer(old['prediction'],old['truncated'],'ABCD'[:len(d['permutation'])],None)==p['reordered_gold']
    cnt['rows']+=1
    cnt['prior_baseline_text_diff']+=p['conditions']['full']['prediction']!=full['prediction']
    cnt['hybrid_baseline_text_diff']+=not d['baseline_text_matches']
    cnt['post']+=post['exact_correct']
    cnt['pre']+=pre
    cnt['baseline']+=full['exact_correct']
    cnt['post_trunc']+=post['truncated']
    cnt['baseline_trunc']+=full['truncated']
    for label,other in [('baseline',full['exact_correct']),('pre',pre)]:
        cnt[label+'_wins']+=post['exact_correct'] and not other
        cnt[label+'_losses']+=other and not post['exact_correct']
print(dict(cnt))
for label in ('baseline','pre'):
    w,l=cnt[label+'_wins'],cnt[label+'_losses']
    print(label,'paired p',min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)))
