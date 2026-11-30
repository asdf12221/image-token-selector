from collections import Counter
from math import comb
import json
from pathlib import Path
from paired_answer import read_answer

root = Path('results/spinbench-cross-post-ig')
old = Path('results/cross-architecture-pre-ig-paired')
reference_ids = {p.name for p in (old/'Qwen3-VL-2B-Instruct/scores/spinbench').glob('*.json')}
assert len(reference_ids)==128
for m in sorted(root.iterdir()):
    if not m.is_dir(): continue
    count=Counter()
    files=list((m/'scores/spinbench').glob('*.json'))
    assert {f.name for f in files} <= reference_ids
    for f in files:
        row=json.loads(f.read_text())
        prior=json.loads((old/m.name/'scores/spinbench'/f.name).read_text())
        assert all(row[k]==prior[k] for k in ('row','gold','permutation','reordered_gold'))
        assert all(k==n//2 for k,n in zip(row['kept_counts'],row['patches'],strict=True))
        letters='ABCD'[:len(row['permutation'])]
        def correct(r):
            return read_answer(r['prediction'],r['truncated'],letters,None)==row['reordered_gold']
        base,post=(row['conditions'][k] for k in ('full','post_mean'))
        assert correct(post)==post['exact_correct'] and correct(base)==base['exact_correct']
        pre=correct(prior['conditions']['mean'])
        count['n']+=1
        count['baseline']+=correct(base)
        count['pre']+=pre
        count['post']+=correct(post)
        count['baseline_changed']+=base['prediction']!=prior['conditions']['full']['prediction']
        count['post_trunc']+=post['truncated']
        for k,b in [('baseline',correct(base)),('pre',pre)]:
            count[k+'_wins']+=correct(post) and not b
            count[k+'_losses']+=b and not correct(post)
    print(m.name,dict(count),flush=True)
    for k in ('baseline','pre'):
        w,l=count[k+'_wins'],count[k+'_losses']
        print(k,'p',min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)))
