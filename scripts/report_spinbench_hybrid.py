import json
from pathlib import Path

root = Path('results/spinbench-q35-hybrid')
scopes = ('full_attention','linear_attention','both')
rows = {}
for scope in scopes:
    path = root/scope/'Qwen3.5-9B'/'scores'/'spinbench'
    rows[scope] = {f.stem:json.loads(f.read_text()) for f in path.glob('*.json')}
common = sorted(set.intersection(*(set(v) for v in rows.values())))
print('completed', {s:len(v) for s,v in rows.items()},'matched',len(common))
for key in common:
    ref = rows[scopes[0]][key]
    for scope in scopes:
        d = rows[scope][key]
        assert d['scope']==scope
        assert (ref['permutation'],ref['reordered_gold'])==(d['permutation'],d['reordered_gold'])
        assert ref['conditions']['full']==d['conditions']['full'], (scope,key,'baseline')
        assert ref['conditions']['flow']['blocked_indices_per_moved_image']==d['conditions']['flow']['blocked_indices_per_moved_image'], (scope,key,'mask')
for scope in scopes:
    pairs=[rows[scope][key]['conditions'] for key in common]
    before=sum(d['full']['exact_correct'] for d in pairs)
    after=sum(d['flow']['exact_correct'] for d in pairs)
    trunc=sum(d['full']['truncated'] or d['flow']['truncated'] for d in pairs)
    print(scope,before,after,'truncated_pairs',trunc)
from math import comb
for scope in scopes:
    pairs=[rows[scope][k]['conditions'] for k in common]
    wins=sum(p['flow']['exact_correct'] and not p['full']['exact_correct'] for p in pairs)
    losses=sum(p['full']['exact_correct'] and not p['flow']['exact_correct'] for p in pairs)
    n=wins+losses
    print(scope,'wins/losses',wins,losses,'paired_p',min(1,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n))
if common:
    from paired_answer import read_answer
    old_root=Path('results/multimodel-reordered-pre-ig-20261124/Qwen3.5-9B/scores/spinbench')
    old_total=base_changes=mean_wins=mean_losses=0
    for key in common:
        d=json.loads((old_root/(key+'.json')).read_text())
        baseline=rows[scopes[0]][key]
        assert d['permutation']==baseline['permutation'] and d['reordered_gold']==baseline['reordered_gold']
        base_changes+=d['conditions']['full']['prediction']!=baseline['conditions']['full']['prediction']
        r=d['conditions']['mean']
        letters='ABCD'[:len(d['permutation'])]
        prev_mean=read_answer(r['prediction'],r['truncated'],letters,None)==d['reordered_gold']
        old_total+=prev_mean
        combined=rows['both'][key]['conditions']['flow']['exact_correct']
        mean_wins+=prev_mean and not combined
        mean_losses+=combined and not prev_mean
    print('previous_mean_correct',old_total,'baseline_text_differences',base_changes)

    print('previous mean versus both wins/losses',mean_wins,mean_losses)
