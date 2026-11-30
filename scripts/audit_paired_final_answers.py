import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import run_multimodel_reordered_pre_ig as base

root = Path('results/cross-architecture-pre-ig-paired')
models = sorted(p.parent.name for p in root.glob('*/scores') if any(p.glob('*/*.json')))
base.p.ROOT = base.RESOURCE

from paired_answer import read_answer

diffs=[]
for task in base.TASKS:
    samples = {m:{int(f.stem):json.loads(f.read_text()) for f in (root/m/'scores'/task).glob('*.json')} for m in models}
    indices=set(samples[models[0]])
    assert all(set(rows)==indices for rows in samples.values())
    assert len(indices)==(300 if task=='mmvp' else 128)
    counts=defaultdict(Counter)
    for i,row in enumerate(base.dataset(task)[1]):
        if i not in indices: continue
        _,order,letters,gold,_,opts=base.choices(task,row,i)
        assert sorted(order)==list(range(len(letters)))
        answer=letters[order.index(letters.index(gold))]
        for m in models:
            d=samples[m][i]
            assert (d['row'],d['gold'],d['permutation'],d['reordered_gold'])==(i,gold,order,answer)
            for cond,r in d['conditions'].items():
                proposed=read_answer(r['prediction'],r['truncated'],letters,opts)
                assert r['exact_correct']==(r['exact_letter']==answer)
                counts[m][cond]+=proposed==answer
                counts[m][cond+'old']+=r['exact_correct']
                if proposed!=r['exact_letter']:
                    diffs.append(dict(model=m,task=task,row=i,condition=cond,old=r['exact_letter'],new=proposed,options=opts,text=r['prediction'],gold=answer))
        if i==max(indices): break
    for m,v in counts.items():
        print(task,m,len(indices),v['fullold'],v['meanold'],v['full'],v['mean'],flush=True)
(root/'answer-audit-differences.json').write_text(json.dumps(diffs,ensure_ascii=False,indent=2))
print('DIFFS',len(diffs))
for d in diffs[:30]:print(d['task'],d['old'],d['new'],repr(d['text'][-165:]),flush=True)
