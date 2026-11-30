from pathlib import Path
import json, collections
root=Path('results/multimodel-reordered-pre-ig-20261124')
ids=collections.defaultdict(dict)
totals=collections.Counter()
for panel in sorted(root.glob('*/scores')):
 for task in sorted(panel.iterdir()):
  if not task.is_dir(): continue
  counts=[0]*7
  for f in sorted(task.glob('*.json')):
   r=json.loads(f.read_text()); order=r['permutation']; k='ABCDEF'
   assert sorted(order)==list(range(len(order))) and order!=sorted(order)
   assert k[order[k.index(r['reordered_gold'])]]==r['gold']
   sig=(r['gold'],tuple(order)); assert ids[task.name].setdefault(r['row'],sig)==sig
   assert all(a==b//2 for a,b in zip(r['kept_counts'],r['patches'],strict=True))
   a,b=(r['conditions'][x] for x in ('full','mean'))
   for z in (a,b):
    for m,field in [('strict_correct','letter'),('exact_correct','exact_letter')]:
     assert z[m]==(z[field]==r['reordered_gold'])
   counts[0]+=1
   for i,m in enumerate(('strict_correct','exact_correct'),1): counts[i]+=int(b[m])-int(a[m])
   if not (a['truncated'] or b['truncated']):
    counts[3]+=1;counts[4]+=int(b['exact_correct'])-int(a['exact_correct'])
   counts[5]+=int(b['exact_correct'] and not a['exact_correct'])
   counts[6]+=int(a['exact_correct'] and not b['exact_correct'])
  print(panel.parent.name,task.name,*counts,flush=True)
