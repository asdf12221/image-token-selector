"""Inventory local labels and task metadata without invoking a model."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import evaluation.protocols as p
p.ROOT=Path('/home/jingyue/icml2027')

out=ROOT/'results/cross-task-image-shuffle-20261116'
out.mkdir(parents=True,exist_ok=True)
tasks=['cv_bench','mmvp','blink','embspatial','mmsi_bench','spinbench',
       'mindcube_tinybench','ssi_bench','spacecast','multihopspatial','3dsrbench']
report={}
for task in tasks:
    try:
        rows=p.load_rows(task)
        fields={}
        for key in rows[0]:
            if any(w in key.lower()for w in ['image','bytes','prompt','question','answer','response','bbox']):continue
            values=[]
            for r in rows:
                v=r.get(key)
                if isinstance(v,(str,int,float,list)) and len(str(v))<180:values.append(json.dumps(v,ensure_ascii=False))
            count=Counter(values)
            if len(count)<=80:fields[key]=dict(count)
        if task=='spinbench':fields['metadata.task_type']=dict(Counter(r['metadata']['task_type']for r in rows))
        report[task]=dict(count=len(rows),keys=list(rows[0]),fields=fields)
        print(task,len(rows),json.dumps(fields,ensure_ascii=False),flush=True)
        del rows
    except Exception as e:
        report[task]=dict(error=repr(e));print(task,repr(e),flush=True)
    (out/'inventory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
