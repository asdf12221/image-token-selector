import json
import sys
from pathlib import Path
import run_multimodel_reordered_pre_ig as base

model_name='Qwen3.5-9B'
task='spinbench'
root=Path('results/spinbench-q35-hybrid')
ref=root/'full_attention'/model_name/'scores'/task
dest=root/'post_ig_mean'/model_name/'scores'/task
dest.mkdir(parents=True,exist_ok=True)
shard=int(sys.argv[1])
files=sorted(ref.glob('*.json'))
assert 0<=shard<4 and len(files)==128
selected={int(p.stem):p for p in files[shard::4]}
base.p.ROOT=base.RESOURCE
model,tok,prepare=base.load(model_name)
for i,row in enumerate(base.dataset(task)[1]):
    if i not in selected: continue
    target=dest/selected[i].name
    if target.exists(): continue
    result=base.measure(model,tok,prepare,task,row,i,post=True)
    orig=json.loads(selected[i].read_text())
    assert result['permutation']==orig['permutation'] and result['reordered_gold']==orig['reordered_gold']
    assert all(k==n//2 for k,n in zip(result['kept_counts'],result['patches'],strict=True))
    result['baseline_text_matches']=result['conditions']['full']['prediction']==orig['conditions']['full']['prediction']
    base.write_json(target,result)
    print(i,flush=True)
    if i==max(selected): break
