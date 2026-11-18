"""Select SpinBench holdout rows using only image and scene identity, not accuracy."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_pre_ig_speed import PLAN, RESOURCE, read, sha, write_json
from scripts.report_cross_task_image_shuffle import components

def scene_keys(meta):
    dataset=meta.get('dataset_type')
    keys=[]
    if dataset=='infinigen' and meta.get('group_id') is not None:
        keys.append('infinigen-group:'+str(meta['group_id']))
    if dataset in ('cars','faces','abo','infinigen') and meta.get('object_id') is not None:
        keys.append(dataset+'-source:'+str(meta['object_id']))
    return keys

def main():
    import json
    import random
    from PIL import Image
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/pre-ig-speed-20261118/holdout_plan.json')
    args=parser.parse_args()
    data=RESOURCE/'datasets/SpinBench/test.jsonl'
    rows=[json.loads(l) for l in data.read_text().splitlines()]
    plan={r['row_index'] for r in read(PLAN)['plan']}
    @lru_cache(None)
    def hashed(rel):
        with Image.open(RESOURCE/'datasets/SpinBench'/rel) as raw:
            im=raw.convert('RGB')
            return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
    labels=components([dict(image_hashes=[hashed(p) for p in r['images']],
                            scene_hints=scene_keys(r['metadata'])) for r in rows])
    excluded={labels[i] for i in plan}
    candidates=[i for i,g in enumerate(labels) if g not in excluded]
    counts=Counter(rows[i]['metadata'].get('dataset_type','other') for i in candidates)
    random.Random(20261118).shuffle(candidates)
    picked=candidates[:64]
    assert len(picked)==len(set(picked)) and not (set(picked)&plan)
    write_json(args.output,dict(plan=picked,eligible=len(candidates),eligible_by_dataset=dict(counts),
        dataset_sha256=sha(data),exploratory_plan_sha256=sha(PLAN),
        scene_isolation='Connected components across all SpinBench rows using decoded RGB pixel hash and available source identity (dataset/object_id and Infinigen group_id). Original main-object identities only; no universal scene IDs. Seed 20261118; scores not used.'))
    print('Holdout eligible:',len(candidates),dict(counts),'selected:',len(picked))

if __name__=='__main__':main()
