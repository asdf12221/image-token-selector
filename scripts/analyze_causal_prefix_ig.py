"""Gold-sign variation for identical causal input prefixes ending at an image.

Grouping is by exact text segments and image paths, not hidden-state equality.
The causal-state conclusion is an architectural statement in exact arithmetic;
hardware/encoder batching differences are not measured by this diagnostic.
"""
import collections
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/causal-prefix-gold-sign-20261116'


def main():
    rows = [json.loads(s) for s in Path('/home/jingyue/icml2027/datasets/SpinBench/test.jsonl').read_text().splitlines() if s.strip()]
    buckets = collections.defaultdict(list)
    for index, row in enumerate(rows):
        parts = row['problem'].split('<image>')
        assert len(parts) == len(row['images'])+1
        attr = json.loads((ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{index:05d}.json').read_text())
        for j, score in enumerate(attr['scores']):
            key = (tuple(parts[:j+1]),tuple(row['images'][:j+1]),len(score))
            buckets[key].append(np.asarray(score)>0)
    report = dict(questions=len(rows),prefix_image_groups=len(buckets),
        grouping='Exact original problem text segments and all image paths through current image, plus current token count; excludes subsequent text/images.',
        interpretation='For a deterministic causal decoder with identical preceding visual features and prefix, corresponding image-position hidden states at every layer are identical in exact arithmetic. A selector using only that state cannot distinguish different later questions/targets; this does not constrain a selector also using later question states.',
        limitation='Group signatures verified from prompt construction, not tensorwise equality of all decoder states; BF16 encoder batching may introduce numerical differences. Majority ceilings are in-sample diagnostics, not held-out performance.',
        subsets={})
    for name, arrays in [('all',list(buckets.values())),('repeated_prefixes',[a for a in buckets.values() if len(a)>1])]:
        occurrences=positions=correct=switched=pair_disagree=pair_total=0
        for aa in arrays:
            a=np.stack(aa); m,n=a.shape; p=a.sum(0)
            occurrences+=m*n; positions+=n
            correct+=int(np.maximum(p,m-p).sum())
            switched+=int(((p>0)&(p<m)).sum())
            pair_disagree+=int((p*(m-p)).sum())
            pair_total+=m*(m-1)//2*n
        report['subsets'][name]=dict(prefix_groups=len(arrays),token_occurrences=occurrences,
            token_positions=positions,best_fixed_prefix_position_sign_accuracy=correct/occurrences,
            sign_switch_position_fraction=switched/positions,
            paired_sign_disagreement=pair_disagree/pair_total if pair_total else None)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
