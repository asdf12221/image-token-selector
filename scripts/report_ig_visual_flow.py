"""Compare matched full-image, mean-replacement and visual attention runs."""
import json
from pathlib import Path
from collections import Counter

root = Path('results/ig-visual-flow-50')
old = Path('results/cross-architecture-pre-ig-paired')
differences = json.loads((old/'answer-audit-differences.json').read_text())
audit = {(d['model'],d['task'],d['row'],d['condition']):d['new'] for d in differences}
for model in sorted(root.iterdir()):
    if not model.is_dir(): continue
    for dataset in sorted((model/'scores').glob('*/')):
        counts = Counter()
        for f in dataset.glob('*.json'):
            row = json.loads(f.read_text())
            full,flow = (row['conditions'][c] for c in ('full','flow'))
            counts['full'] += full['exact_correct']
            counts['flow'] += flow['exact_correct']
            counts['n'] += 1
            ref_path = old/model.name/'scores'/dataset.name/f.name
            if not ref_path.is_file():
                continue
            counts['audited_mean_pairs'] += 1
            ref = json.loads(ref_path.read_text())
            assert all(row[k]==ref[k] for k in ('row','gold','permutation','reordered_gold')), f
            key = (model.name,dataset.name,row['row'])
            def audited(cond):
                letter = audit.get((*key,cond),ref['conditions'][cond]['exact_letter'])
                return letter==row['reordered_gold']
            counts['baseline_changes'] += full['prediction']!=ref['conditions']['full']['prediction']
            counts['baseline_score_changes'] += full['exact_correct']!=audited('full')
            counts['mean'] += audited('mean')
        if counts['n']: print(model.name,dataset.name,dict(counts),flush=True)
