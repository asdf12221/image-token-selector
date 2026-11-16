"""Measure the difference between full-path IG sums and actual subset effects."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ig-mask-additivity-20261116'


def main():
    values = {}
    for index in range(2739):
        row = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        wrong_path = ROOT / f'results/ig-gold-wrong-confidence-20261103/wrong_attributions/{index:05d}.json'
        if not wrong_path.exists():
            wrong_path = ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/model/{index:05d}.json'
        attrs = {
            'gold': json.loads((ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{index:05d}.json').read_text()),
            'wrong': json.loads(wrong_path.read_text())}
        for cond in row['conditions']:
            mode = cond['target']
            attr = attrs[mode]
            target = cond['target_option']
            assert attr['target_option'] == target
            retained_sum = sum(np.asarray(a)[check['kept_indices']].sum() for a, check in zip(attr['scores'], cond['checks']))
            predicted = attr['score_mean_baseline'] + retained_sum
            measured = cond['option_logits'][target]
            # Compare also to the complete-path 100% endpoint numerical error.
            full_error = attr['score_mean_baseline'] + attr['ig_sum'] - attr['score_original']
            values.setdefault(f'{mode}_keep{cond["keep_percent"]}', []).append([predicted, measured, full_error, attr['score_mean_baseline']])
    report = dict(questions=2739,
        policy='Offline diagnostic of historical gold/wrong-target masks; not a proposed gold-free selector.',
        identity='IG completeness controls sum_i A_i = z(full)-z(mean), not sum_{i in mask} A_i = z(mask)-z(mean). Full-path and masked-path gradients generally differ.',
        methods={})
    for key, rows in values.items():
        a = np.array(rows)
        report['methods'][key] = dict(examples=len(a), mean_abs_subset_logit_error=float(np.abs(a[:,0]-a[:,1]).mean()),
            median_abs_subset_logit_error=float(np.median(np.abs(a[:,0]-a[:,1]))),
            mean_abs_full_path_completeness_error=float(np.abs(a[:,2]).mean()),
            predicted_measured_correlation=float(np.corrcoef(a[:,0], a[:,1])[0,1]),
            predicted_measured_gain_sign_agreement=float(np.mean((a[:,0]>a[:,3]) == (a[:,1]>a[:,3]))))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
