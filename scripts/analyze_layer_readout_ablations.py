"""Check whether the trajectory verifier gain requires multiple layers."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/layer-readout-ablations-20261116'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat-folds', action='store_true')
    args = parser.parse_args()
    source = ROOT / 'results/learned-candidate-ig-selector-20261116'
    rows = json.loads((source / 'predictions.json').read_text())
    data = np.load(source / 'feature_matrix.npz')
    old_names = data['feature_names'].tolist()
    ci = [i for i, n in enumerate(old_names) if n.startswith('conf_')]
    xs, names = [], []
    for row in rows:
        r = json.loads((ROOT / f'results/layer-answer-readouts-20261116/rows/{row["row_index"]:05d}.json').read_text())
        zz = np.array([r['layers'][str(l)]['candidate_logits'] for l in range(32)])
        for c in range(len(row['letters'])):
            f = {}
            previous = None
            for layer, z in enumerate(zz):
                exp = np.exp(z - z.max())
                p = exp / exp.sum()
                centered = z - z.mean()
                for key, value in [('centered_logit', centered[c]), ('margin', z[c] - np.max(np.delete(z, c))),
                    ('probability', p[c]), ('rank', np.mean(z < z[c])), ('normalized_logit', centered[c] / max(z.std(), 1e-8)),
                    ('entropy', -(p * np.log(np.maximum(p, 1e-12))).sum()),
                    ('centered_change', centered[c] - previous[c] if previous is not None else 0.),
                    ('question_norm', r['layers'][str(layer)]['last_position_norm'])]:
                    f[f'layer_{layer}_{key}'] = value
                previous = centered
            if not names:
                names = list(f)
            xs.append([f[n] for n in names])
    x = np.column_stack([data['x'][:, ci], np.array(xs, dtype=np.float32)])
    names = [old_names[i] for i in ci] + names
    y, groups = data['labels'], data['groups']
    folds = list(GroupKFold(5).split(x, y, groups))
    weights = np.concatenate([np.full(len(r['letters']), 1 / len(r['letters'])) for r in rows])
    weights /= weights.mean()
    settings = {
        'final_only': [i for i, n in enumerate(names) if n.startswith('conf_') or (n.startswith('layer_31_') and not n.endswith('centered_change'))],
        'last8_layers': [i for i, n in enumerate(names) if n.startswith('conf_') or any(n.startswith(f'layer_{l}_') for l in range(24, 32))],
        'all_layers_without_norm': [i for i, n in enumerate(names) if not n.endswith('question_norm')],
    }
    if args.repeat_folds:
        cols = settings['all_layers_without_norm']
        settings = {f'group_shuffle_seed{seed}': cols for seed in (20261116, 20261117, 20261118)}
    result = dict(questions=len(rows), policy='Same fixed classifier and five shared-image-disjoint folds as trajectory verifier; these are feature ablations, not an untouched external test.', models={})
    for setting, cols in settings.items():
        if args.repeat_folds:
            seed = int(setting.split('seed')[-1])
            folds = list(GroupKFold(5, shuffle=True, random_state=seed).split(x, y, groups))
        oof = np.zeros(len(y))
        for train, test in folds:
            model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=7, min_samples_leaf=40,
                l2_regularization=5., learning_rate=.05, early_stopping=False, random_state=20261116)
            model.fit(x[train][:, cols], y[train], sample_weight=weights[train])
            oof[test] = model.predict_proba(x[test][:, cols])[:, 1]
        correct = gained = lost = 0
        for r in rows:
            prediction = r['letters'][int(oof[r['start']:r['end']].argmax())]
            ok, base = prediction == r['gold'], r['baseline_prediction'] == r['gold']
            correct += ok
            gained += ok and not base
            lost += base and not ok
        result['models'][setting] = dict(correct=int(correct), accuracy=correct / len(rows), gained=int(gained), lost=int(lost), delta_pp=100 * (gained - lost) / len(rows))
        print(setting, result['models'][setting], flush=True)
    output = ROOT / 'results/layer-readout-fold-robustness-20261116' if args.repeat_folds else OUT
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
