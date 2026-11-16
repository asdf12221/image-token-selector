"""Evaluate every-layer answer trajectories with image-disjoint supervision."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/learned-candidate-ig-selector-20261116'
READOUT = ROOT / 'results/layer-answer-readouts-20261116/rows'
OUT = ROOT / 'results/learned-layer-ig-selector-20261116'


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def main():
    paths = sorted(READOUT.glob('*.json'))
    assert len(paths) == 2739, f'Readout capture incomplete: {len(paths)}/2739'
    rows = json.loads((SOURCE / 'predictions.json').read_text())
    data = np.load(SOURCE / 'feature_matrix.npz')
    old_x, y, groups, old_names = data['x'], data['labels'], data['groups'], data['feature_names'].tolist()
    extra = []
    names = []
    stats = {str(l): dict(correct=0, original_wrong_correct=0, original_correct_wrong=0) for l in range(32)}
    original_wrong_ever_correct = original_correct_ever_wrong = 0
    for row, path in zip(rows, paths):
        read = json.loads(path.read_text())
        assert row['row_index'] == read['row_index'] and row['letters'] == read['letters']
        c = len(row['letters'])
        layer_z = np.array([read['layers'][str(l)]['candidate_logits'] for l in range(32)])
        by_candidate = []
        gold_index = row['letters'].index(row['gold'])
        baseline_correct = row['baseline_prediction'] == row['gold']
        predictions = layer_z.argmax(1)
        original_wrong_ever_correct += (not baseline_correct) and (predictions == gold_index).any()
        original_correct_ever_wrong += baseline_correct and (predictions != gold_index).any()
        for l in range(32):
            correct = predictions[l] == gold_index
            stats[str(l)]['correct'] += int(correct)
            stats[str(l)]['original_wrong_correct'] += int(not baseline_correct and correct)
            stats[str(l)]['original_correct_wrong'] += int(baseline_correct and not correct)
        for j in range(c):
            feature = {}
            prev = None
            for layer, z in enumerate(layer_z):
                p = softmax(z)
                centered = z - z.mean()
                feature[f'layer_{layer}_centered_logit'] = centered[j]
                feature[f'layer_{layer}_margin'] = z[j] - np.max(np.delete(z, j))
                feature[f'layer_{layer}_probability'] = p[j]
                feature[f'layer_{layer}_rank'] = float(np.mean(z < z[j]))
                feature[f'layer_{layer}_normalized_logit'] = centered[j] / max(z.std(), 1e-8)
                feature[f'layer_{layer}_entropy'] = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
                feature[f'layer_{layer}_centered_change'] = centered[j] - prev[j] if prev is not None else 0.
                feature[f'layer_{layer}_question_norm'] = read['layers'][str(layer)]['last_position_norm']
                prev = centered
            if not names:
                names = list(feature)
            assert names == list(feature)
            by_candidate.append([feature[n] for n in names])
        extra.extend(by_candidate)
    extra = np.asarray(extra, dtype=np.float32)
    assert len(extra) == len(old_x) and np.isfinite(extra).all()
    confidence_cols = [i for i, n in enumerate(old_names) if n.startswith('conf_')]
    folds = list(GroupKFold(5).split(old_x, y, groups))
    weights = np.concatenate([np.full(len(r['letters']), 1 / len(r['letters'])) for r in rows])
    weights /= weights.mean()
    result = dict(questions=len(rows), baseline_candidate_accuracy=float(np.mean([r['baseline_prediction'] == r['gold'] for r in rows])),
        policy='Candidate readouts collected without labels. Five-fold predictions isolate every transitively image-connected question. Correct answers enter training groups only; task, candidate letters and question IDs are absent from features.',
        warning='Exploratory same-benchmark supervised pilot; intermediate final-head readouts are uncalibrated, not measurements of a model actually exiting early.',
        intermediate_argmax=stats, oracle_original_wrong_ever_correct=int(original_wrong_ever_correct),
        oracle_original_correct_ever_wrong=int(original_correct_ever_wrong), models={})
    for setting, x, feature_names in [
        ('layer_readouts', np.column_stack([old_x[:, confidence_cols], extra]), [old_names[i] for i in confidence_cols] + names),
        ('ig_and_intervention', np.column_stack([old_x, extra]), old_names + names)]:
        oof = np.zeros(len(y))
        fold_reports = []
        for fold, (train, test) in enumerate(folds):
            assert not set(groups[train]) & set(groups[test])
            model = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=7, min_samples_leaf=40,
                l2_regularization=5., learning_rate=.05, early_stopping=False, random_state=20261116)
            model.fit(x[train], y[train], sample_weight=weights[train])
            oof[test] = model.predict_proba(x[test])[:, 1]
            fold_reports.append(dict(fold=fold, train_candidates=len(train), test_candidates=len(test)))
        correct = gained = lost = 0
        for row in rows:
            pp = oof[row['start']:row['end']]
            pred = row['letters'][int(pp.argmax())]
            ok = pred == row['gold']
            base_ok = row['baseline_prediction'] == row['gold']
            correct += ok
            gained += ok and not base_ok
            lost += base_ok and not ok
            row.setdefault('predictions', {})[setting] = dict(prediction=pred,
                probabilities=(pp / max(pp.sum(), 1e-12)).tolist(), correct=ok)
        result['models'][setting] = dict(correct=int(correct), accuracy=correct / len(rows), gained=int(gained), lost=int(lost),
            delta_pp=100 * (gained - lost) / len(rows), features=feature_names, folds=fold_reports)
        print(setting, {k: v for k, v in result['models'][setting].items() if k not in ('features', 'folds')}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    result['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / 'predictions.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
