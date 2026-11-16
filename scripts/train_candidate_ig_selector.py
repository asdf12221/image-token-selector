"""Image-disjoint out-of-fold answer verifier from label-free IG statistics.

Labels supervise training only. No task names, answer letters, question IDs,
gold probabilities, or correctness flags enter features. Candidate features
are equivariant to renaming candidate indices.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from scripts.analyze_candidate_ig_structure import candidate_scores
from scripts.analyze_positive_ig_activations import image_components

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/learned-candidate-ig-selector-20261116'


def features_for_row(index):
    paired = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
    trial = json.loads((ROOT / f'results/all-answer-ig-confidence-20261106/rows/{index:05d}/result.json').read_text())
    letters = paired['letters']
    original = paired['baseline_full']['option_probabilities']
    mean_probs = paired['baseline_all_mean']['option_probabilities']
    ss, candidates = candidate_scores(index, letters, original, return_candidates=True)
    p = np.array([original[c] for c in letters])
    common = np.concatenate([s['common'] for s in ss])
    entropy = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
    x = []
    for c in letters:
        a = np.concatenate(candidates[c])
        b = a - common
        l1 = max(float(np.abs(a).sum()), 1e-12)
        def cos(v, w):
            return float(np.dot(v, w) / max(np.linalg.norm(v) * np.linalg.norm(w), 1e-12))
        feat = dict(conf_probability=original[c], conf_log_probability=np.log(max(original[c], 1e-12)),
            conf_probability_rank=float((p < original[c]).mean()), conf_gap=original[c] - max(original[d] for d in letters if d != c),
            conf_entropy=entropy, conf_max_probability=float(p.max()), conf_choices=len(letters))
        feat.update(ig_mean_baseline_probability=mean_probs[c], ig_original_minus_mean_probability=original[c] - mean_probs[c],
            ig_token_count=len(a), ig_image_count=len(ss), ig_signed_mean=float(a.mean()), ig_abs_mean=float(np.abs(a).mean()),
            ig_positive_fraction=float((a > 0).mean()), ig_positive_mass_fraction=float(np.maximum(a, 0).sum() / l1),
            ig_cancellation=1 - abs(float(a.sum())) / l1, ig_cosine_common=cos(a, common),
            ig_common_energy_ratio=float(np.linalg.norm(common) / max(np.linalg.norm(a), 1e-12)),
            ig_contrast_abs_mean=float(np.abs(b).mean()), ig_contrast_positive_fraction=float((b > 0).mean()),
            ig_contrast_cosine_common=cos(b, common), ig_q01=float(np.quantile(a, .01)), ig_q50=float(np.median(a)),
            ig_q99=float(np.quantile(a, .99)), ig_max=float(a.max()), ig_min=float(a.min()))
        order = np.sort(np.abs(a))[::-1]
        for ratio in (.05, .1, .25, .5):
            feat[f'ig_abs_top{ratio}'] = float(order[:max(1, int(np.ceil(len(a) * ratio)))].sum() / l1)
        for prefix, arrays in [('raw', candidates[c]), ('contrast', [np.asarray(v) - s['common'] for v, s in zip(candidates[c], ss)])]:
            stats = np.array([[np.mean(v), np.mean(np.abs(v)), np.mean(np.asarray(v) > 0)] for v in arrays])
            for j, name in enumerate(('signed_mean', 'abs_mean', 'positive_fraction')):
                feat[f'ig_image_{prefix}_{name}_mean'] = float(stats[:, j].mean())
                feat[f'ig_image_{prefix}_{name}_std'] = float(stats[:, j].std())
        for percent in (10, 25, 50, 75):
            interventions = [v for v in trial['conditions'] if v['keep_percent'] == percent]
            own = next(v for v in interventions if v['target_option'] == c)
            values = [v['target_probability'] for v in interventions]
            feat[f'intervention_{percent}_own_probability'] = own['target_probability']
            feat[f'intervention_{percent}_full_vocabulary_probability'] = own['target_full_vocabulary_probability']
            feat[f'intervention_{percent}_gain'] = own['target_probability'] - original[c]
            feat[f'intervention_{percent}_own_rank'] = float(np.mean(np.array(values) < own['target_probability']))
            feat[f'intervention_{percent}_other_max'] = max(v for v in values if v != own['target_probability']) if any(v != own['target_probability'] for v in values) else own['target_probability']
        x.append(feat)
    return letters, x, paired['gold'], paired['baseline_full']['predicted_option']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = [json.loads(s) for s in Path('/home/jingyue/icml2027/datasets/SpinBench/test.jsonl').read_text().splitlines() if s.strip()]
    components = image_components(dataset)
    features, labels, groups, rows = [], [], [], []
    for index in range(len(dataset)):
        letters, vectors, gold, base = features_for_row(index)
        start = len(features)
        features.extend(vectors)
        labels.extend(c == gold for c in letters)
        groups.extend([components[index]] * len(letters))
        rows.append(dict(row_index=index, letters=letters, gold=gold, baseline_prediction=base, start=start, end=len(features)))
    names = list(features[0])
    assert all(list(r) == names for r in features)
    x = np.array([[r[n] for n in names] for r in features], dtype=np.float32)
    y, groups = np.array(labels), np.array(groups)
    assert np.isfinite(x).all()
    weights = np.concatenate([np.full(len(r['letters']), 1 / len(r['letters'])) for r in rows])
    weights /= weights.mean()
    folds = list(GroupKFold(5).split(x, y, groups))
    oof = {}
    summaries = {}
    for setting, prefixes in [('confidence_only', ('conf_',)), ('ig_geometry', ('conf_', 'ig_')), ('ig_and_intervention', ('conf_', 'ig_', 'intervention_'))]:
        cols = [i for i, n in enumerate(names) if n.startswith(prefixes)]
        predictions = np.zeros(len(y))
        fold_reports = []
        for fold, (train, test) in enumerate(folds):
            assert not set(groups[train]) & set(groups[test])
            model = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7, min_samples_leaf=40,
                l2_regularization=5., learning_rate=.05, early_stopping=False, random_state=20261116)
            model.fit(x[train][:, cols], y[train], sample_weight=weights[train])
            predictions[test] = model.predict_proba(x[test][:, cols])[:, 1]
            fold_reports.append(dict(fold=fold, train_candidates=len(train), test_candidates=len(test),
                train_binary_accuracy=float(model.score(x[train][:, cols], y[train])), test_binary_accuracy=float(model.score(x[test][:, cols], y[test]))))
        correct = gained = lost = 0
        for row in rows:
            pp = predictions[row['start']:row['end']]
            pred = row['letters'][int(pp.argmax())]
            ok = pred == row['gold']
            baseline_ok = row['baseline_prediction'] == row['gold']
            correct += ok
            gained += ok and not baseline_ok
            lost += baseline_ok and not ok
            row.setdefault('predictions', {})[setting] = dict(prediction=pred,
                probabilities=(pp / max(pp.sum(), 1e-12)).tolist(), correct=ok)
        summaries[setting] = dict(correct=int(correct), accuracy=correct / len(rows), gained=int(gained), lost=int(lost),
            delta_pp=100 * (gained - lost) / len(rows), features=[names[i] for i in cols], folds=fold_reports)
        oof[setting] = predictions
        print(setting, {k: v for k, v in summaries[setting].items() if k not in ('features', 'folds')}, flush=True)
    baseline_correct = sum(r['baseline_prediction'] == r['gold'] for r in rows)
    summary = dict(questions=len(rows), candidate_examples=len(features), connected_image_components=len(set(components)),
        baseline_candidate_correct=baseline_correct, baseline_candidate_accuracy=baseline_correct / len(rows),
        label_policy='Supervised training uses candidate correctness from training groups. Every question and all transitively image-connected questions are excluded from its prediction fold. No question ID, task, candidate letter, gold probability or correctness enters features.',
        warning='Exploratory 5-fold out-of-fold pilot on SpinBench; not a new external test set. Answer candidate argmax accuracy is distinct from free-generation accuracy and mask quality.',
        models=summaries)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'predictions.json').write_text(json.dumps(rows, indent=2) + '\n')
    np.savez_compressed(OUT / 'feature_matrix.npz', x=x, labels=y, groups=groups, feature_names=np.array(names))


if __name__ == '__main__':
    main()
