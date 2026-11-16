"""Audit mask provenance and report paired image-cluster uncertainty."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from scipy.stats import binomtest

from scripts.analyze_candidate_ig_structure import candidate_scores
from scripts.analyze_positive_ig_activations import image_components

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/layer-readout-ig-mask-full-20261116'


def main():
    paths = sorted((OUT / 'rows').glob('*.json'))
    assert len(paths) == 2739
    records = [json.loads(p.read_text()) for p in paths]
    assert [r['row_index'] for r in records] == list(range(2739))
    contrast_paths = sorted((ROOT / 'results/contrast-ig-mask-full-20261116/rows').glob('*.json'))
    contrast_records = [json.loads(p.read_text()) for p in contrast_paths] if len(contrast_paths) == 2739 else None
    if contrast_records is not None:
        assert [r['row_index'] for r in contrast_records] == list(range(2739))
    predictions_path = ROOT / 'results/learned-layer-ig-selector-20261116/predictions.json'
    predictions = json.loads(predictions_path.read_text())
    manifest = json.loads((OUT / 'manifest.json').read_text())
    assert hashlib.sha256(predictions_path.read_bytes()).hexdigest() == manifest['supervised_training']['source_sha256']
    dataset = [json.loads(s) for s in Path('/home/jingyue/icml2027/datasets/SpinBench/test.jsonl').read_text().splitlines() if s.strip()]
    components = np.asarray(image_components(dataset))
    data = np.load(ROOT / 'results/learned-candidate-ig-selector-20261116/feature_matrix.npz')
    groups = data['groups']
    for row, component in zip(predictions, components):
        assert (groups[row['start']:row['end']] == component).all()
    row_folds = np.full(2739, -1)
    for fold, (train, test) in enumerate(GroupKFold(5).split(data['x'], data['labels'], groups)):
        assert not set(groups[train]) & set(groups[test])
        test_groups = set(groups[test])
        for index, component in enumerate(components):
            if component in test_groups:
                assert row_folds[index] == -1
                row_folds[index] = fold
    assert (row_folds >= 0).all()
    unchanged_target, unchanged_prediction, changed_target = 0, 0, 0
    unchanged_mask_exact = unchanged_score_exact = 0
    duplicate_max_score_difference = 0.
    differing_prediction_indices = []
    target_correct = np.zeros(2739, dtype=bool)
    for index, (record, learned) in enumerate(zip(records, predictions)):
        assert learned['row_index'] == index
        letters = learned['letters']
        pp = np.asarray(learned['predictions']['layer_readouts']['probabilities'])
        target = letters[int(pp.argmax())]
        assert target == learned['predictions']['layer_readouts']['prediction']
        paired = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        shared, vectors = candidate_scores(index, letters, paired['baseline_full']['option_probabilities'], return_candidates=True)
        expected = [np.argsort(-np.asarray(v), kind='stable')[:len(v)//2].tolist() for v in vectors[target]]
        result = record['conditions']['learned_hard_top50']
        assert result['kept_indices'] == expected, index
        for keep, n in zip(expected, record['counts']):
            assert len(keep) == len(set(keep)) == n//2
        if contrast_records is not None:
            contrast = contrast_records[index]['conditions']['learned_contrast50']
            expected_contrast = [np.argsort(-(np.asarray(v)-s['common']), kind='stable')[:len(v)//2].tolist() for v,s in zip(vectors[target],shared)]
            assert contrast['target'] == target and contrast['kept_indices'] == expected_contrast
        target_correct[index] = target == paired['gold']
        if target == learned['baseline_prediction']:
            unchanged_target += 1
            unchanged_prediction += result['prediction'] == record['conditions']['model50_historical']['prediction']
            historical = record['conditions']['model50_historical']
            unchanged_mask_exact += all(set(m)==set(c['kept_indices']) for m,c in zip(expected,historical['checks']))
            unchanged_score_exact += result['score']['correct'] == historical['score']['correct']
            if result['prediction'] != historical['prediction']:
                differing_prediction_indices.append(index)
            cached_model = json.loads((ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/model/{index:05d}.json').read_text())
            duplicate_max_score_difference = max(duplicate_max_score_difference,max(float(np.abs(np.asarray(a)-np.asarray(b)).max()) for a,b in zip(vectors[target],cached_model['scores'])))
        else:
            changed_target += 1
        if record.get('reused_from'):
            assert hashlib.sha256(Path(record['reused_from']).read_bytes()).hexdigest() == record['reused_sha256']
    names = ('full_historical', 'model50_historical', 'learned_hard_top50', 'gold_positive_historical_oracle')
    scores = {name: np.asarray([r['conditions'][name]['score']['correct'] for r in records], dtype=bool) for name in names}
    if contrast_records is not None:
        scores['learned_contrast50'] = np.asarray([r['conditions']['learned_contrast50']['score']['correct'] for r in contrast_records], dtype=bool)
    base = scores['full_historical']
    _, group_inverse = np.unique(components, return_inverse=True)
    group_sizes = np.bincount(group_inverse)
    rng = np.random.default_rng(20261116)
    # Resample shared-image connected components, preserving their unequal sizes.
    samples = rng.integers(0, len(group_sizes), size=(5000, len(group_sizes)))
    denominators = group_sizes[samples].sum(1)

    def paired(a, b):
        delta = a.astype(int)-b.astype(int)
        group_sums = np.bincount(group_inverse, weights=delta)
        bootstrap = 100*group_sums[samples].sum(1)/denominators
        gained, lost = int((a & ~b).sum()), int((~a & b).sum())
        return dict(gained=gained, lost=lost, delta_pp=float(100*delta.mean()),
            image_cluster_bootstrap_ci95_pp=np.quantile(bootstrap,[.025,.975]).tolist(),
            question_independent_mcnemar_p_descriptive=float(binomtest(gained, gained+lost).pvalue) if gained+lost else 1.)

    result = dict(questions=2739, image_connected_groups=len(group_sizes), mask_provenance_exact=True,
        selected_indices_unique_and_budget_exact=True, image_disjoint_folds_verified=True,
        unchanged_target_questions=unchanged_target, unchanged_target_prediction_exact=unchanged_prediction,
        unchanged_target_mask_exact=unchanged_mask_exact, unchanged_target_correctness_exact=unchanged_score_exact,
        duplicate_target_cache_max_absolute_ig_difference=duplicate_max_score_difference,
        unchanged_target_differing_prediction_indices=differing_prediction_indices,
        numerical_control_note='Candidate cache lookup prioritizes the gold-named cache by target metadata; independently collected model-target cache may have small numerical IG differences for the same target and occasionally different masks. This is not a target-choice difference.',
        changed_target_questions=changed_target, target_candidate_correct=int(target_correct.sum()),
        warning='Bootstrap covers correlated image reuse, not adaptive method selection or external distribution shift. OOF train/test image groups isolated; same-benchmark exploratory analysis.',
        comparisons={name: paired(value,base) for name,value in scores.items()},
        learned_vs_model50=paired(scores['learned_hard_top50'], scores['model50_historical']),
        learned_mask_vs_readout_choice=paired(scores['learned_hard_top50'],target_correct),
        fold_results=[], task_results={}, target_conditioned={})
    result['comparisons']['readout_choice'] = paired(target_correct,base)
    if contrast_records is not None:
        result['contrast_mask_provenance_exact'] = True
        result['contrast_vs_raw_ig50'] = paired(scores['learned_contrast50'], scores['learned_hard_top50'])
    pilot = [json.loads(p.read_text()) for p in sorted((ROOT / 'results/contrast-ig-mask-validation-20261116/rows').glob('*.json'))]
    gold50 = {r['row_index']:r for r in map(json.loads,(ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/gold_keep_050/predictions.jsonl').read_text().splitlines())}
    result['pilot_budget_matched_oracle'] = dict(questions=len(pilot),
        gold_raw_ig50=sum(gold50[r['row_index']]['score']['correct'] for r in pilot),
        gold_contrast50=sum(r['conditions']['gold_contrast50_ORACLE']['score']['correct'] for r in pilot),
        warning='Post hoc oracle diagnostic, not an inference method or untouched test.')
    for fold in range(5):
        m = row_folds == fold
        result['fold_results'].append(dict(fold=fold,questions=int(m.sum()),full=int(base[m].sum()),
            learned_mask=int(scores['learned_hard_top50'][m].sum()),readout_choice=int(target_correct[m].sum())))
    for task in sorted({r['task'] for r in records}):
        m = np.asarray([r['task']==task for r in records])
        result['task_results'][task] = dict(questions=int(m.sum()),**{n:int(s[m].sum()) for n,s in scores.items()})
    for value in (False,True):
        m = target_correct == value
        result['target_conditioned'][str(value)] = dict(questions=int(m.sum()),full=int(base[m].sum()),
            learned_mask=int(scores['learned_hard_top50'][m].sum()))
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='task_results'},indent=2))


if __name__ == '__main__':
    main()
