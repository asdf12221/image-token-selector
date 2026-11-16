"""Decompose all-candidate cached IG into common and discriminative parts."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/candidate-ig-structure-20261116'


def candidate_scores(index, letters, probabilities, return_candidates=False):
    """Treat every prompt candidate equally; never select a gold target.

    Some all-candidate results reused older target caches. Read them by their
    own target_option metadata, not by the correct answer value.
    """
    candidates = {}
    paths = [ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/{mode}/{index:05d}.json' for mode in ('gold', 'model')]
    paths += [ROOT / f'results/ig-gold-wrong-confidence-20261103/wrong_attributions/{index:05d}.json']
    paths += sorted((ROOT / f'results/all-answer-ig-confidence-20261106/attributions/{index:05d}').glob('*.json'))
    for path in paths:
        if path.exists():
            r = json.loads(path.read_text())
            assert r['steps'] == 50 and r['row_index'] == index
            candidates.setdefault(r['target_option'], r['scores'])
    assert set(candidates) == set(letters), (index, set(candidates), letters)
    p = np.asarray([probabilities[c] for c in letters])
    result = []
    for j in range(len(candidates[letters[0]])):
        a = np.asarray([candidates[c][j] for c in letters], dtype=np.float64)
        common = a.mean(0)
        contrast = a - common
        result.append(dict(common=common, contrast_std=np.sqrt((contrast ** 2).mean(0)),
            posterior_mean=p @ a, model_target=a[p.argmax()],
            consensus_positive=(a > 0).mean(0),
            model_contrast=contrast[p.argmax()]))
    return (result, candidates) if return_candidates else result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = {}
    per_question = []
    for index in range(2739):
        paired = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        scores = candidate_scores(index, paired['letters'], paired['baseline_full']['option_probabilities'])
        gold = json.loads((ROOT / f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{index:05d}.json').read_text())
        per_image = []
        for j, (ss, ig) in enumerate(zip(scores, gold['scores'])):
            ig = np.asarray(ig)
            y = ig > 0
            # Offline control only: averaging all candidates contains the gold
            # candidate as one summand, even though inference does not know it.
            ss['leave_gold_out_common_ORACLE_DIAGNOSTIC'] = (len(paired['letters']) * ss['common'] - ig) / (len(paired['letters']) - 1)
            entry = {}
            for name, values in ss.items():
                chosen = np.argsort(-values, kind='stable')[:len(values)//2]
                result = dict(auc=float(roc_auc_score(y, values)) if y.any() and (~y).any() else None,
                    positive_precision=float(y[chosen].mean()),
                    sign_accuracy=float(((values > 0) == y).mean()) if name not in ('contrast_std', 'consensus_positive') else None,
                    positive_mass_recall=float(np.maximum(ig[chosen], 0).sum() / np.maximum(ig, 0).sum()) if y.any() else None,
                    negative_mass_exposure=float(np.maximum(-ig[chosen], 0).sum() / np.maximum(-ig, 0).sum()) if (~y).any() else None)
                entry[name] = result
                metrics.setdefault(name, []).append(result)
            entry['common_energy_fraction'] = float(np.sum(ss['common'] ** 2) / max(np.sum(ss['common'] ** 2 + ss['contrast_std'] ** 2), 1e-15))
            per_image.append(entry)
        per_question.append(dict(row_index=index, original_candidate_correct=paired['baseline_full']['candidate_correct'], images=per_image))
    summary = dict(questions=2739, image_occurrences=len(metrics['common']),
        policy='Six deployable scores treat all candidates equally, no correct answer used to compute them. leave_gold_out_common_ORACLE_DIAGNOSTIC uses the gold label only as an offline control, NEVER as a proposed selector. In-sample score diagnostics, no classifier fit and no generation claims.',
        definitions=dict(common='mean_c A_ic', contrast_std='sqrt(mean_c (A_ic-common_i)^2)', posterior_mean='sum_c p_c(original) A_ic',
            model_target='A_i,argmax(p)', model_contrast='A_i,argmax(p) - common_i', consensus_positive='mean_c 1[A_ic>0]',
            leave_gold_out_common_ORACLE_DIAGNOSTIC='(C*common - gold_IG)/(C-1); offline self-inclusion control'),
        common_energy_fraction_image_average=float(np.mean([e['common_energy_fraction'] for r in per_question for e in r['images']])), methods={})
    for name, entries in metrics.items():
        summary['methods'][name] = {key: float(np.mean([e[key] for e in entries if e[key] is not None])) for key in entries[0] if any(e[key] is not None for e in entries)}
        for flag in (False, True):
            group = [e[name] for r in per_question if r['original_candidate_correct'] == flag for e in r['images']]
            summary['methods'][name]['original_candidate_correct' if flag else 'original_candidate_wrong'] = dict(
                images=len(group), mean_within_image_auc=float(np.mean([e['auc'] for e in group if e['auc'] is not None])))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'per_question.json').write_text(json.dumps(per_question, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
