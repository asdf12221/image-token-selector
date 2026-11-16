"""Fixed no-gold answer rules using original vs per-image-mean endpoints."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/visual-logit-contrast-20261116'


def main():
    records = []
    for i in range(2739):
        r = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{i:05d}/result.json').read_text())
        letters = r['letters']
        z = np.array([r['baseline_full']['option_logits'][c] for c in letters])
        b = np.array([r['baseline_all_mean']['option_logits'][c] for c in letters])
        p = np.array([r['baseline_full']['option_probabilities'][c] for c in letters])
        pb = np.array([r['baseline_all_mean']['option_probabilities'][c] for c in letters])
        scores = {f'mean_logit_penalty_{alpha}': z - alpha * b for alpha in (0., .25, .5, 1.)}
        scores['probability_difference'] = p - pb
        predictions = {name: letters[int(values.argmax())] for name, values in scores.items()}
        records.append(dict(row_index=i, gold=r['gold'], baseline_prediction=r['baseline_full']['predicted_option'], predictions=predictions))
    summary = dict(questions=len(records), policy='Fixed endpoint rules. No correct answer enters scoring. Exploratory same-benchmark diagnostic; candidate argmax accuracy, not free generation. No claim that the best alpha was prespecified as a final model.', methods={})
    for name in records[0]['predictions']:
        correct = sum(r['predictions'][name] == r['gold'] for r in records)
        gained = sum(r['predictions'][name] == r['gold'] and r['baseline_prediction'] != r['gold'] for r in records)
        lost = sum(r['predictions'][name] != r['gold'] and r['baseline_prediction'] == r['gold'] for r in records)
        summary['methods'][name] = dict(correct=correct, accuracy=correct / len(records), gained=gained, lost=lost, delta_pp=100 * (gained-lost) / len(records))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'predictions.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
