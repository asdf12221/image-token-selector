"""Whitening, dominant-PC removal, and token-manifold IG projections."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from scripts.analyze_candidate_ig_structure import candidate_scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/positive-ig-spectral-analysis-20261116'


def run(args):
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted((ROOT / 'results/gold-ig-sae-spinbench-20261112/hidden').glob('*.pt')):
        r = torch.load(path, map_location='cpu', weights_only=True)
        index = r['row_index']
        original = torch.load(ROOT / f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt', map_location='cpu', weights_only=True)
        paired = json.loads((ROOT / f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        candidate = candidate_scores(index, paired['letters'], paired['baseline_full']['option_probabilities'])
        offset = 0
        for j, (n, ig) in enumerate(zip(r['counts'], r['ig_scores'])):
            y = np.asarray(ig) > 0
            common = torch.tensor(candidate[j]['common'], device='cuda', dtype=torch.float64)
            gold = torch.tensor(ig, device='cuda', dtype=torch.float64)
            gg = gold - gold.mean()
            for layer in (-1, 3, 15, 31):
                x = original[j]['original_features'] if layer == -1 else r['hidden'][layer][offset:offset+n]
                h = x.to(device='cuda', dtype=torch.float64)
                h -= h.mean(0)
                gram = h @ h.T
                lam, u = torch.linalg.eigh(gram)
                lam = lam.flip(0).clamp_min(0)
                u = u.flip(1)
                scores = dict(centered_norm=gram.diag().clamp_min(0).sqrt(),
                    remove_pc1_norm=(gram.diag() - lam[0] * u[:, 0] ** 2).clamp_min(0).sqrt(),
                    remove_pc8_norm=(gram.diag() - (u[:, :8] ** 2 * lam[:8]).sum(1)).clamp_min(0).sqrt())
                rank_stats = {}
                for rank in (8, 32):
                    k = min(rank, n - 1)
                    uk = u[:, :k]
                    scores[f'whitened_leverage_r{rank}'] = (uk ** 2).sum(1)
                    scores[f'projected_common_r{rank}'] = uk @ (uk.T @ (common - common.mean())) + common.mean()
                    retained = float(((uk.T @ gg) ** 2).sum() / (gg ** 2).sum().clamp_min(1e-12))
                    rank_stats[str(rank)] = dict(actual_rank=k, gold_centered_energy_captured=retained,
                        random_isotropic_expectation=k / (n - 1), activation_variance_fraction=float(lam[:k].sum() / lam.sum()))
                ridge = lam[lam > lam[0] * 1e-8].mean() * .1
                scores['ridge_mahalanobis'] = (u ** 2 * (lam / (lam + ridge).clamp_min(1e-12))).sum(1)
                aucs = {name: float(roc_auc_score(y, v.cpu().numpy())) for name, v in scores.items() if y.any() and (~y).any()}
                records.append(dict(row_index=index, image_index=j, layer=layer, tokens=n, auc=aucs,
                    dominant_pc_variance_fraction=float(lam[0] / lam.sum()), ranks=rank_stats))
            offset += n
        print(f'spectral row={index}', flush=True)
    summary = dict(questions=len({r['row_index'] for r in records}), image_occurrences=len(records)//4,
        policy='Whitening and PC removal use unlabeled original activations. Projected-common scores use equal treatment of every candidate IG. Gold projection energy is an offline diagnostic only. Existing small exploratory sample; no claim of generation gains.', layers={})
    for layer in (-1, 3, 15, 31):
        rs = [r for r in records if r['layer'] == layer]
        summary['layers'][str(layer)] = dict(mean_within_image_auc={name: float(np.mean([r['auc'][name] for r in rs])) for name in rs[0]['auc']},
            mean_dominant_pc_variance_fraction=float(np.mean([r['dominant_pc_variance_fraction'] for r in rs])),
            ranks={str(k): {name: float(np.mean([r['ranks'][str(k)][name] for r in rs])) for name in rs[0]['ranks'][str(k)]} for k in (8, 32)})
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'per_image.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
