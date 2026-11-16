"""Analyze saved original activations; never load a model or use a GPU.

Gold IG is a diagnostic label only. Prediction folds keep all questions sharing
an image together. This small existing sample is exploratory, not a benchmark.
"""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESOURCE_ROOT = Path('/home/jingyue/icml2027')
SOURCE = ROOT / 'results/gold-ig-sae-spinbench-20261112/hidden'
OUT = ROOT / 'results/positive-ig-activation-analysis-20261116'
LAYERS = (3, 15, 31)


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def cosine(x, y):
    return np.sum(x * y, axis=-1) / np.maximum(
        np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1), 1e-12)


def image_components(records):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, r in enumerate(records):
        for name in r['images']:
            if name in owner:
                parent[find(i)] = find(owner[name])
            owner[name] = i
    return [find(i) for i in range(len(records))]


def repeated_image_analysis():
    data = [json.loads(s) for s in (RESOURCE_ROOT / 'datasets/SpinBench/test.jsonl').read_text().splitlines() if s.strip()]
    grouped = collections.defaultdict(list)
    for i, row in enumerate(data):
        a = json.loads((ROOT / 'results/visual-ig-spinbench-50steps-20261102/attributions/gold' / f'{i:05d}.json').read_text())
        assert len(row['images']) == len(a['scores'])
        for name, scores in zip(row['images'], a['scores']):
            grouped[(name, len(scores))].append(np.asarray(scores, dtype=np.float64))
    buckets = {}
    for label, items in [('all', list(grouped.values())), ('repeated_only', [v for v in grouped.values() if len(v) > 1])]:
        tokens = correct = contradictory_positions = positions = 0
        positive_mass = negative_mass = 0.
        pair_diff = pair_total = 0
        for arrays in items:
            a = np.stack(arrays)
            p = (a > 0).sum(0)
            m, n = a.shape
            tokens += m * n
            correct += int(np.maximum(p, m - p).sum())
            positions += n
            contradictory_positions += int(((p > 0) & (p < m)).sum())
            pair_diff += int((p * (m - p)).sum())
            pair_total += m * (m - 1) // 2 * n
            pm = np.maximum(a, 0).sum(0)
            nm = np.maximum(-a, 0).sum(0)
            positive_mass += np.maximum(pm, nm).sum()
            negative_mass += (pm + nm).sum()
        buckets[label] = dict(image_groups=len(items), token_occurrences=tokens,
            best_fixed_image_position_sign_accuracy=correct / tokens,
            contradictory_position_fraction=contradictory_positions / positions,
            within_image_pairwise_sign_disagreement=pair_diff / pair_total if pair_total else None,
            best_fixed_image_position_abs_ig_weighted_sign_accuracy=float(positive_mass / negative_mass))
    return dict(grouping='exact image path and token count; all occurrences weighted equally; in-sample oracle majority ceiling for any deterministic image-only position mask, NOT a held-out score', **buckets)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted(SOURCE.glob('*.pt'))
    records = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    components = image_components(records)
    assert len(set(components)) >= 3
    names = {}
    scalar_parts = collections.defaultdict(list)
    hidden_parts = collections.defaultdict(list)
    ys, igs, groups, weights, image_slices = [], [], [], [], []
    per_image = []
    offset = 0
    for ri, r in enumerate(records):
        start = 0
        for image_index, (n, scores, grid) in enumerate(zip(r['counts'], r['ig_scores'], r['grids'])):
            ig = np.asarray(scores, dtype=np.float64)
            y = ig > 0
            ys.append(y)
            igs.append(ig)
            groups.extend([components[ri]] * n)
            weights.extend([1 / n] * n)
            image_slices.append((offset, offset + n))
            height, width = grid[1] // 2, grid[2] // 2
            assert height * width == n
            yy, xx = np.indices((height, width)).reshape(2, -1)
            position = np.column_stack([xx / max(width - 1, 1), yy / max(height - 1, 1),
                np.minimum.reduce([xx, width - 1 - xx, yy, height - 1 - yy]) / max(min(height, width), 1)])
            previous = None
            entry = dict(row_index=r['row_index'], image_index=image_index, image=r['images'][image_index], task=r['task'], tokens=n, positive_fraction=float(y.mean()), layers={})
            for layer in LAYERS:
                h = r['hidden'][layer][start:start + n].float().numpy()
                mean = h.mean(0, keepdims=True)
                centered = h - mean
                norm = np.linalg.norm(h, axis=1)
                cnorm = np.linalg.norm(centered, axis=1)
                metrics = dict(norm=norm, centered_norm=cnorm, cosine_to_image_mean=cosine(h, mean),
                    max_coordinate_fraction=np.max(np.abs(h), axis=1) / np.maximum(norm, 1e-12))
                if previous is not None:
                    metrics.update(relative_layer_change=np.linalg.norm(h - previous, axis=1) / np.maximum(np.linalg.norm(previous, axis=1), 1e-12),
                        cosine_to_previous=cosine(h, previous),
                        centered_cosine_to_previous=cosine(centered, previous - previous.mean(0, keepdims=True)))
                layer_stats = {}
                for name, v in metrics.items():
                    layer_stats[name] = dict(positive_mean=float(v[y].mean()) if y.any() else None,
                        negative_mean=float(v[~y].mean()) if (~y).any() else None,
                        within_image_auc=float(roc_auc_score(y, v)) if y.any() and (~y).any() else None)
                entry['layers'][str(layer)] = layer_stats
                raw = np.column_stack(list(metrics.values()))
                # Per-image normalization uses only observable unlabeled activations.
                z = (raw - raw.mean(0)) / np.maximum(raw.std(0), 1e-8)
                scalar_parts[layer].append(np.column_stack([z, position]).astype(np.float32))
                names[layer] = list(metrics) + ['grid_x', 'grid_y', 'edge_distance']
                # Unit centered vectors isolate direction from activation amplitude.
                hidden_parts[layer].append((centered / np.maximum(cnorm[:, None], 1e-8)).astype(np.float32))
                previous = h
            per_image.append(entry)
            start += n
            offset += n
        assert start == len(r['hidden'][LAYERS[0]])
    y, ig, groups = np.concatenate(ys), np.concatenate(igs), np.asarray(groups)
    weights = np.asarray(weights)
    weights /= weights.mean()
    folds = list(GroupKFold(n_splits=min(5, len(set(components)))) .split(np.zeros(len(y)), y, groups))
    # Assert image identities never cross folds, including connected questions.
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
    summary = dict(questions=len(records), image_occurrences=len(per_image), tokens=len(y),
        unique_images=len({name for r in records for name in r['images']}),
        image_connected_question_components=len(set(components)), folds=len(folds), positive_fraction=float(y.mean()),
        sample_warning='Existing 59-question task-stratified exploratory sample with six fixed cases; no new model runs; raw original-prompt visual-position activations, not intervened activations or generated-answer trajectories.',
        layer_indices='zero-based decoder block outputs, before final norm',
        predictor_policy='Gold signs used only as training/evaluation labels. Inference inputs are original activations and grid coordinates. Fixed hyperparameters, no validation-based tuning; all connected questions sharing images are grouped.',
        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        layers={}, probes={}, fold_sizes=[dict(train_tokens=len(a), test_tokens=len(b)) for a, b in folds])
    for layer in LAYERS:
        aggregate = {}
        for name in names[layer][:-3]:
            entries = [r['layers'][str(layer)][name] for r in per_image]
            valid = [e for e in entries if e['within_image_auc'] is not None]
            aggregate[name] = dict(images=len(valid),
                positive_mean_image_average=float(np.mean([e['positive_mean'] for e in valid])),
                negative_mean_image_average=float(np.mean([e['negative_mean'] for e in valid])),
                mean_within_image_auc=float(np.mean([e['within_image_auc'] for e in valid])),
                median_within_image_auc=float(np.median([e['within_image_auc'] for e in valid])))
        summary['layers'][str(layer)] = aggregate
        for kind, x in [('scalar_geometry', np.concatenate(scalar_parts[layer])), ('centered_direction', np.concatenate(hidden_parts[layer]))]:
            pred = np.zeros(len(y))
            fold_stats = []
            for fold, (train, test) in enumerate(folds):
                scaler = StandardScaler()
                xt = scaler.fit_transform(x[train])
                xv = scaler.transform(x[test])
                if kind == 'scalar_geometry':
                    model = LogisticRegression(C=1., max_iter=500, random_state=20261116)
                else:
                    model = SGDClassifier(loss='log_loss', alpha=.01, max_iter=150, tol=1e-3, random_state=20261116, average=True)
                model.fit(xt, y[train], sample_weight=weights[train])
                pred[test] = model.decision_function(xv)
                fold_stats.append(dict(fold=fold, train_auc=float(roc_auc_score(y[train], model.decision_function(xt))),
                    test_auc=float(roc_auc_score(y[test], pred[test]))))
            image_aucs, recalls, precision, neg_exposure = [], [], [], []
            for a, b in image_slices:
                yy, pp, ss = y[a:b], pred[a:b], ig[a:b]
                if yy.any() and (~yy).any():
                    image_aucs.append(float(roc_auc_score(yy, pp)))
                chosen = np.argsort(-pp, kind='stable')[:(b - a) // 2]
                precision.append(float(yy[chosen].mean()))
                if np.maximum(ss, 0).sum() > 0:
                    recalls.append(float(np.maximum(ss[chosen], 0).sum() / np.maximum(ss, 0).sum()))
                if np.maximum(-ss, 0).sum() > 0:
                    neg_exposure.append(float(np.maximum(-ss[chosen], 0).sum() / np.maximum(-ss, 0).sum()))
            summary['probes'][f'layer{layer:02d}_{kind}'] = dict(
                features=names[layer] if kind == 'scalar_geometry' else '4096 unit-centered hidden coordinates, train-fold standardized',
                pooled_oof_auc=float(roc_auc_score(y, pred)),
                mean_within_image_oof_auc=float(np.mean(image_aucs)),
                pooled_oof_balanced_accuracy=float(balanced_accuracy_score(y, pred > 0)),
                top50_positive_precision_image_average=float(np.mean(precision)),
                top50_positive_ig_mass_recall_image_average=float(np.mean(recalls)),
                top50_negative_ig_mass_exposure_image_average=float(np.mean(neg_exposure)), folds=fold_stats)
            write('partial_summary.json', summary)
            print(f'layer={layer} kind={kind} mean image AUC={np.mean(image_aucs):.4f}', flush=True)
        del hidden_parts[layer], scalar_parts[layer]
    summary['repeated_image_signs'] = repeated_image_analysis()
    write('summary.json', summary)
    write('per_image.json', per_image)
    try:
        make_plot(summary)
    except ModuleNotFoundError as error:
        if error.name != 'matplotlib':
            raise
        print('Statistics saved; plotting needs matplotlib or scripts/plot_positive_ig_analysis.py.', flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k in ('questions', 'image_occurrences', 'tokens', 'unique_images', 'image_connected_question_components', 'repeated_image_signs')}, indent=2), flush=True)


def make_plot(s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in [('norm', 'Residual norm'), ('centered_norm', 'Distance to image mean'), ('cosine_to_image_mean', 'Cosine to image mean')]:
        axes[0].plot(LAYERS, [s['layers'][str(l)][key]['mean_within_image_auc'] for l in LAYERS], 'o-', label=label)
    axes[0].axhline(.5, color='gray', ls='--')
    axes[0].set(xlabel='Decoder layer (zero-based)', ylabel='Mean within-image AUC', title='Raw activation statistics vs positive Gold IG', ylim=(.35, .75))
    axes[0].legend(fontsize=8)
    for kind, label in [('scalar_geometry', 'Scalar geometry probe'), ('centered_direction', '4096-D direction probe')]:
        axes[1].plot(LAYERS, [s['probes'][f'layer{l:02d}_{kind}']['mean_within_image_oof_auc'] for l in LAYERS], 'o-', label=label)
    axes[1].axhline(.5, color='gray', ls='--')
    axes[1].set(xlabel='Decoder layer (zero-based)', ylabel='Held-out mean within-image AUC', title='5-fold split by shared-image components', ylim=(.35, .75))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'activation_trends.png', dpi=180)
    fig.savefig(OUT / 'activation_trends.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
