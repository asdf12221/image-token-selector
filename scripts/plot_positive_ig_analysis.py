"""Render the experiment summaries using numpy/matplotlib only."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/positive-ig-activation-analysis-20261116'


def read(folder):
    return json.loads((ROOT / 'results' / folder / 'summary.json').read_text())


def main():
    cache = Path(tempfile.mkdtemp(prefix='codex-icml2027-positive-ig-plot-'))
    os.environ['MPLCONFIGDIR'] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a = read('positive-ig-activation-analysis-20261116')
    b = read('positive-ig-spectral-analysis-20261116')
    c = read('candidate-ig-structure-20261116')
    d = read('candidate-ig-selector-validation-20261116')
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    layers = (3, 15, 31)
    for group, label in [('positive', 'Positive Gold IG'), ('negative', 'Negative Gold IG')]:
        ax[0, 0].plot(layers, [a['layers'][str(l)]['norm'][f'{group}_mean_image_average'] for l in layers], 'o-', label=label)
    ax[0, 0].set(title='Residual norms grow similarly in both groups', xlabel='Decoder layer (zero-based)', ylabel='Mean residual norm')
    ax[0, 0].legend(fontsize=8)
    for name, label in [('centered_norm', 'Centered norm'), ('remove_pc1_norm', 'Remove dominant PC'), ('whitened_leverage_r8', 'Whitened rank-8 leverage'), ('ridge_mahalanobis', 'Ridge Mahalanobis')]:
        ax[0, 1].plot(range(4), [b['layers'][str(l)]['mean_within_image_auc'][name] for l in (-1, 3, 15, 31)], 'o-', label=label)
    ax[0, 1].axhline(.5, color='gray', ls='--')
    ax[0, 1].set(xticks=range(4), xticklabels=['Vision', '3', '15', '31'], ylim=(.45, .60), title='Whitening does not reveal IG sign', ylabel='Mean within-image AUC')
    ax[0, 1].legend(fontsize=7)
    methods = ('model_target', 'common', 'posterior_mean', 'consensus_positive')
    labels = ('Model target', 'Mean IG', 'Probability-weighted', 'Positive vote')
    xx = np.arange(len(methods))
    ax[1, 0].bar(xx - .18, [c['methods'][m]['auc'] for m in methods], .36, label='All questions')
    ax[1, 0].bar(xx + .18, [c['methods'][m]['original_candidate_wrong']['mean_within_image_auc'] for m in methods], .36, label='Original candidate wrong')
    ax[1, 0].axhline(.5, color='gray', ls='--')
    ax[1, 0].set(xticks=xx, xticklabels=labels, ylim=(.45, 1), title='Gold-free combinations resemble the gold mask', ylabel='Mean within-image AUC')
    ax[1, 0].tick_params(axis='x', labelrotation=10)
    ax[1, 0].legend(fontsize=8)
    conditions = ('full_historical', 'common_positive', 'common_top50', 'posterior_top50', 'consensus_top50', 'gold_positive_historical_oracle')
    labels = ('Full', 'Mean > 0', 'Mean top50', 'Weighted', 'Vote', 'Gold > 0\n(oracle)')
    vals = [100 * d['conditions'][m]['accuracy'] for m in conditions]
    bars = ax[1, 1].bar(range(len(vals)), vals, color=['gray', '#4c78a8', '#4c78a8', '#4c78a8', '#4c78a8', '#59a14f'])
    ax[1, 1].bar_label(bars, labels=[f'{v:.1f}' for v in vals], fontsize=8, padding=2)
    ax[1, 1].set(xticks=range(len(vals)), xticklabels=labels, ylim=(0, 95), title='Mask similarity does not ensure answer accuracy', ylabel='Free-generation accuracy (%)')
    fig.suptitle('Positive Gold IG: geometry, candidate structure and intervention tests', fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / 'analysis_overview.png', dpi=190)
    fig.savefig(OUT / 'analysis_overview.pdf')
    plt.close(fig)
    # Also restore the smaller figure requested by the standalone raw analysis.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for group in ('positive', 'negative'):
        axes[0].plot(layers, [a['layers'][str(l)]['norm'][f'{group}_mean_image_average'] for l in layers], 'o-', label=group)
    for kind in ('scalar_geometry', 'centered_direction'):
        axes[1].plot(layers, [a['probes'][f'layer{l:02d}_{kind}']['mean_within_image_oof_auc'] for l in layers], 'o-', label=kind)
    axes[0].set(xlabel='Layer', ylabel='Residual norm')
    axes[1].set(xlabel='Layer', ylabel='Image-disjoint held-out AUC', ylim=(.45, .60))
    axes[1].axhline(.5, color='gray', ls='--')
    for axis in axes:
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'activation_trends.png', dpi=180)
    fig.savefig(OUT / 'activation_trends.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
