"""Plot the completed trajectory and mask experiments with system matplotlib."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/layer-readout-ig-mask-full-20261116'


def load(folder, name='summary.json'):
    return json.loads((ROOT / 'results' / folder / name).read_text())


def main():
    os.environ['MPLCONFIGDIR'] = tempfile.mkdtemp(prefix='codex-icml2027-layer-ig-plot-')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    trajectory = load('learned-layer-ig-selector-20261116')
    ablations = load('layer-readout-ablations-20261116')
    full = load('layer-readout-ig-mask-full-20261116')
    contrast = load('contrast-ig-mask-full-20261116')
    assert full['complete'] and contrast['complete']
    audit = load('layer-readout-ig-mask-full-20261116', 'audit.json')
    fig, axes = plt.subplots(2,2,figsize=(12,8))
    ax = axes[0,0]
    ax.plot(range(32), [100*trajectory['intermediate_argmax'][str(l)]['correct']/2739 for l in range(32)], 'o-', ms=3, color='#4c78a8')
    ax.axhline(100*1799/2739, ls='--', color='gray', label='Native final candidate prediction')
    ax.set(xlabel='Decoder layer (zero-based)',ylabel='Candidate argmax accuracy (%)',title='No single intermediate layer beats final output')
    ax.legend(fontsize=8)
    ax = axes[0,1]
    models = [('Final only',ablations['models']['final_only']),('Last 8',ablations['models']['last8_layers']),
        ('All 32',trajectory['models']['layer_readouts']),('All 32, no norm',ablations['models']['all_layers_without_norm'])]
    yy = [100*m['accuracy'] for _,m in models]
    bars = ax.bar(range(len(models)), yy, color='#f28e2b')
    ax.bar_label(bars, labels=[f'{y:.2f}' for y in yy],padding=3,fontsize=9)
    ax.axhline(100*1799/2739,ls='--',color='gray')
    ax.set(xticks=range(len(models)),xticklabels=[s for s,_ in models],ylim=(60,71),ylabel='OOF candidate accuracy (%)',title='Multiple layers add predictive information')
    ax = axes[1,0]
    vals = [('Full',full['conditions']['full_historical']),('Model IG50',full['conditions']['model50_historical']),
        ('Readout IG50',full['conditions']['learned_hard_top50']),('Readout contrast50',contrast['conditions']['learned_contrast50']),
        ('Gold positive\n(oracle)',full['conditions']['gold_positive_historical_oracle'])]
    yy = [100*v['accuracy'] for _,v in vals]
    bars=ax.bar(range(len(vals)),yy,color=['gray','#4c78a8','#f28e2b','#e15759','#59a14f'])
    ax.bar_label(bars,labels=[f'{y:.2f}' for y in yy],fontsize=8,padding=3)
    ax.set(xticks=range(len(vals)),xticklabels=[s for s,_ in vals],ylim=(0,90),ylabel='Free-generation accuracy (%)',title='Full 2,739-question mask intervention')
    ax.tick_params(axis='x',labelsize=8)
    ax = axes[1,1]
    folds = audit['fold_results']
    xx=np.arange(len(folds))
    for off,key,label,color in [(-.24,'full','Full','gray'),(0,'readout_choice','Readout choice','#f28e2b'),(.24,'learned_mask','Readout IG50','#4c78a8')]:
        ax.bar(xx+off,[100*f[key]/f['questions'] for f in folds],.24,label=label,color=color)
    ax.set(xticks=xx,xticklabels=[str(f['fold']) for f in folds],xlabel='Image-disjoint test fold',ylabel='Accuracy (%)',title='Choice and mask effects are different measurements')
    ax.legend(fontsize=8)
    fig.suptitle('Layer trajectories and Gold-free IG selection: exploratory, image-disjoint OOF',fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT/'layer_trajectory_and_masks.png',dpi=190)
    fig.savefig(OUT/'layer_trajectory_and_masks.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
