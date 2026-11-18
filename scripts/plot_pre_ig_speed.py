"""Plot measured IG latency against paired accuracy differences."""
import argparse
import json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((args.output/'summary.json').read_text())
    assert data['n']==data['expected'] and data['timing_n']==6
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.7),sharex=True,sharey=True,layout='constrained')
    for name,axis in zip(('top50','positive'),axes):
        axis.axhline(0,color='#777777',linewidth=.8,linestyle='--')
        for step in (1,5,10,50):
            x=data['timing'][str(step)]['ig_seconds']['median']
            row=next((r for r in data['comparisons'] if r['method']==f'{step}_{name}'),None)
            y=row['gain_pp'] if row else 0
            error=([y-row['ci95_pp'][0]],[row['ci95_pp'][1]-y]) if row else None
            axis.errorbar(x,y,yerr=error,fmt='o',color='#16697A',capsize=3)
            axis.annotate(str(step),xy=(x,y),xytext=(5,5),textcoords='offset points')
        axis.set_title('Top 50% of IG scores' if name=='top50' else 'Strictly positive IG')
        axis.set_xscale('log')
        axis.set_xticks([.7,3,6,30],labels=['0.7','3','6','30'])
        axis.set_xlabel('Median IG time per question (s; log scale)')
        axis.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Accuracy change vs. 50 steps (pp)')
    fig.suptitle('Pre-projector Gold-IG · SpinBench (256 questions)')
    fig.savefig(args.output/'ig_speed_accuracy.png',dpi=190)
if __name__=='__main__':main()
