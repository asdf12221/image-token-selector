"""Publication-style charts and spatial masks, rendered without model/GPU."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/direct-token-selector-20261116'


def main():
    os.environ['MPLCONFIGDIR']=tempfile.mkdtemp(prefix='codex-icml2027-direct-token-plot-')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from PIL import Image
    stats=json.loads((OUT/'summary.json').read_text())
    full=json.loads((ROOT/'results/direct-token-learned-full-20261116/summary.json').read_text())
    assert full['complete']
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    core=stats['exact_answer_free_core'];positive=core['positive_fraction'];negative=core['negative_fraction']
    axes[0,0].pie([positive,negative,1-positive-negative],labels=['Guaranteed positive','Guaranteed nonpositive','Candidate signs disagree'],
        colors=['#59a14f','#e15759','#bab0ac'],autopct='%1.1f%%',textprops={'fontsize':9})
    axes[0,0].set_title('Exact sign certificates, no answer identification')
    methods=[('Model IG','model_ig'),('Native sign vote','native_sign_posterior'),('Direct token','sign'),('Mass-weighted','mass_weighted')]
    values=[100*stats['methods'][m]['sign_accuracy'] for _,m in methods]
    bars=axes[0,1].bar(range(4),values,color=['gray','#4c78a8','#59a14f','#f28e2b'])
    axes[0,1].bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=3,fontsize=9)
    axes[0,1].set(xticks=range(4),xticklabels=[s for s,_ in methods],ylim=(70,90),ylabel='Token-weighted sign accuracy (%)',title='Direct sign prediction improves mask identification')
    xx=np.arange(4)
    bars=axes[1,0].bar(xx,[stats['methods'][m]['model_wrong_mean_image_auc'] for _,m in methods],color=['gray','#4c78a8','#59a14f','#f28e2b'])
    axes[1,0].bar_label(bars,labels=[f'{stats["methods"][m]["model_wrong_mean_image_auc"]:.3f}' for _,m in methods],padding=3,fontsize=9)
    axes[1,0].axhline(.5,color='gray',ls='--')
    axes[1,0].set(xticks=xx,xticklabels=[s for s,_ in methods],ylim=(.45,1),ylabel='Mean within-image AUC',title='Identification on originally wrong questions')
    cases=[('Full','full_historical'),('Model IG50','model50_historical'),('Direct positive','direct_sign_positive'),('Gold positive\n(oracle)','gold_positive_ORACLE')]
    values=[100*full['conditions'][m]['accuracy'] for _,m in cases]
    bars=axes[1,1].bar(range(4),values,color=['gray','#4c78a8','#59a14f','#f28e2b'])
    axes[1,1].bar_label(bars,labels=[f'{v:.2f}' for v in values],padding=3,fontsize=9)
    axes[1,1].set(xticks=range(4),xticklabels=[s for s,_ in cases],ylim=(0,90),ylabel='Free-generation accuracy (%)',title='Actual intervention: all 2,739 questions')
    fig.suptitle('Direct token selection without a test answer: image-disjoint OOF, exploratory',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'direct_token_overview.png',dpi=190);fig.savefig(OUT/'direct_token_overview.pdf');plt.close(fig)
    examples=json.loads((OUT/'token_examples.json').read_text())['examples']
    fig,axes=plt.subplots(len(examples),6,figsize=(15,6))
    for row,e in enumerate(examples):
        original=np.asarray(Image.open(e['image_path']).convert('RGB'));h,w=original.shape[:2]
        gold=np.array(e['masks']['gold'],dtype=bool).reshape(e['grid'])
        direct=np.array(e['masks']['direct'],dtype=bool).reshape(e['grid'])
        for col,(name,title) in enumerate([('original','Original'),('gold','Gold positive (oracle)'),('model','Model positive'),('exact_core','Guaranteed positive core'),('direct','Direct predicted positive'),('error','Direct prediction errors')]):
            ax=axes[row,col];ax.imshow(original)
            overlay=np.zeros((*e['grid'],4))
            if name=='error':
                overlay[direct&~gold]=[1.,.1,.1,.65]
                overlay[~direct&gold]=[.1,.6,1.,.65]
            elif name!='original':
                mask=np.array(e['masks'][name],dtype=bool).reshape(e['grid'])
                overlay[mask]=[.1,1.,.3,.45]
                title+=f'\n{int(mask.sum())}/{mask.size} tokens'
            ax.imshow(overlay,extent=(0,w,h,0),interpolation='nearest')
            ax.set_title(title,fontsize=9);ax.axis('off')
        axes[row,0].text(0,-.08,f'Question {e["row_index"]}: original candidate {"correct" if e["model_candidate_correct"] else "wrong"}',transform=axes[row,0].transAxes,fontsize=9)
    fig.legend(handles=[Patch(color='#ff1919',label='Negative token retained'),Patch(color='#1999ff',label='Positive token missed')],loc='lower right',ncol=2,fontsize=8)
    fig.suptitle('Fixed-hash illustrative examples; green = selected, gold panels for diagnosis only',fontsize=12)
    fig.tight_layout(rect=(0,.03,1,.95));fig.savefig(OUT/'token_selection_examples.png',dpi=190);fig.savefig(OUT/'token_selection_examples.pdf');plt.close(fig)


if __name__=='__main__':main()
