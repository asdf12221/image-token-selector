"""Export residual-failure plots and illustrative original/masked image sheets."""
import json
import atexit
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
_plot_tmp=tempfile.mkdtemp(prefix='codex-icml2027-gold-failure-plots-')
os.environ.setdefault('MPLCONFIGDIR',_plot_tmp)
atexit.register(shutil.rmtree,_plot_tmp,ignore_errors=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/gold-ig-failure-analysis-20261116'
RESOURCE=Path('/home/jingyue/icml2027/datasets/SpinBench')

def main():
    rows=json.loads((OUT/'rows.json').read_text());report=json.loads((OUT/'summary.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
    groups=['stable_correct','rescued','persistent_wrong','lost'];colors=['#72a76d','#4c88b4','#d59459','#c95b62']
    axes[0,0].barh(['Still correct','Rescued','Still wrong','Became wrong'],[report['groups'][g]['count'] for g in groups],color=colors)
    axes[0,0].set_title('Gold-positive outcomes: all 2,739 questions');axes[0,0].set_xlabel('Questions')
    for g,col in [('persistent_wrong','#aaa'),('lost','#c7424e')]:
        rr=[r for r in rows if r['group']==g]
        axes[0,1].scatter([r['gold_logit_delta'] for r in rr],[r['fixed_competitor_logit_delta'] for r in rr],s=12,alpha=.5,color=col,label=g)
    axes[0,1].plot([-4,8],[-4,8],'k--',linewidth=1)
    axes[0,1].set(xlabel='Change in gold logit',ylabel='Change in masked-best rival logit',title='A larger gold logit can still lose to a rival')
    axes[0,1].legend()
    task=sorted(report['tasks'].items(),key=lambda item:item[1]['count']-item[1]['positive_correct'],reverse=True)[:8]
    short={'infinigen_mental_rotation':'Scene mental rotation','face_rotation_classification_own_perspective':'Face: own perspective','infinigen_spatial_relationship_dynamic_front_back':'Dynamic front/back','object_mental_rotation':'Object mental rotation','object_canonical_view_selection_right':'Object right view','car_rotation_classification':'Car rotation direction','infinigen_rotation_selection_left_no_occlusion':'Scene left view, no occlusion','face_rotation_classification_viewer_perspective':'Face: viewer perspective'}
    axes[1,0].barh([short.get(t,t) for t,s in task][::-1],[s['count']-s['positive_correct'] for t,s in task][::-1],color='#d59459')
    axes[1,0].set(title='Tasks with the most residual errors',xlabel='Incorrect questions (task sizes differ)')
    p=OUT/'restoration/summary.json'
    if p.exists():
        data=json.loads(p.read_text());keys=['positive','restore_025','restore_050','restore_075','full','margin_matched_count']
        axes[1,1].bar(range(len(keys)),[data['conditions'][k]['candidate_correct'] for k in keys],color=['#c95b62']+['#729caf']*4+['#72a76d'])
        axes[1,1].set_xticks(range(len(keys)),['Gold +','Restore\n25%','Restore\n50%','Restore\n75%','Full','Margin IG\nsame count'])
        axes[1,1].set(title='Counterfactual: all 45 regressions, candidate ranking',ylabel='Correct candidate argmax (out of 45)',ylim=(0,48))
    fig.savefig(OUT/'failure_overview.png',dpi=180);fig.savefig(OUT/'failure_overview.pdf');plt.close(fig)
    grids={r['row_index']:r['grids'] for r in json.loads((OUT/'example_grids.json').read_text())}
    selected=[2445,2055,413,2629]
    fig,axes=plt.subplots(8,5,figsize=(16,20),layout='constrained')
    for k,i in enumerate(selected):
        r=rows[i];gold=json.loads((ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{i:05d}.json').read_text())['conditions']['main']
        for j in range(5):
            for a in [axes[k*2,j],axes[k*2+1,j]]:a.axis('off')
            if j>=len(r['images']):continue
            im=Image.open(RESOURCE/r['images'][j]).convert('RGB')
            axes[k*2,j].imshow(im);axes[k*2,j].set_title('Reference' if j==0 and i!=413 else f'View {j+1}' if i==413 else f'Option {chr(64+j)}',fontsize=10)
            axes[k*2+1,j].imshow(im)
            _,h,w=grids[i][j];h//=2;w//=2
            keep=np.zeros(h*w,dtype=bool);keep[gold['retention'][j]['kept_indices']]=True
            overlay=np.zeros((h,w,4));overlay[keep.reshape(h,w)]=[.05,.9,.15,.36]
            axes[k*2+1,j].imshow(overlay,extent=(0,im.width,im.height,0),interpolation='nearest')
        label=f"Question {i}: gold={r['gold']}, full correct={r['baseline_correct']}, Gold-positive parsed={r['parsed']}"
        axes[k*2,0].text(0,1.13,label,transform=axes[k*2,0].transAxes,fontsize=11)
    fig.suptitle('Illustrative cases: original images above; green cells are retained below\nFeature replacement is not literal pixel removal. Case selection is diagnostic, not random.',fontsize=14)
    fig.savefig(OUT/'failure_examples.png',dpi=150);fig.savefig(OUT/'failure_examples.pdf');plt.close(fig)

if __name__=='__main__':main()
