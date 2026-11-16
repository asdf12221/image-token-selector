"""Fixed-classifier ablation: all-candidate IG + native confidence, no layers."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/direct-token-selector-20261116'


def main():
    d=np.load(OUT/'features.npz');names=d['feature_names'].tolist()
    cols=[i for i,n in enumerate(names) if not n.startswith('layer')]
    x=d['x'][:,cols];y=d['y'];groups=d['groups'];weights=d['weights'];base=d['base']
    rows=json.loads((OUT/'questions.json').read_text());qgroups=np.array([r['component'] for r in rows])
    ambiguous=(base[:,3]>0)&(base[:,3]<1);pred=np.zeros(len(y),dtype=np.float32)
    for fold,(qtrain,qtest) in enumerate(GroupKFold(5).split(qgroups,groups=qgroups)):
        train=np.isin(groups,qgroups[qtrain])&ambiguous;test=np.isin(groups,qgroups[qtest])
        assert not set(groups[train])&set(groups[test])
        model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,max_bins=63,min_samples_leaf=200,
            l2_regularization=10.,learning_rate=.06,early_stopping=False,random_state=20261116)
        model.fit(x[train],y[train],sample_weight=weights[train]/weights.mean())
        pred[test]=model.predict_proba(x[test])[:,1]
        print('no_layer_ablation',fold,flush=True)
    pred[base[:,3]==0]=0;pred[base[:,3]==1]=1
    np.save(OUT/'ig_only-oof.npy',pred)
    auc=[];wrong=[]
    for row in rows:
        for image in row['images']:
            sl=slice(image['start'],image['end']);v=y[sl]
            if v.any() and (~v).any():
                a=float(roc_auc_score(v,pred[sl]));auc.append(a)
                if not row['model_candidate_correct']:wrong.append(a)
    result=dict(features=len(cols),feature_names=[names[i] for i in cols],sign_accuracy=float(((pred>.5)==y).mean()),
        mean_image_auc=float(np.mean(auc)),model_wrong_mean_image_auc=float(np.mean(wrong)),
        policy='Same fixed classifier, question/image groups, training token subset and sign clamping as full direct selector. No intermediate-layer features.')
    (OUT/'no_layer_ablation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
