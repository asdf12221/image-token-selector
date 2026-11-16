"""Predict Gold-IG token signs directly, without choosing a test answer.

Features contain all candidate IGs and untrained original layer readouts.
No learned OOF candidate probabilities enter stacking: their training sets
could contain the outer token-model test groups. Every token in an image-
connected question component is assigned to the same outer fold.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import joblib
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from scripts.analyze_candidate_ig_structure import candidate_scores
from scripts.analyze_positive_ig_activations import image_components
from scripts.validate_candidate_ig_selectors import write

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/direct-token-selector-20261116'


def image_features(a, probabilities, layer_logits, image_count):
    """No gold, correctness flags, learned predictions or source names allowed."""
    c,n = a.shape
    p = np.asarray(probabilities)
    order = np.argsort(-p, kind='stable')
    scale = max(float(np.abs(a).mean()), 1e-8)
    an = a/scale
    per_candidate = a/np.maximum(np.abs(a).mean(1,keepdims=True),1e-8)
    token_scale = np.maximum(np.abs(a).sum(0),1e-8)
    positive = (a>0).astype(float)
    features = {}
    def add(name,value):
        value = np.asarray(value)
        features[name] = np.full(n,float(value)) if value.ndim==0 else value
    for k in range(4):
        present = k<c
        j = order[k] if present else 0
        add(f'rank{k}_present',float(present))
        add(f'rank{k}_probability',p[j] if present else 0.)
        add(f'rank{k}_normalized_ig',an[j] if present else np.zeros(n))
        add(f'rank{k}_within_image_rank',(rankdata(a[j],method='average')-.5)/n if present else np.zeros(n))
        add(f'rank{k}_share_signed_ig',a[j]/token_scale if present else np.zeros(n))
    common = a.mean(0)
    for name,value in dict(common_normalized=an.mean(0),common_raw=common,
        common_rank=(rankdata(common,method='average')-.5)/n,
        candidate_std=an.std(0),candidate_min=an.min(0),candidate_max=an.max(0),
        consensus_positive=positive.mean(0),native_posterior_ig=p@an,
        native_positive_posterior=p@positive,
        original_entropy=-(p*np.log(np.maximum(p,1e-12))).sum(),
        original_max_probability=p.max(),original_probability_gap=np.sort(p)[-1]-np.sort(p)[-2],
        candidate_count=c,token_count=n,image_count=image_count).items():
        add(name,value)
    previous = None
    for layer,z in enumerate(layer_logits):
        exp = np.exp(z-z.max()); lp=exp/exp.sum()
        normalized=(z-z.mean())/max(float(z.std()),1e-8)
        expected = lp@per_candidate
        add(f'layer{layer}_expected_normalized_ig',expected)
        add(f'layer{layer}_positive_posterior',lp@positive)
        add(f'layer{layer}_contrast_alignment',normalized@an/c)
        add(f'layer{layer}_entropy',-(lp*np.log(np.maximum(lp,1e-12))).sum())
        add(f'layer{layer}_max_probability',lp.max())
        if layer in (7,15,23,31):
            add(f'layer{layer}_expected_change',expected-previous)
        previous=expected
    return np.column_stack(list(features.values())).astype(np.float32),list(features)


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'features.npz'
    if target.exists():
        return
    dataset=[json.loads(s) for s in Path('/home/jingyue/icml2027/datasets/SpinBench/test.jsonl').read_text().splitlines() if s.strip()]
    components=image_components(dataset)
    xx,yy,ww,ig_weights,gold_scores,groups,base_scores,question_records=[],[],[],[],[],[],[],[]
    names=None;offset=0
    signs= dict(true_positive=0,true_negative=0,missed_positive=0,false_positive=0)
    pattern_counts={}
    for index,row in enumerate(dataset):
        paired=json.loads((ROOT/f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        read=json.loads((ROOT/f'results/layer-answer-readouts-20261116/rows/{index:05d}.json').read_text())
        letters=paired['letters']; assert letters==read['letters']
        p=np.array([paired['baseline_full']['option_probabilities'][c] for c in letters])
        _,vectors=candidate_scores(index,letters,paired['baseline_full']['option_probabilities'],return_candidates=True)
        z=np.array([read['layers'][str(l)]['candidate_logits'] for l in range(32)])
        images=[]
        # Construct all feature matrices before reading this question's labels.
        matrices=[]
        for j in range(len(row['images'])):
            a=np.asarray([vectors[c][j] for c in letters])
            x,nn=image_features(a,p,z,len(row['images']))
            if names is None: names=nn
            assert nn==names
            matrices.append((a,x))
        gold=json.loads((ROOT/f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{index:05d}.json').read_text())
        for j,((a,x),g) in enumerate(zip(matrices,gold['scores'])):
            g=np.array(g);y=g>0;n=len(g)
            m=a[p.argmax()]>0
            for key,mask in [('true_positive',m&y),('true_negative',~m&~y),('missed_positive',~m&y),('false_positive',m&~y)]:
                signs[key]+=int(mask.sum())
            votes=(a>0).sum(0)
            for v in range(len(letters)+1):
                mask=votes==v
                stats=pattern_counts.setdefault(f'{len(letters)}c_{v}positive',dict(tokens=0,gold_positive=0,model_wrong_tokens=0,model_wrong_gold_positive=0))
                stats['tokens']+=int(mask.sum());stats['gold_positive']+=int((mask&y).sum())
                if not paired['baseline_full']['candidate_correct']:
                    stats['model_wrong_tokens']+=int(mask.sum());stats['model_wrong_gold_positive']+=int((mask&y).sum())
            xx.append(x);yy.append(y);gold_scores.append(g.astype(np.float32))
            ww.append(np.full(n,1/(len(row['images'])*n),dtype=np.float32))
            ig_weights.append((np.abs(g)/max(float(np.abs(g).mean()),1e-8)).astype(np.float32))
            groups.extend([components[index]]*n)
            base_scores.append(np.column_stack([a[p.argmax()],p@a,(p@(a>0)),(a>0).mean(0)]).astype(np.float32))
            images.append(dict(start=offset,end=offset+n,image_path=row['images'][j],image_index=j));offset+=n
        question_records.append(dict(row_index=index,component=components[index],images=images,
            model_candidate_correct=paired['baseline_full']['candidate_correct']))
        if (index+1)%500==0: print('features',index+1,flush=True)
    x=np.concatenate(xx); weights=np.concatenate(ww);weights/=weights.mean()
    assert np.isfinite(x).all()
    np.savez(target,x=x,y=np.concatenate(yy),weights=weights,ig_weights=np.concatenate(ig_weights),
        gold_scores=np.concatenate(gold_scores),groups=np.array(groups),base=np.concatenate(base_scores),feature_names=np.array(names))
    write(OUT/'questions.json',question_records)
    write(OUT/'token_structure.json',dict(questions=len(dataset),tokens=len(x),features=len(names),model_sign_confusion=signs,candidate_sign_patterns=pattern_counts,
        policy='Gold labels used for offline counts and training targets only, never feature construction. Candidate IG and native intermediate readouts only; no supervised OOF verifier features are stacked.'))


def train(setting):
    data=np.load(OUT/'features.npz');x,y,groups=data['x'],data['y'],data['groups']
    records=json.loads((OUT/'questions.json').read_text())
    weights=data['weights'].copy()
    if setting=='mass_weighted': weights*=np.clip(data['ig_weights'],.05,10.)
    weights/=weights.mean()
    predictions=np.zeros(len(y),dtype=np.float32)
    votes=data['base'][:,3]
    ambiguous=(votes>0)&(votes<1)
    question_folds={};reports=[]
    # Question-level GroupKFold reproduces the candidate-readout group split;
    # token-level GroupKFold would balance by token count and give other folds.
    qgroups=np.array([r['component'] for r in records])
    for fold,(qtrain,qtest) in enumerate(GroupKFold(5).split(qgroups,groups=qgroups)):
        start=time.monotonic()
        train_groups=set(qgroups[qtrain]);test_groups=set(qgroups[qtest])
        assert not train_groups & test_groups
        train=np.isin(groups,list(train_groups))&ambiguous;test=np.isin(groups,list(test_groups))
        model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,max_bins=63,
            min_samples_leaf=200,l2_regularization=10.,learning_rate=.06,early_stopping=False,random_state=20261116)
        model.fit(x[train],y[train],sample_weight=weights[train])
        predictions[test]=model.predict_proba(x[test])[:,1]
        joblib.dump(model,OUT/f'{setting}-fold{fold}.joblib')
        for q in qtest: question_folds[int(q)]=fold
        reports.append(dict(fold=fold,train_tokens=int(train.sum()),test_tokens=int(test.sum()),seconds=time.monotonic()-start))
        print(setting,reports[-1],flush=True)
    # Every possible correct target is one of the candidates, so unanimous
    # signs are known exactly without identifying that target.
    predictions[votes==1]=1.
    predictions[votes==0]=0.
    np.save(OUT/f'{setting}-oof.npy',predictions)
    write(OUT/f'{setting}-training.json',dict(setting=setting,folds=reports,question_folds=question_folds,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy='Fit ambiguous candidate-sign tokens only; unanimous positive/negative signs are enforced analytically. Gold token signs from training image components only. Hyperparameters fixed before generation evaluation. No training early stopping or supervised cross-fold stacked features.'))


def summarize():
    data=np.load(OUT/'features.npz');y=data['y'];gold=data['gold_scores'];base=data['base']
    records=json.loads((OUT/'questions.json').read_text())
    scores={name:base[:,j] for j,name in enumerate(('model_ig','posterior_ig','native_sign_posterior','uniform_sign_posterior'))}
    for setting in ('sign','mass_weighted'):
        p=OUT/f'{setting}-oof.npy'
        if p.exists():scores[setting]=np.load(p)
    report=dict(questions=len(records),tokens=len(y),features=data['x'].shape[1],methods={},
        warning='Exploratory same-benchmark supervised, image-disjoint OOF. Token sign quality is not free-generation accuracy.')
    core=base[:,3]==1; negative=base[:,3]==0
    assert y[core].all() and not y[negative].any()
    core_mass=[];core_recall=[]
    for row in records:
        for image in row['images']:
            sl=slice(image['start'],image['end']);g=gold[sl];keep=core[sl];positive=g>0
            core_mass.append(float(np.maximum(g[keep],0).sum()/max(np.maximum(g,0).sum(),1e-8)))
            core_recall.append(float((positive&keep).sum()/max(positive.sum(),1)))
    report['exact_answer_free_core']=dict(positive_tokens=int(core.sum()),negative_tokens=int(negative.sum()),
        positive_fraction=float(core.mean()),negative_fraction=float(negative.mean()),
        token_weighted_positive_recall=float(core.sum()/y.sum()),image_average_positive_recall=float(np.mean(core_recall)),
        image_average_positive_mass_recall=float(np.mean(core_mass)),
        interpretation='Intersection of all candidate positive IG sets is necessarily a subset of the true target positive set, assuming true answer is in the enumerated candidates and the same IG definition. Guarantees sign purity, not accuracy after intervention.')
    for name,s in scores.items():
        metrics=[]
        predictions=s>0 if name in ('model_ig','posterior_ig') else s>.5
        for row in records:
            for image in row['images']:
                start,end=image['start'],image['end'];v=s[start:end];g=gold[start:end];label=y[start:end]
                keep=np.argsort(-v,kind='stable')[:len(v)//2]
                metrics.append(dict(auc=float(roc_auc_score(label,v)) if label.any() and (~label).any() else None,
                    precision=float(label[keep].mean()),positive_mass_recall=float(np.maximum(g[keep],0).sum()/max(np.maximum(g,0).sum(),1e-8)),
                    negative_mass_exposure=float(np.maximum(-g[keep],0).sum()/max(np.maximum(-g,0).sum(),1e-8)),
                    original_wrong=not row['model_candidate_correct']))
        exception=(base[:,0]<=0)&y
        false=(base[:,0]>0)&~y
        report['methods'][name]=dict(mean_image_auc=float(np.mean([m['auc'] for m in metrics if m['auc'] is not None])),
            model_wrong_mean_image_auc=float(np.mean([m['auc'] for m in metrics if m['original_wrong'] and m['auc'] is not None])),
            top50_positive_precision=float(np.mean([m['precision'] for m in metrics])),
            top50_positive_mass_recall=float(np.mean([m['positive_mass_recall'] for m in metrics])),
            top50_negative_mass_exposure=float(np.mean([m['negative_mass_exposure'] for m in metrics])),
            sign_accuracy=float((predictions==y).mean()),retained_fraction=float(predictions.mean()),
            model_missed_positive_recall=float(predictions[exception].mean()),model_false_positive_removal=float((~predictions[false]).mean()))
    write(OUT/'summary.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['build','sign','mass_weighted','summarize'])
    args=p.parse_args()
    if args.action=='build':build()
    elif args.action=='summarize':summarize()
    else:train(args.action)
