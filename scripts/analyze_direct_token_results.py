"""Audit learned token scores, mask provenance, and clustered uncertainty."""
import json
import hashlib
from pathlib import Path
import numpy as np
import joblib
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts.validate_direct_token_selector import digest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/direct-token-selector-20261116'


def main():
    d=np.load(OUT/'features.npz');x=d['x'];y=d['y'];gold=d['gold_scores'];base=d['base'];groups=d['groups']
    names=d['feature_names'].tolist();rows=json.loads((OUT/'questions.json').read_text())
    qgroups=np.array([r['component'] for r in rows])
    assert len(rows)==2739 and len(y)==641204
    assert [r['row_index'] for r in rows]==list(range(2739))
    assert not any('gold' in n or 'correct' in n or 'task' in n for n in names)
    sign=np.load(OUT/'sign-oof.npy');mass=np.load(OUT/'mass_weighted-oof.npy')
    folds=list(GroupKFold(5).split(qgroups,groups=qgroups))
    for setting,expected in [('sign',sign),('mass_weighted',mass)]:
        training=json.loads((OUT/f'{setting}-training.json').read_text())
        for fold,(train,test) in enumerate(folds):
            assert not set(qgroups[train])&set(qgroups[test])
            assert all(training['question_folds'][str(int(q))]==fold for q in test)
            mask=np.isin(groups,qgroups[test])
            model=joblib.load(OUT/f'{setting}-fold{fold}.joblib')
            with threadpool_limits(limits=4):p=model.predict_proba(x[mask])[:,1].astype(np.float32)
            p[base[mask,3]==1]=1;p[base[mask,3]==0]=0
            np.testing.assert_array_equal(p,expected[mask])
    fixed_positive=base[:,3]==1;fixed_negative=base[:,3]==0
    assert y[fixed_positive].all() and not y[fixed_negative].any()
    ambiguous=~fixed_positive&~fixed_negative
    methods=dict(model_positive=base[:,0]>0,native_sign_positive=base[:,2]>.5,
        exact_intersection=fixed_positive,exact_union=~fixed_negative,
        direct_positive=sign>.5,direct_mass_positive=mass>.5)
    _,inv=np.unique(groups,return_inverse=True)
    group_n=np.bincount(inv)
    rng=np.random.default_rng(20261116)
    bootstrap=rng.integers(0,len(group_n),size=(5000,len(group_n)))
    denominators=group_n[bootstrap].sum(1)
    report=dict(questions=len(rows),tokens=len(y),feature_count=len(names),connected_image_components=len(group_n),
        score_parity_all_held_out_tokens_exact=True,image_disjoint_folds_verified=True,
        exact_sign_certificates_verified=True,methods={},generation={},
        warning='Image-cluster bootstrap describes this exploratory benchmark, not external generalization or adaptive method choice. Token-level identification and generation are separate outcomes.')
    baseline=methods['model_positive']
    readout_predictions=json.loads((ROOT/'results/learned-layer-ig-selector-20261116/predictions.json').read_text())
    for name,chosen in methods.items():
        tp=int((chosen&y).sum());fp=int((chosen&~y).sum());fn=int((~chosen&y).sum())
        delta=(chosen==y).astype(int)-(baseline==y).astype(int)
        sums=np.bincount(inv,weights=delta)
        boot=100*sums[bootstrap].sum(1)/denominators
        positive_mass=[];negative_mass=[]
        for row in rows:
            for image in row['images']:
                sl=slice(image['start'],image['end']);g=gold[sl];keep=chosen[sl]
                positive_mass.append(float(np.maximum(g[keep],0).sum()/max(np.maximum(g,0).sum(),1e-8)))
                negative_mass.append(float(np.maximum(-g[keep],0).sum()/max(np.maximum(-g,0).sum(),1e-8)))
        report['methods'][name]=dict(selected=int(chosen.sum()),true_positive=tp,false_positive=fp,false_negative=fn,
            precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),sign_accuracy=float((chosen==y).mean()),
            ambiguous_sign_accuracy=float((chosen[ambiguous]==y[ambiguous]).mean()),
            positive_mass_recall_image_average=float(np.mean(positive_mass)),negative_mass_exposure_image_average=float(np.mean(negative_mass)),
            corrected_model_token_errors=int(((chosen==y)&(baseline!=y)).sum()),introduced_token_errors=int(((chosen!=y)&(baseline==y)).sum()),
            sign_accuracy_delta_pp=float(100*delta.mean()),sign_delta_cluster_ci95_pp=np.quantile(boot,[.025,.975]).tolist())
    # Validate completed generation against score files, not merely reported counts.
    for phase,size in [('core','validation'),('learned','validation'),('pattern','validation'),('learned','full')]:
        folder=ROOT/f'results/direct-token-{phase}-{size}-20261116'
        manifest=json.loads((folder/'manifest.json').read_text())
        records=[json.loads(p.read_text()) for p in sorted((folder/'rows').glob('*.json'))]
        assert [r['row_index'] for r in records]==manifest['indices']
        source_path=OUT/('validate_full_source.py' if size=='full' else 'validate_pilot_source.py') if phase!='pattern' else ROOT/'scripts/validate_direct_token_selector.py'
        assert digest(source_path)==manifest['source_sha256']
        if phase=='pattern':
            pat=np.load(ROOT/'results/direct-token-pattern-decoding-20261116/pattern-oof.npy')
            decoded=json.loads((ROOT/'results/direct-token-pattern-decoding-20261116/predictions.json').read_text())
        for record in records:
            index=record['row_index'];meta=rows[index]
            assert record['counts']==[im['end']-im['start'] for im in meta['images']]
            for name in manifest['methods']:
                actual=record['conditions'][name]['kept_indices']
                expected=[]
                if name in ('readout_sign_positive','decoded_hamming_positive'):
                    paired=json.loads((ROOT/f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
                    letters=paired['letters'];p=np.array([paired['baseline_full']['option_probabilities'][c] for c in letters]);order=np.argsort(-p,kind='stable')
                    if name=='readout_sign_positive':
                        rr=readout_predictions[index]
                        rp=np.asarray(rr['predictions']['layer_readouts']['probabilities'])[order]
                    else:target_rank=list(order).index(letters.index(decoded[index]['targets']['hamming']))
                for image in meta['images']:
                    sl=slice(image['start'],image['end']);n=image['end']-image['start']
                    if name=='intersection_positive':keep=np.flatnonzero(base[sl,3]==1)
                    elif name=='union_positive':keep=np.flatnonzero(base[sl,3]>0)
                    elif name=='native_sign_positive':keep=np.flatnonzero(base[sl,2]>.5)
                    elif name=='readout_sign_positive':
                        cols=[names.index(f'rank{k}_normalized_ig') for k in range(len(letters))]
                        keep=np.flatnonzero((x[sl][:,cols]>0)@rp>.5)
                    elif name=='pattern_positive':keep=np.flatnonzero(pat[sl]>.5)
                    elif name=='decoded_hamming_positive':keep=np.flatnonzero(x[sl,names.index(f'rank{target_rank}_normalized_ig')]>0)
                    else:
                        score=mass[sl] if name.startswith('direct_mass') else sign[sl]
                        keep=np.argsort(-score,kind='stable')[:n//2] if name.endswith('top50') else np.flatnonzero(score>.5)
                    expected.append(keep.tolist())
                assert actual==expected,(phase,size,index,name)
            if record.get('reused_from'):assert digest(Path(record['reused_from']))==record['reused_sha256']
        summary=json.loads((folder/'summary.json').read_text());assert summary['complete']
        result=dict(mask_provenance_exact=True,questions=len(records),conditions=summary['conditions'])
        if size=='full':
            full=np.array([r['conditions']['full_historical']['score']['correct'] for r in records],dtype=int)
            selected=np.array([r['conditions']['direct_sign_positive']['score']['correct'] for r in records],dtype=int)
            _,qinv=np.unique(qgroups,return_inverse=True);qn=np.bincount(qinv)
            delta=np.bincount(qinv,weights=selected-full)
            boot=100*delta[bootstrap].sum(1)/qn[bootstrap].sum(1)
            result['generation_delta_cluster_ci95_pp']=np.quantile(boot,[.025,.975]).tolist()
        report['generation'][f'{phase}_{size}']=result
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='generation'},indent=2),flush=True)
    print('All generation mask sources and held-out score parity checks passed.',flush=True)


if __name__=='__main__':main()
