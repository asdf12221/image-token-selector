"""Use exact candidate-sign patterns to make token predictions consistent.

Within one question, all tokens with the same candidate-sign vector must have
the same Gold-positive label. Their labels are coordinates of one shared
unknown answer, not independent unknown token labels.
"""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/direct-token-selector-20261116'
OUT=ROOT/'results/direct-token-pattern-decoding-20261116'


def simplex_fit(signs,probabilities,weights,prior,ridge=.01):
    """Enumerate <=15 simplex faces; no labels or fitted hyperparameters."""
    c=signs.shape[1]
    h=signs.T@(weights[:,None]*signs)+ridge*np.eye(c)
    b=signs.T@(weights*probabilities)+ridge*prior
    best=None;best_loss=float('inf')
    for mask in range(1,1<<c):
        active=np.flatnonzero([(mask>>j)&1 for j in range(c)])
        k=len(active)
        matrix=np.block([[h[np.ix_(active,active)],np.ones((k,1))],[np.ones((1,k)),np.zeros((1,1))]])
        solution=np.linalg.solve(matrix,np.r_[b[active],1.])[:k]
        if solution.min() < -1e-8:continue
        p=np.zeros(c);p[active]=np.maximum(solution,0);p/=p.sum()
        loss=float(np.dot(weights,(signs@p-probabilities)**2)+ridge*np.sum((p-prior)**2))
        if loss<best_loss:best_loss=loss;best=p
    assert best is not None
    return best


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=np.load(SOURCE/'features.npz');names=d['feature_names'].tolist();x=d['x'];gold=d['y']
    columns=[names.index(f'rank{k}_normalized_ig') for k in range(4)]
    token_p=np.load(SOURCE/'sign-oof.npy')
    rows=json.loads((SOURCE/'questions.json').read_text())
    pattern_p=np.zeros_like(token_p);simplex_p=np.zeros_like(token_p)
    results=[];correct=dict(native=0,hamming=0,bce=0,simplex=0)
    pattern_inconsistent=images=0
    for row in rows:
        index=row['row_index']
        paired=json.loads((ROOT/f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
        letters=paired['letters'];c=len(letters)
        original=np.array([paired['baseline_full']['option_probabilities'][a] for a in letters])
        order=np.argsort(-original,kind='stable');prior=original[order]
        start,end=row['images'][0]['start'],row['images'][-1]['end'];sl=slice(start,end)
        signs=(x[sl][:,columns[:c]]>0).astype(float);q=token_p[sl]
        weights=np.concatenate([np.full(im['end']-im['start'],1/(len(row['images'])*(im['end']-im['start']))) for im in row['images']])
        pattern=(signs.astype(int)*(1<<np.arange(c))).sum(1)
        consensus=np.zeros_like(q)
        for value in np.unique(pattern):
            mask=pattern==value
            consensus[mask]=np.average(q[mask],weights=weights[mask])
            # Exact property audited with gold only, never passed to decoder.
            assert np.unique(gold[sl][mask]).size==1
            pattern_inconsistent+=np.unique(q[mask]>.5).size>1
            images+=1
        pattern_p[sl]=consensus
        decoded=simplex_fit(signs,q,weights,prior)
        simplex_p[sl]=signs@decoded
        hamming=signs.T@(weights*(2*q-1))
        clipped=np.clip(q,1e-4,1-1e-4)
        bce=signs.T@(weights*np.log(clipped/(1-clipped)))
        predictions={name:letters[order[int(value.argmax())]] for name,value in dict(native=prior,hamming=hamming,bce=bce,simplex=decoded).items()}
        for name,prediction in predictions.items():correct[name]+=prediction==paired['gold']
        results.append(dict(row_index=index,letters=letters,probabilities={letters[order[j]]:float(v) for j,v in enumerate(decoded)},
            targets=predictions,pattern_count=len(np.unique(pattern))))
    np.save(OUT/'pattern-oof.npy',pattern_p);np.save(OUT/'simplex-oof.npy',simplex_p)
    (OUT/'predictions.json').write_text(json.dumps(results,indent=2)+'\n')
    summary=dict(questions=len(rows),candidate_correct=correct,candidate_accuracy={k:v/len(rows) for k,v in correct.items()},
        direct_token_sign_accuracy=float(((token_p>.5)==gold).mean()),pattern_token_sign_accuracy=float(((pattern_p>.5)==gold).mean()),
        simplex_token_sign_accuracy=float(((simplex_p>.5)==gold).mean()),
        candidate_sign_pattern_groups=images,groups_with_inconsistent_direct_binary_predictions=int(pattern_inconsistent),
        policy='No training or test labels used in pattern averaging, Hamming/BCE decoding or simplex fitting. Their inputs are image-disjoint OOF direct token scores and original candidate signs/confidence. Gold used only in reported diagnostics.',
        simplex_objective='min_p sum_i w_i (S_i p - q_i)^2 + 0.01||p-native_prior||^2, p>=0, sum(p)=1. Equal image weighting; fixed regularizer, no sweep.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
