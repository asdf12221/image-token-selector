"""Select visual tokens from candidate IGs without receiving a correct answer.

For a new, external question, use the five-fold model ensemble. For any of the
2739 benchmark questions used to train these artifacts, only its held-out fold
model is an honest prediction; the ensemble contains training exposure to it.
"""
from pathlib import Path
import numpy as np


def certified_token_sets(candidate_ig, letters=None):
    """Exact positive/negative certificates under the enumerated target set."""
    letters=list(candidate_ig) if letters is None else list(letters)
    if set(letters)!=set(candidate_ig) or not letters:
        raise ValueError('Candidate keys must match the complete option list.')
    counts={len(candidate_ig[c]) for c in letters}
    if len(counts)!=1:
        raise ValueError('Every candidate must describe the same images.')
    result=[]
    for j in range(next(iter(counts))):
        a=np.asarray([candidate_ig[c][j] for c in letters],dtype=float)
        if a.ndim!=2 or not np.isfinite(a).all():
            raise ValueError('Each image requires a finite candidate-by-token IG matrix.')
        positive=(a>0).all(0);negative=(a<=0).all(0)
        result.append(dict(positive=np.flatnonzero(positive).tolist(),
            nonpositive=np.flatnonzero(negative).tolist(),
            ambiguous=np.flatnonzero(~positive&~negative).tolist()))
    return result


class DirectIGTokenSelector:
    def __init__(self,model_directory,setting='sign',fold=None):
        import joblib
        if setting not in ('sign','mass_weighted'):
            raise ValueError('Unknown training objective.')
        if fold is not None and fold not in range(5):
            raise ValueError('Fold must be one of 0..4, or None for new-question ensemble.')
        self.directory=Path(model_directory)
        self.models=[joblib.load(self.directory/f'{setting}-fold{k}.joblib') for k in (range(5) if fold is None else [fold])]
        self.setting=setting
        self.fold=fold
        with np.load(self.directory/'features.npz') as data:
            self.feature_names=data['feature_names'].tolist()

    def select(self,candidate_ig,option_probabilities,layer_logits,letters=None,threshold=.5,keep_fraction=None):
        """Inputs are original-prompt observables; no answer/label parameter.

        layer_logits: 32 by C, in the specified letters order.
        candidate_ig[c]: one length-N vector per image, 50-step raw-logit IG.
        keep_fraction=None predicts the positive set; a fraction imposes top-k.
        """
        from scripts.train_direct_token_selector import image_features
        from threadpoolctl import threadpool_limits
        letters=list(candidate_ig) if letters is None else list(letters)
        if not 2<=len(letters)<=4:
            raise ValueError('These trained artifacts support 2, 3 or 4 options.')
        certificates=certified_token_sets(candidate_ig,letters)
        p=np.array([option_probabilities[c] for c in letters],dtype=float)
        z=np.asarray(layer_logits,dtype=float)
        if z.shape!=(32,len(letters)) or not np.isfinite(z).all():
            raise ValueError('Expected 32 finite per-layer candidate-logit vectors.')
        if (p<0).any() or not np.isfinite(p).all() or not np.isclose(p.sum(),1.,atol=1e-5):
            raise ValueError('Original candidate probabilities must be normalized.')
        if keep_fraction is not None and not 0<=keep_fraction<=1:
            raise ValueError('keep_fraction must lie in [0,1].')
        result=[]
        for j,certificate in enumerate(certificates):
            a=np.asarray([candidate_ig[c][j] for c in letters],dtype=float)
            x,names=image_features(a,p,z,len(certificates))
            if names!=self.feature_names:
                raise ValueError('Feature definition does not match trained artifacts.')
            with threadpool_limits(limits=4):
                score=np.mean([model.predict_proba(x)[:,1] for model in self.models],axis=0).astype(np.float32)
            score[certificate['positive']]=1.;score[certificate['nonpositive']]=0.
            keep=np.flatnonzero(score>threshold) if keep_fraction is None else np.argsort(-score,kind='stable')[:int(len(score)*keep_fraction)]
            result.append(dict(scores=score.tolist(),kept_indices=keep.tolist(),certificates=certificate))
        return result
