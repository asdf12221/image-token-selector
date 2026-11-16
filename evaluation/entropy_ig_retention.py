"""Candidate entropy and whole-token signed-IG retention utilities."""
import hashlib
import math
import random


def candidate_entropy(logits):
    """Natural-log entropy, temperature one, differentiable FP32 normalization."""
    log_p = logits.float().log_softmax(dim=-1)
    return -(log_p.exp() * log_p).sum(dim=-1)


def retained_indices(scores, rule):
    if not all(math.isfinite(x) for x in scores):
        raise ValueError('Nonfinite attribution')
    if rule == 'entropy-top50':
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:len(scores)//2]
    if rule == 'gold-positive':
        return [i for i, x in enumerate(scores) if x > 0]
    raise ValueError(rule)


def matched_random_indices(length, count, row_index, image_index, seed=20261115):
    assert 0 <= count <= length
    derived = int.from_bytes(hashlib.sha256(f'{seed}:{row_index}:{image_index}'.encode()).digest()[:8], 'big')
    indices = list(range(length))
    random.Random(derived).shuffle(indices)
    return indices[:count]


def retain_indices(features, chosen):
    import torch
    from evaluation.visual_ig import per_image_means
    assert len(features) == len(chosen)
    result, audit = [], []
    for original, mean, indices in zip(features, per_image_means(features), chosen):
        assert len(indices) == len(set(indices)) and all(0 <= i < len(original) for i in indices)
        mask = torch.zeros(len(original), dtype=torch.bool, device=original.device)
        mask[indices] = True
        changed = mean.expand_as(original).clone()
        changed[mask] = original[mask]
        assert torch.equal(changed[mask], original[mask])
        assert torch.equal(changed[~mask], mean.expand_as(original)[~mask])
        result.append(changed)
        audit.append(dict(tokens=len(original), retained=len(indices), kept_indices=indices,
            retained_unchanged=True, others_equal_original_mean=True))
    return tuple(result), audit
