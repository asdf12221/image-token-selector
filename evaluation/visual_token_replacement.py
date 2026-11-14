"""Copy original same-image top-IG tokens into positions previously mean-filled."""
import hashlib
import random


def top10_donor_plan(importance, keep_percent, row_index, image_index, seed):
    """Stateless per-image RNG; all retention ratios share the same donor draws."""
    n = len(importance)
    assert 0 <= keep_percent <= 100
    ordered = sorted(range(n), key=lambda j: (-importance[j], j))
    kept = ordered[:n * keep_percent // 100]
    pool = ordered[:n * 10 // 100]
    assert pool, 'No token in floor(N * 10%) donor pool'
    local_seed = int.from_bytes(hashlib.sha256(
        f'{seed}:{row_index}:{image_index}'.encode()).digest()[:8], 'big')
    generator = random.Random(local_seed)
    # Draw for every original position, including retained ones, so masks/ratios
    # cannot advance the random stream differently. Retained vectors stay original.
    sources = [pool[generator.randrange(len(pool))] for _ in range(n)]
    for j in kept:
        sources[j] = j
    return {'tokens': n, 'retained': len(kept), 'kept_indices': kept,
            'donor_pool_indices': pool, 'source_indices': sources, 'rng_seed': local_seed}


def retain_with_random_top10(features, scores, keep_percent, row_index, seed):
    import torch
    assert len(features) == len(scores)
    outputs, checks = [], []
    for image_index, (x, importance) in enumerate(zip(features, scores)):
        assert len(x) == len(importance)
        plan = top10_donor_plan(importance.detach().cpu().tolist(), keep_percent,
                                row_index, image_index, seed)
        source_indices = torch.tensor(plan['source_indices'], dtype=torch.long, device=x.device)
        changed = x.index_select(0, source_indices)
        kept = torch.tensor(plan['kept_indices'], dtype=torch.long, device=x.device)
        assert torch.equal(changed.index_select(0, kept), x.index_select(0, kept))
        mask = torch.ones(len(x), dtype=torch.bool, device=x.device)
        mask[kept] = False
        pool = set(plan['donor_pool_indices'])
        kept_set = set(plan['kept_indices'])
        assert all(plan['source_indices'][j] in pool for j in range(len(x)) if j not in kept_set)
        assert torch.equal(changed[mask], x.index_select(0, source_indices)[mask])
        outputs.append(changed)
        checks.append(dict(plan, replacement='random-top10', donor_percent=10,
                           retained_unchanged=True, others_equal_sampled_original_token=True))
    return tuple(outputs), checks
