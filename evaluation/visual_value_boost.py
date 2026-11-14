"""LoRe-inspired selected-position cached-V scaling for hybrid Qwen3.5.

Only full-attention cache values are scaled, once, before the final prompt
token is processed. Other cache values/keys and linear recurrent state stay
exactly unchanged at the intervention boundary.
"""
import copy
import hashlib
import math
import random


def selected_positions(input_ids, image_token_id, tokens_per_image, scores, percent,
                       target, row_index, seed=20261103):
    import torch
    if not 0 <= percent <= 100 or target not in ('model', 'gold', 'random'):
        raise ValueError('Invalid selection')
    assert input_ids.ndim == 2 and input_ids.shape[0] == 1
    positions = torch.nonzero(input_ids[0] == image_token_id).flatten().cpu().tolist()
    assert len(positions) == sum(tokens_per_image)
    assert len(scores) == len(tokens_per_image)
    offset = 0
    checks = []
    selected = []
    for image, (n, values) in enumerate(zip(tokens_per_image, scores)):
        assert len(values) == n and all(math.isfinite(x) for x in values)
        if target == 'random':
            order = list(range(n))
            derived = int.from_bytes(hashlib.sha256(f'{seed}:{row_index}:{image}'.encode()).digest()[:8], 'big')
            random.Random(derived).shuffle(order)
        else:
            order = sorted(range(n), key=lambda j: (-values[j], j))
        chosen = order[:n * percent // 100]
        mapped = [positions[offset + j] for j in chosen]
        selected.extend(mapped)
        checks.append(dict(image=image, tokens=n, selected=len(chosen),
                           selected_indices=chosen, sequence_positions=mapped))
        offset += n
    assert len(selected) == len(set(selected))
    assert all(input_ids[0, j].item() == image_token_id for j in selected)
    return selected, checks


def clone_and_boost(cache, layer_types, positions, factor):
    import torch
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('factor must be positive and finite')
    assert len(positions) == len(set(positions))
    assert len(cache.layers) == len(layer_types)
    boosted = copy.deepcopy(cache)
    audit = []
    for index, (kind, old, new) in enumerate(zip(layer_types, cache.layers, boosted.layers)):
        if kind == 'full_attention':
            v = old.values
            assert v is not None and v.ndim == 4 and v.shape[0] == 1
            assert all(0 <= j < v.shape[-2] for j in positions)
            keep = torch.ones(v.shape[-2], dtype=torch.bool, device=v.device)
            idx = torch.tensor(positions, dtype=torch.long, device=v.device)
            keep[idx] = False
            if factor != 1 and positions:
                new.values.index_copy_(-2, idx, v.index_select(-2, idx) * factor)
            assert torch.equal(new.keys, old.keys)
            assert torch.equal(new.values[..., keep, :], old.values[..., keep, :])
            assert torch.equal(new.values.index_select(-2, idx), v.index_select(-2, idx) * factor)
            assert torch.isfinite(new.values).all()
            audit.append(dict(layer=index, tokens=v.shape[-2], selected=len(positions),
                keys_unchanged=True, unselected_values_unchanged=True, selected_values_exact=True))
        else:
            assert kind == 'linear_attention'
            for name in ('conv_states', 'recurrent_states'):
                before, after = getattr(old, name), getattr(new, name)
                assert len(before) == len(after)
                if isinstance(before, dict):
                    assert before.keys() == after.keys()
                    pairs = ((before[k], after[k]) for k in before)
                else:
                    pairs = zip(before, after)
                for a, b in pairs:
                    if a is None: assert b is None
                    else: assert torch.equal(a, b)
    assert len(audit) == sum(t == 'full_attention' for t in layer_types) > 0
    return boosted, audit
