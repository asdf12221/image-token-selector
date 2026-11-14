"""Signed integrated gradients of post-merger visual tokens, with fixed targets."""
import contextlib
import functools


def per_image_means(features):
    return tuple(x.float().mean(0).to(x.dtype) for x in features)


def integrated_gradients(features, evaluate, steps=50, progress=None):
    """Right-endpoint Riemann rule at k/K; gradients are with respect to X^(k)."""
    import torch
    assert steps > 0
    means = per_image_means(features)
    delta = tuple(x.float() - m.float() for x, m in zip(features, means))
    gradients = tuple(torch.zeros_like(d) for d in delta)
    last_value = None
    for k in range(1, steps + 1):
        points = tuple((m.float() + (k / steps) * d).detach().requires_grad_(True)
                       for m, d in zip(means, delta))
        with torch.enable_grad():
            value = evaluate(points)
            assert value.ndim == 0 and torch.isfinite(value)
            grads = torch.autograd.grad(value, points, create_graph=False)
        for total, grad in zip(gradients, grads):
            assert torch.isfinite(grad).all(), 'Nonfinite input gradient'
            total.add_(grad.detach())
        last_value = float(value.detach())
        if progress:
            progress(k, steps, last_value)
        del value, grads, points
    scores = tuple((d * (g / steps)).sum(-1).detach() for d, g in zip(delta, gradients))
    with torch.no_grad():
        baseline = float(evaluate(tuple(m.float().expand_as(x) for m, x in zip(means, features))))
    total_ig = sum(float(s.sum()) for s in scores)
    return scores, {'steps': steps, 'score_original': last_value,
                    'score_mean_baseline': baseline, 'ig_sum': total_ig,
                    'completeness_residual': total_ig - (last_value - baseline)}


def top_token_indices(scores, keep_percent):
    import torch
    assert 0 <= keep_percent <= 100
    # Stable tie breaking preserves the original token index.
    return torch.argsort(scores, descending=True, stable=True)[:len(scores) * keep_percent // 100]


def retain_top_tokens(features, scores, keep_percent):
    import torch
    assert len(features) == len(scores)
    outputs, checks = [], []
    for x, importance, mean in zip(features, scores, per_image_means(features)):
        assert len(x) == len(importance)
        keep = top_token_indices(importance, keep_percent).to(x.device)
        mask = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        mask[keep] = True
        changed = mean.expand_as(x).clone()
        changed[keep] = x[keep]
        assert torch.equal(changed[mask], x[mask])
        assert torch.equal(changed[~mask], mean.expand_as(x)[~mask])
        outputs.append(changed)
        checks.append({'tokens': len(x), 'retained': len(keep),
                       'retained_unchanged': True, 'others_equal_original_mean': True,
                       'kept_indices': keep.cpu().tolist()})
    return tuple(outputs), checks


def checkpoint_decoder_for_attribution(model):
    """Checkpoint only gradient-enabled decoder calls; preserve eval/generation behavior."""
    import torch
    from torch.utils.checkpoint import checkpoint
    for layer in model.model.language_model.layers:
        original = layer.forward

        def wrapper(*args, _forward=original, **kwargs):
            hidden = args[0] if args else kwargs.get('hidden_states')
            if torch.is_grad_enabled() and hidden is not None and hidden.requires_grad:
                return checkpoint(functools.partial(_forward, **kwargs), *args,
                                  use_reentrant=False, preserve_rng_state=False)
            return _forward(*args, **kwargs)

        layer.forward = wrapper


def activation_offload(enabled=True):
    import torch
    return torch.autograd.graph.save_on_cpu(pin_memory=True) if enabled else contextlib.nullcontext()
