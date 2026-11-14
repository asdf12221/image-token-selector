"""Replace selected visual positions with the original same-image mean."""


def replace_selected_with_mean(features, indices_per_image):
    import torch
    assert len(features) == len(indices_per_image)
    changed, checks = [], []
    for image_index, (x, indices) in enumerate(zip(features, indices_per_image)):
        assert x.ndim == 2 and torch.isfinite(x).all()
        assert len(indices) == len(set(indices))
        assert all(0 <= i < len(x) for i in indices)
        # Match historical mean ablations: CUDA FP32 reduction, then original dtype.
        mean = x.float().mean(0).to(x.dtype)
        mask = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        mask[torch.tensor(indices, dtype=torch.long, device=x.device)] = True
        z = x.clone()
        z[mask] = mean
        selected_exact = torch.equal(z[mask], mean.expand_as(x)[mask])
        others_exact = torch.equal(z[~mask], x[~mask])
        assert selected_exact and others_exact
        changed.append(z)
        checks.append(dict(image_index=image_index, tokens=len(x), replaced=len(indices),
                           replaced_indices=list(indices), selected_equal_original_mean=selected_exact,
                           unselected_unchanged=others_exact, mean_compute_device=str(x.device),
                           actually_changed_tokens=int((z != x).any(-1).sum())))
    return tuple(changed), checks
