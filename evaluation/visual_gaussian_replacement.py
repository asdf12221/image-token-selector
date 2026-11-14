"""Replace non-retained tokens with per-image mean plus independent Gaussian noise."""
import hashlib
import math


def gaussian_seed(seed, row_index, image_index):
    return int.from_bytes(hashlib.sha256(
        f'gaussian:{seed}:{row_index}:{image_index}'.encode()).digest()[:8], 'big')


def retain_with_gaussian_mean(features, scores, keep_percent, row_index,
                              seed=20261103, noise_scale=0.1):
    import torch
    assert 0 <= keep_percent <= 100 and math.isfinite(noise_scale) and noise_scale >= 0
    assert len(features) == len(scores)
    outputs, checks = [], []
    for image_index, (original, importance) in enumerate(zip(features, scores)):
        assert original.ndim == 2 and original.shape[0] > 0 and importance.ndim == 1
        assert len(importance) == len(original) and torch.isfinite(importance).all()
        n, width = original.shape
        ranked = sorted(range(n), key=lambda j: (-float(importance[j]), j))
        kept = ranked[:n * keep_percent // 100]
        original_fp32 = original.float()
        mean = original_fp32.mean(0)
        # Population std across original token positions, separately per channel.
        std = original_fp32.std(0, unbiased=False)
        local_seed = gaussian_seed(seed, row_index, image_index)
        generator = torch.Generator(device='cpu').manual_seed(local_seed)
        samples = torch.randn((n, width), generator=generator, dtype=torch.float32, device='cpu')
        filled = (mean + noise_scale * std * samples.to(original.device)).to(original.dtype)
        mask = torch.zeros(n,dtype=torch.bool,device=original.device)
        mask[kept] = True
        changed = filled.clone()
        changed[mask] = original[mask]
        assert torch.equal(changed[mask], original[mask])
        assert torch.equal(changed[~mask], filled[~mask])
        outputs.append(changed)
        checks.append(dict(tokens=n, feature_dim=width, retained=len(kept), kept_indices=kept,
            replacement='mean-gaussian', noise_scale=noise_scale, noise_mode='independent-per-position',
            noise_std_definition='same-image per-channel population std across original tokens',
            rng_seed=local_seed, gaussian_samples_sha256=hashlib.sha256(samples.numpy().tobytes()).hexdigest(),
            retained_unchanged=True, others_equal_gaussian_mean=True,
            std_min=float(std.min()), std_max=float(std.max()), std_mean=float(std.mean())))
    return tuple(outputs), checks
