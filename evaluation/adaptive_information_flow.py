"""AIF fixed-ratio port of kaist-ami/AIF (336cec5) to Qwen image prompts."""
from contextlib import contextmanager

import torch


def entropy_mask(layer_peaks, ratio, eps=1e-10):
    """[layers, heads, visual keys] -> head-averaged layer entropy and mask."""
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must lie in [0, 1]")
    peaks = torch.stack(layer_peaks).float()
    p = peaks / (peaks.sum(dim=0, keepdim=True) + eps)
    entropy = (-p * (p + eps).log()).sum(dim=0).mean(dim=0)
    # Strict comparison (including ties) matches upstream infer_image.py.
    return entropy, entropy > torch.quantile(entropy, 1 - ratio)


def blocked_edges(visual_keys, text_queries, q_len, kv_len, device):
    """Map local query rows to absolute positions for prefill or cached decode."""
    positions = torch.arange(kv_len - q_len, kv_len, device=device)
    q = positions >= len(text_queries)  # all generated positions are text
    inside = positions < len(text_queries)
    q[inside] = text_queries.to(device)[positions[inside]]
    keys = torch.zeros(kv_len, dtype=torch.bool, device=device)
    keys[visual_keys.to(device)] = True
    return q[:, None] & keys[None, :]


class AIF:
    """Single unpadded image example, eager attention, dynamic KV cache."""

    def __init__(self, model, input_ids):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("AIF expects one prompt")
        self.model = model
        lm = model.model.language_model
        layers = [(i, layer.self_attn) for i, layer in enumerate(lm.layers)
                  if hasattr(layer, "self_attn")]
        if len(layers) < 2 or lm.config._attn_implementation != "eager":
            raise ValueError("AIF needs at least two eager self-attention layers")
        if any(getattr(layer, "sliding_window", None) is not None for _, layer in layers):
            raise ValueError("AIF does not support sliding-window KV caches")
        self.indices, self.layers = zip(*layers)
        image = input_ids[0].cpu().eq(model.config.image_token_id)
        self.visual_keys = image.nonzero().flatten()
        if not len(self.visual_keys):
            raise ValueError("No image tokens in the prompt")
        positions = torch.arange(len(image))
        # Preserve image-to-image attention. With several interleaved images,
        # earlier non-image rows have no causal access to later image keys.
        self.text_queries = ~image & (positions > self.visual_keys[0])
        if not self.text_queries.any():
            raise ValueError("No text following image tokens")

    @staticmethod
    def _feed(inputs):
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None and (attention_mask.ndim != 2 or not attention_mask.bool().all()):
            raise ValueError("AIF expects an unpadded prompt")
        return inputs

    @torch.inference_mode()
    def probe(self, inputs, ratio):
        peaks = []

        def capture(_module, _args, output):
            att = output[1]
            if att is None:
                raise RuntimeError("Probe did not receive eager attention probabilities")
            keys = self.visual_keys.to(att.device)
            # Reduce immediately instead of saving each layer's attention matrix.
            rows = self.text_queries.to(att.device).nonzero().flatten()
            values = att[0].index_select(-2, rows).index_select(-1, keys)
            peaks.append(values.amax(dim=-2).float().cpu())

        hooks = []
        try:
            for layer in self.layers:
                hooks.append(layer.register_forward_hook(capture))
            self.model.model.rope_deltas = None
            self.model.model(**self._feed(inputs), use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        if len(peaks) != len(self.layers):
            raise RuntimeError("Probe did not visit all intended attention layers")
        return entropy_mask(peaks, ratio)

    @contextmanager
    def mask_attention(self, selected):
        if selected.shape != self.visual_keys.shape or selected.dtype != torch.bool:
            raise ValueError("Expected one selection bit per image token")
        keys = self.visual_keys[selected.cpu()]
        if not len(keys):
            yield
            return
        applied = {}

        def mask(_module, args, kwargs):
            original = kwargs["attention_mask"]
            if original is None or original.ndim != 4 or not original.is_floating_point():
                raise RuntimeError("Expected an eager additive causal mask")
            # Usually the decoder shares a mask tensor across its full layers.
            # Keep only masks for the current forward pass, including sharding.
            k = (original.device, original.dtype)
            hit = applied.get(k)
            if hit is None or hit[0] is not original:
                edges = blocked_edges(keys, self.text_queries, *original.shape[-2:], original.device)
                hit = applied[k] = (original, original.masked_fill(
                    edges, torch.finfo(original.dtype).min))
            return args, {**kwargs, "attention_mask": hit[1]}

        hooks = []
        try:
            for layer in self.layers:
                hooks.append(layer.register_forward_pre_hook(mask, with_kwargs=True))
            yield
        finally:
            for hook in hooks:
                hook.remove()

    @torch.inference_mode()
    def generate(self, inputs, max_new_tokens, selected=None):
        self.model.model.rope_deltas = None
        with self.mask_attention(torch.zeros_like(self.visual_keys, dtype=torch.bool)
                                 if selected is None else selected):
            return self.model.generate(**self._feed(inputs), do_sample=False, num_beams=1,
                                       use_cache=True, cache_implementation="dynamic",
                                       max_new_tokens=max_new_tokens)[0, inputs["input_ids"].shape[1]:]
