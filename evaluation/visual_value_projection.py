"""Selected visual V projection scaling during standard prompt prefill.

The hook runs after W_v and before reshape/cache update/attention. Decode-time
text projections are passed through unchanged. No split-prefill is involved.
"""
import math


class VisualValueProjection:
    def __init__(self, model, positions, prompt_length, factor):
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError('factor must be finite and positive')
        if len(positions) != len(set(positions)) or any(j < 0 or j >= prompt_length for j in positions):
            raise ValueError('Invalid visual positions')
        self.model = model
        self.positions = list(positions)
        self.prompt_length = prompt_length
        self.factor = factor
        self.handles = []
        self.audit = []
        self.seen = set()
        self.decode_calls = {}

    def __enter__(self):
        for index, layer in enumerate(self.model.model.language_model.layers):
            if layer.block_type != 'full_attention':
                continue
            def hook(module, args, values, layer_index=index):
                import torch
                assert values.ndim == 3 and values.shape[0] == 1
                if values.shape[1] == 1:
                    assert layer_index in self.seen, 'Decode encountered before full prompt'
                    self.decode_calls[layer_index] = self.decode_calls.get(layer_index, 0) + 1
                    return values
                assert values.shape[1] == self.prompt_length
                assert layer_index not in self.seen, 'Repeated prefill must not compound scaling'
                self.seen.add(layer_index)
                idx = torch.tensor(self.positions, dtype=torch.long, device=values.device)
                mask = torch.ones(self.prompt_length, dtype=torch.bool, device=values.device)
                mask[idx] = False
                changed = values
                if self.factor != 1 and self.positions:
                    changed = values.clone()
                    changed.index_copy_(1, idx, values.index_select(1, idx) * self.factor)
                assert torch.equal(changed[:, mask], values[:, mask])
                assert torch.equal(changed.index_select(1, idx), values.index_select(1, idx) * self.factor)
                assert torch.isfinite(changed).all()
                self.audit.append(dict(layer=layer_index,selected=len(self.positions),
                    prompt_tokens=self.prompt_length,selected_values_exact=True,
                    unselected_values_unchanged=True,intervention='v_proj output only',
                    qk_projection_unmodified=True,linear_state_directly_modified=False))
                return changed
            self.handles.append(layer.self_attn.v_proj.register_forward_hook(hook))
        if not self.handles:
            raise ValueError('No full-attention V projections')
        return self

    def __exit__(self, exc_type, exc_value, tb):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        if exc_type is None:
            assert len(self.seen) == len(self.audit) > 0
