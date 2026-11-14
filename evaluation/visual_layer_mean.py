"""Per-image mean replacement of visual hidden tokens after one decoder block."""


class VisualLayerMean:
    def __init__(self, model, layer_index, image_positions, selected_positions, prompt_length):
        self.model = model
        self.layer_index = layer_index
        self.image_positions = [list(p) for p in image_positions]
        self.selected = set(selected_positions)
        self.prompt_length = prompt_length
        flat = [p for group in self.image_positions for p in group]
        assert len(flat) == len(set(flat)) and self.selected <= set(flat)
        assert all(0 <= p < prompt_length for p in flat)
        self.audit = []
        self.prefill_calls = 0
        self.decode_calls = 0

    def __enter__(self):
        import torch

        def hook(module, args, hidden):
            assert torch.is_tensor(hidden) and hidden.ndim == 3 and hidden.shape[0] == 1
            if hidden.shape[1] == 1:
                assert self.prefill_calls == 1
                self.decode_calls += 1
                return hidden
            assert hidden.shape[1] == self.prompt_length and self.prefill_calls == 0
            self.prefill_calls += 1
            changed = hidden.clone()
            visual = torch.zeros(self.prompt_length, dtype=torch.bool, device=hidden.device)
            for positions in self.image_positions:
                idx = torch.tensor(positions, device=hidden.device, dtype=torch.long)
                visual[idx] = True
                original = hidden.index_select(1, idx)
                mean = original.float().mean(dim=1, keepdim=True).to(hidden.dtype)
                kept = [p for p in positions if p in self.selected]
                replaced = [p for p in positions if p not in self.selected]
                if replaced:
                    ri = torch.tensor(replaced, device=hidden.device, dtype=torch.long)
                    changed.index_copy_(1, ri, mean.expand(1, len(replaced), hidden.shape[-1]))
                    assert torch.equal(changed.index_select(1, ri), mean.expand(1, len(replaced), hidden.shape[-1]))
                if kept:
                    ki = torch.tensor(kept, device=hidden.device, dtype=torch.long)
                    assert torch.equal(changed.index_select(1, ki), hidden.index_select(1, ki))
                self.audit.append(dict(tokens=len(positions), retained=len(kept), replaced=len(replaced),
                    selected_unchanged=True, others_equal_current_layer_original_image_mean=True))
            assert torch.equal(changed[:, ~visual], hidden[:, ~visual])
            assert torch.isfinite(changed).all()
            return changed

        self.handle = self.model.model.language_model.layers[self.layer_index].register_forward_hook(hook)
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.handle.remove()
        if exc_type is None:
            assert self.prefill_calls == 1 and len(self.audit) == len(self.image_positions)
