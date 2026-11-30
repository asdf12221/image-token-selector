"""Extract mechanistic interpretability data for 5 SpinBench cases on Qwen3.5-9B."""
import base64
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    SHUFFLE_LLM_INPUT_TOKENS='0',
    SHUFFLE_IMAGE_PATCH_TOKENS='0',
    TOKENIZERS_PARALLELISM='false',
    HF_HUB_OFFLINE='1',
)

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
OUT = REPO / 'results/interpretability-case-viz-20261129'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from evaluation import models, protocols
from evaluation.entropy_ig_retention import retain_indices
from evaluation.patch_embedding_ig import spatial_grid
from evaluation.visual_ig import (
    activation_offload,
    checkpoint_decoder_for_attribution,
    integrated_gradients,
    top_token_indices,
)
from scripts.run_pre_ig_option_reorder import reorder
from scripts.run_spinbench_pre_ig_prune import groups_for_mask
from scripts.run_visual_ig_ablation import prepare

protocols.ROOT = RES
models.ROOT = RES

ROW_INDICES = [1830, 2530, 297, 2419, 1291]
FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]


def encode_unsigned(arr, fixed_scale=None):
    arr = np.asarray(arr, dtype=np.float32)
    scale = float(arr.max()) if fixed_scale is None else float(fixed_scale)
    if scale <= 0.0:
        q = np.zeros(arr.shape, dtype=np.uint8)
        scale = 0.0
    else:
        q = np.clip(np.round(255.0 * arr / scale), 0, 255).astype(np.uint8)
    return {
        'scale': round(scale, 8),
        'b64': base64.b64encode(q.tobytes()).decode('ascii'),
        'shape': [int(x) for x in arr.shape],
        'signed': False,
    }


def encode_signed(arr):
    arr = np.asarray(arr, dtype=np.float32)
    absmax = float(np.abs(arr).max())
    if absmax <= 0.0:
        q = np.full(arr.shape, 128, dtype=np.uint8)
        absmax = 0.0
    else:
        q = np.clip(np.round(127.0 * arr / absmax) + 128.0, 1, 255).astype(np.uint8)
    return {
        'scale': round(absmax, 8),
        'b64': base64.b64encode(q.tobytes()).decode('ascii'),
        'shape': [int(x) for x in arr.shape],
        'signed': True,
    }


def set_attn_impl(model, impl):
    lm = model.model.language_model
    lm.config._attn_implementation = impl
    for idx in FULL_ATTN_LAYERS:
        lm.layers[idx].self_attn.config._attn_implementation = impl


def load_hist(row_idx):
    pre_p = REPO / f'results/full-pre-ig-option-reorder-20261119/rows/{row_idx:05d}.json'
    post_p = REPO / f'results/spinbench-post-ig-option-reorder-20261120/rows/{row_idx:05d}.json'
    prune_p = REPO / f'results/spinbench-pre-ig-prune-option-reorder-20261120/rows/{row_idx:05d}.json'
    pre = json.loads(pre_p.read_text())
    post = json.loads(post_p.read_text())
    prune = json.loads(prune_p.read_text())
    return pre, post, prune


def cond_summary(c):
    if 'terminal_correct' in c:
        ok = bool(c['terminal_correct'])
    else:
        ok = bool(c['score']['correct'])
    return {
        'prediction': c['prediction'],
        'terminal_letter': c.get('terminal_letter') or c.get('score', {}).get('parsed'),
        'mapped_original_letter': c.get('mapped_original_letter'),
        'correct': ok,
    }


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = protocols.load_rows('spinbench')
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    tok = adapter.processor.tokenizer
    vision = model.model.visual
    lm = model.model.language_model
    norm = lm.norm
    lm_head = model.lm_head
    norm_dev = norm.weight.device
    head_dev = lm_head.weight.device
    merge = model.config.vision_config.spatial_merge_size ** 2
    assert merge == 4

    extracted = {}

    for row_idx in ROW_INDICES:
        print(f'\n=== Processing Row {row_idx} ===', flush=True)
        row = rows[row_idx]
        hist_pre, hist_post, hist_prune = load_hist(row_idx)
        new_to_orig = hist_pre['new_to_original']
        spec = reorder(row, new_to_orig)
        order = spec['image_order']
        assert order == hist_pre['image_order']
        gold = row['answer'].strip()
        letters = list(spec['letters'])
        reordered_gold = letters[new_to_orig.index(letters.index(gold))]
        assert gold == hist_post['gold'] and new_to_orig == hist_post['new_to_original']

        target_orig_id = tok.encode(gold, add_special_tokens=False)[0]
        cand_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
        reordered_gold_idx = letters.index(reordered_gold)

        original = prepare(adapter, protocols.sample('spinbench', row))
        reordered = prepare(adapter, protocols.sample('spinbench', spec))

        orig_pixels = original.pop('pixel_values')
        reord_pixels = reordered.pop('pixel_values')
        del reord_pixels

        grids = original.image_grid_thw.tolist()
        with torch.no_grad():
            out = model.model.get_image_features(orig_pixels, original.image_grid_thw, return_dict=True)
            full = tuple(out.pooler_output)
            sizes = [len(x) for x in full]
            points = tuple(out.last_hidden_state.split([s * merge for s in sizes]))
        del orig_pixels, out

        aff = dict(original)
        aff['position_ids'], _ = model.model.get_rope_index(
            input_ids=aff['input_ids'],
            mm_token_type_ids=aff['mm_token_type_ids'],
            image_grid_thw=aff['image_grid_thw'],
            attention_mask=aff['attention_mask'],
        )
        reord_aff = dict(reordered)
        reord_aff['position_ids'], _ = model.model.get_rope_index(
            input_ids=reord_aff['input_ids'],
            mm_token_type_ids=reord_aff['mm_token_type_ids'],
            image_grid_thw=reord_aff['image_grid_thw'],
            attention_mask=reord_aff['attention_mask'],
        )

        def project(xs):
            return vision.merger(torch.cat([x.to(full[0].dtype) for x in xs])).split(sizes)

        def payload(xs):
            return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

        def value_pre(xs):
            h = model.model(
                **aff,
                mm_encoder_outputs=payload(project(xs)),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[:, -1:, :]
            return torch.nn.functional.linear(
                h,
                lm_head.weight[target_orig_id:target_orig_id + 1],
                None if lm_head.bias is None else lm_head.bias[target_orig_id:target_orig_id + 1],
            ).float().reshape(())

        def value_post(xs):
            xs_cast = tuple(x.to(full[0].dtype) for x in xs)
            h = model.model(
                **aff,
                mm_encoder_outputs=payload(xs_cast),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[:, -1:, :]
            return torch.nn.functional.linear(
                h,
                lm_head.weight[target_orig_id:target_orig_id + 1],
                None if lm_head.bias is None else lm_head.bias[target_orig_id:target_orig_id + 1],
            ).float().reshape(())

        with activation_offload():
            pre_scores, pre_diag = integrated_gradients(points, value_pre, steps=1)
            post_scores, post_diag = integrated_gradients(full, value_post, steps=1)

        pre_kept = [top_token_indices(s, 50).tolist() for s in pre_scores]
        post_kept = [top_token_indices(s, 50).tolist() for s in post_scores]
        with torch.no_grad():
            pre_changed, _ = retain_indices(points, pre_kept)
            pre_masked = project(pre_changed)
            post_masked, _ = retain_indices(full, post_kept)

        # Kept fraction per post-merger 2x2 group (values in {0, 0.25, 0.5, 0.75, 1.0})
        kept_frac = [
            np.bincount(np.asarray(pre_kept[j], dtype=np.int64) // merge, minlength=sizes[j]).astype(np.float32) / float(merge)
            for j in range(len(sizes))
        ]
        n_visual_total = sum(sizes)
        chance_share = float(sum(float(kf.sum()) for kf in kept_frac) / max(n_visual_total, 1))

        # Prune preparation on reordered prompt (for logit lens comparison)
        prune_groups = [groups_for_mask(sizes[j], merge, pre_kept[j]) for j in range(len(sizes))]
        ids_reord = reordered.input_ids
        attn_reord = reordered.attention_mask
        n_reord = ids_reord.shape[-1]
        visual_reord = (ids_reord[0] == model.config.image_token_id).nonzero().flatten()
        slots_reord = visual_reord.split([sizes[j] for j in order])
        rope_reord, _ = model.model.get_rope_index(
            input_ids=ids_reord,
            mm_token_type_ids=reordered.mm_token_type_ids,
            image_grid_thw=reordered.image_grid_thw,
            attention_mask=attn_reord,
        )
        keep_seq = torch.ones(n_reord, dtype=torch.bool, device=ids_reord.device)
        keep_seq[visual_reord] = False
        gathered_prune = []
        for j, positions in zip(order, slots_reord):
            gidx = torch.as_tensor(prune_groups[j], device=ids_reord.device, dtype=torch.long)
            keep_seq[positions.index_select(0, gidx)] = True
            x = points[j].reshape(sizes[j], merge, -1)
            gathered_prune.append(x.index_select(0, gidx.to(x.device)).flatten(0, 1))
        with torch.no_grad():
            prune_feats = vision.merger(
                torch.cat([g.to(full[0].dtype) for g in gathered_prune])
            ).split([len(prune_groups[j]) for j in order])
        short_ids = ids_reord[:, keep_seq]
        short_attn = attn_reord[:, keep_seq]
        reduced_len = short_ids.shape[1]
        short_pos = torch.cat(
            [torch.arange(reduced_len, device=ids_reord.device).view(1, 1, -1), rope_reord[:, :, keep_seq]],
            dim=0,
        )
        prune_feed = dict(
            input_ids=short_ids,
            attention_mask=short_attn,
            position_ids=short_pos,
        )

        # 1) 32-Layer Logit Lens across 4 reordered conditions
        def run_logit_lens(feed_dict, mm_feats):
            layer_records = [None] * len(lm.layers)
            handles = []
            for l_idx, layer_mod in enumerate(lm.layers):
                def hook(_mod, _args, output, l_idx=l_idx):
                    h = output[0] if isinstance(output, tuple) else output
                    h_last = h[:, -1:, :].detach()
                    with torch.no_grad():
                        normed = norm(h_last.to(norm_dev))
                        logits = lm_head(normed.to(head_dev))[0, 0].float()
                        cand = logits[cand_ids]
                        probs = torch.softmax(cand, dim=0)
                        gold_v = float(cand[reordered_gold_idx])
                        foil_v = float(max(cand[k] for k in range(len(cand_ids)) if k != reordered_gold_idx))
                        layer_records[l_idx] = {
                            'layer': l_idx,
                            'cand_logits': [round(float(v), 4) for v in cand],
                            'cand_probs': [round(float(v), 5) for v in probs],
                            'margin': round(gold_v - foil_v, 4),
                            'pred_letter': letters[int(cand.argmax())],
                        }
                handles.append(layer_mod.register_forward_hook(hook))
            try:
                with torch.no_grad():
                    model.model.rope_deltas = None
                    model.model(**feed_dict, mm_encoder_outputs=payload(mm_feats), use_cache=False, return_dict=True)
            finally:
                for h in handles:
                    h.remove()
            assert all(r is not None for r in layer_records)
            return layer_records

        lens_data = {
            'reordered_full': run_logit_lens(reord_aff, [full[j] for j in order]),
            'reordered_pre_ig_mean': run_logit_lens(reord_aff, [pre_masked[j] for j in order]),
            'reordered_post_ig_mean': run_logit_lens(reord_aff, [post_masked[j] for j in order]),
            'reordered_pre_ig_prune': run_logit_lens(prune_feed, prune_feats),
        }

        for cname, hist_c in [
            ('reordered_full', hist_pre['conditions']['reordered_full']),
            ('reordered_pre_ig_mean', hist_pre['conditions']['reordered_mean']),
            ('reordered_post_ig_mean', hist_post['conditions']['reordered_mean']),
            ('reordered_pre_ig_prune', hist_prune['conditions']['reordered_prune']),
        ]:
            print(
                f"  [{cname}] live L31 argmax={lens_data[cname][-1]['pred_letter']} "
                f"margin={lens_data[cname][-1]['margin']:+.3f} | "
                f"hist_pred={hist_c.get('terminal_letter') or hist_c.get('score', {}).get('parsed')} "
                f"(ok={cond_summary(hist_c)['correct']})",
                flush=True,
            )

        # 2) Cross-Modal Eager Attention Routing on reordered_full & reordered_pre_ig_mean
        vis_cpu = visual_reord.cpu()
        slot_slices_reord = []
        offset = 0
        for j in order:
            cnt = sizes[j]
            slot_slices_reord.append((j, offset, offset + cnt))
            offset += cnt

        def run_eager_attn(mm_feats):
            attn_layers = {}
            handles = []
            for l_idx in FULL_ATTN_LAYERS:
                def attn_hook(_mod, _args, output, l_idx=l_idx):
                    att = output[1]
                    assert att is not None, f'Attention weights None at layer {l_idx}'
                    # att shape: [1, heads, q_len, k_len]
                    last_row = att[0, :, -1, :].float()  # [heads, k_len]
                    vis_att = last_row.index_select(-1, vis_cpu.to(last_row.device)).mean(dim=0).cpu()
                    total_vis = float(vis_att.sum())
                    attn_layers[l_idx] = (vis_att, total_vis)
                handles.append(lm.layers[l_idx].self_attn.register_forward_hook(attn_hook))
            try:
                set_attn_impl(model, 'eager')
                with torch.no_grad():
                    model.model.rope_deltas = None
                    model.model(
                        **reord_aff,
                        mm_encoder_outputs=payload(mm_feats),
                        use_cache=False,
                        output_attentions=True,
                        return_dict=True,
                    )
            finally:
                set_attn_impl(model, 'sdpa')
                for h in handles:
                    h.remove()

            # Un-reorder visual tokens back to original image order j = 0..len(sizes)-1
            per_img_attn = {j: [] for j in range(len(sizes))}
            layer_routing = []
            for l_idx in FULL_ATTN_LAYERS:
                vis_att, total_vis = attn_layers[l_idx]
                kept_w_mass = 0.0
                repl_w_mass = 0.0
                image_mass = [0.0] * len(sizes)
                for j, s0, s1 in slot_slices_reord:
                    vec = vis_att[s0:s1].numpy().astype(np.float32)
                    per_img_attn[j].append(vec)
                    kf = kept_frac[j]
                    image_mass[j] = float(vec.sum())
                    kept_w_mass += float((vec * kf).sum())
                    repl_w_mass += float((vec * (1.0 - kf)).sum())
                denom = kept_w_mass + repl_w_mass
                layer_routing.append({
                    'layer': l_idx,
                    'visual_mass': round(total_vis, 6),
                    'kept_weighted_mass': round(kept_w_mass, 6),
                    'replaced_weighted_mass': round(repl_w_mass, 6),
                    'kept_share': round(kept_w_mass / denom if denom > 1e-12 else 0.0, 6),
                    'chance_share': round(chance_share, 6),
                    'image_mass': [round(m, 6) for m in image_mass],
                })

            return per_img_attn, layer_routing

        attn_full, routing_full = run_eager_attn([full[j] for j in order])
        attn_mean, routing_mean = run_eager_attn([pre_masked[j] for j in order])

        # Build per-image spatial maps (encoded compactly)
        images_data = []
        for j in range(len(sizes)):
            t, h_p, w_p = map(int, grids[j])
            assert t == 1
            gh, gw = h_p // 2, w_p // 2
            pre_grid = spatial_grid(pre_scores[j].cpu().numpy(), grids[j], merge_size=2)
            kept_vec = np.zeros(len(pre_scores[j]), dtype=np.float32)
            kept_vec[pre_kept[j]] = 1.0
            kept_grid = spatial_grid(kept_vec, grids[j], merge_size=2)
            kf_grid = kept_frac[j].reshape(gh, gw)
            post_grid = post_scores[j].cpu().float().numpy().reshape(gh, gw)

            full_layer_grids = [vec.reshape(gh, gw) for vec in attn_full[j]]
            mean_layer_grids = [vec.reshape(gh, gw) for vec in attn_mean[j]]
            att_full_avg = np.mean(np.stack(full_layer_grids, axis=0), axis=0)
            att_mean_avg = np.mean(np.stack(mean_layer_grids, axis=0), axis=0)

            images_data.append({
                'image_index': j,
                'rel_path': row['images'][j],
                'grid_thw': grids[j],
                'patch_hw': [h_p, w_p],
                'group_hw': [gh, gw],
                'pre_ig_grid': encode_signed(pre_grid),
                'pre_kept_grid': encode_unsigned(kept_grid, fixed_scale=1.0),
                'kept_frac_grid': encode_unsigned(kf_grid, fixed_scale=1.0),
                'post_ig_grid': encode_signed(post_grid),
                'attn_full_grid': encode_unsigned(att_full_avg),
                'attn_mean_grid': encode_unsigned(att_mean_avg),
                'attn_full_layers': [encode_unsigned(g) for g in full_layer_grids],
                'attn_mean_layers': [encode_unsigned(g) for g in mean_layer_grids],
            })

        extracted[str(row_idx)] = {
            'row_index': row_idx,
            'task': row['metadata']['task_type'],
            'kind': spec['kind'],
            'gold_original': gold,
            'reordered_gold': reordered_gold,
            'letters': letters,
            'new_to_original': new_to_orig,
            'image_order': order,
            'chance_share': round(chance_share, 6),
            'full_attn_layers': FULL_ATTN_LAYERS,
            'original_prompt': row['problem'],
            'reordered_prompt': spec['problem'],
            'pre_ig_diagnostics': pre_diag,
            'post_ig_diagnostics': post_diag,
            'historical_outcomes': {
                'original_full': cond_summary(hist_pre['conditions']['original_full']),
                'original_mean': cond_summary(hist_pre['conditions']['original_mean']),
                'reordered_full': cond_summary(hist_pre['conditions']['reordered_full']),
                'reordered_pre_ig_mean': cond_summary(hist_pre['conditions']['reordered_mean']),
                'reordered_post_ig_mean': cond_summary(hist_post['conditions']['reordered_mean']),
                'reordered_pre_ig_prune': cond_summary(hist_prune['conditions']['reordered_prune']),
            },
            'logit_lens': lens_data,
            'attention_routing': {
                'full': routing_full,
                'pre_ig_mean': routing_mean,
            },
            'images': images_data,
        }

    out_json = OUT / 'extracted_cases.json'
    out_json.write_text(json.dumps(extracted, ensure_ascii=False, indent=2) + '\n')
    print(f'\nSaved {out_json} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
