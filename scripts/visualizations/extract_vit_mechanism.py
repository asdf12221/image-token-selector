"""Extract ViT Attention Rollout, Gradient ERF, Input-Patch IG, and Feature-Space Geometry."""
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
OUT = REPO / 'results/vit-mechanism-viz-20261129'
PREV_JSON = REPO / 'results/interpretability-case-viz-20261129/extracted_cases.json'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

from evaluation import models, protocols
from evaluation.entropy_ig_retention import retain_indices
from evaluation.patch_embedding_ig import (
    checkpoint_vision,
    replace_patch_embeddings,
    spatial_grid,
    token_coordinates,
)
from evaluation.visual_ig import (
    activation_offload,
    checkpoint_decoder_for_attribution,
    per_image_means,
    top_token_indices,
)
from scripts.run_pre_ig_option_reorder import reorder
from scripts.run_visual_ig_ablation import prepare

protocols.ROOT = RES
models.ROOT = RES

ROW_INDICES = [1830, 2530, 297, 2419, 1291]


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


def encode_rollout_matrix(R_np, grid, merge=2):
    """Encode N x N rollout matrix in spatial raster order (or 2x2 pooled if N > 256)."""
    _, h_p, w_p = map(int, grid)
    n_tok = h_p * w_p
    assert R_np.shape == (n_tok, n_tok)
    if n_tok <= 256:
        coords = token_coordinates(grid, merge_size=merge)
        raster_to_block = np.empty(n_tok, dtype=np.int64)
        for b_idx, (y, x) in enumerate(coords):
            raster_to_block[y * w_p + x] = b_idx
        M = R_np[np.ix_(raster_to_block, raster_to_block)].astype(np.float32)
        grid_hw = [h_p, w_p]
        pooled = False
    else:
        gh, gw = h_p // merge, w_p // merge
        ng = gh * gw
        # Block-ordered tokens have 4 consecutive patches per 2x2 group
        M = R_np.reshape(ng, 4, ng, 4).mean(axis=1).sum(axis=-1).astype(np.float32)
        grid_hw = [gh, gw]
        pooled = True

    row_max = M.max(axis=1)
    safe_max = np.where(row_max > 1e-12, row_max, 1.0)
    q = np.clip(np.round(255.0 * M / safe_max[:, None]), 0, 255).astype(np.uint8)
    return {
        'grid_hw': grid_hw,
        'pooled_2x2': pooled,
        'row_max': np.round(row_max, 6).tolist(),
        'b64': base64.b64encode(q.tobytes()).decode('ascii'),
    }


def readable_vocab_top(logits_vec, tok, k=4):
    top_ids = torch.topk(logits_vec, 20).indices.tolist()
    out = []
    for tid in top_ids:
        s = tok.decode([tid]).strip()
        if s and not s.startswith('<|'):
            out.append({'token': s, 'logit': round(float(logits_vec[tid]), 2)})
            if len(out) >= k:
                break
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    prev_cases = json.loads(PREV_JSON.read_text()) if PREV_JSON.exists() else {}
    rows = protocols.load_rows('spinbench')

    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    checkpoint_vision(model.model.visual)
    tok = adapter.processor.tokenizer
    vision = model.model.visual
    lm = model.model.language_model
    norm = lm.norm
    lm_head = model.lm_head
    norm_dev = norm.weight.device
    head_dev = lm_head.weight.device
    merge = model.config.vision_config.spatial_merge_size ** 2
    assert merge == 4

    results = {}

    for row_idx in ROW_INDICES:
        print(f'\n=== Extracting ViT Mechanism for Row {row_idx} ===', flush=True)
        row = rows[row_idx]
        prev = prev_cases.get(str(row_idx), {})
        new_to_orig = prev.get('new_to_original')
        if new_to_orig is None:
            from scripts.run_pre_ig_option_reorder import balanced_permutations
            _, new_to_orig, *_ = balanced_permutations(row, row_idx)
        spec = reorder(row, new_to_orig)
        order = spec['image_order']
        gold = row['answer'].strip()
        letters = list(spec['letters'])
        reordered_gold = letters[new_to_orig.index(letters.index(gold))]
        target_orig_id = tok.encode(gold, add_special_tokens=False)[0]

        original = prepare(adapter, protocols.sample('spinbench', row))
        orig_pixels = original.pop('pixel_values').type(vision.dtype)
        grids = original.image_grid_thw.tolist()
        raw_sizes = [int(g[0] * g[1] * g[2]) for g in grids]
        sizes = [s // merge for s in raw_sizes]

        aff = dict(original)
        aff['position_ids'], _ = model.model.get_rope_index(
            input_ids=aff['input_ids'],
            mm_token_type_ids=aff['mm_token_type_ids'],
            image_grid_thw=aff['image_grid_thw'],
            attention_mask=aff['attention_mask'],
        )

        # A. Capture patch_embeds, Pre-Projector points, and exact 27-layer ViT Attention Rollout
        captured_pe = []
        rollouts = [torch.eye(n, dtype=torch.float32, device=orig_pixels.device) for n in raw_sizes]

        def pe_hook(_mod, _args, output):
            captured_pe.append(output.detach())

        handles = [vision.patch_embed.register_forward_hook(pe_hook)]
        for blk_idx, blk in enumerate(vision.blocks):
            def attn_pre_hook(mod, args, kwargs, blk_idx=blk_idx):
                x_in = args[0] if args else kwargs['hidden_states']
                cu_seqlens = kwargs['cu_seqlens']
                cos, sin = kwargs['position_embeddings']
                seq_len = x_in.shape[0]
                with torch.no_grad():
                    qkv = mod.qkv(x_in).reshape(seq_len, 3, mod.num_heads, -1).permute(1, 0, 2, 3)
                    q, k, _ = qkv.unbind(0)
                    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
                    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
                    q_splits = torch.split(q, lengths, dim=0)
                    k_splits = torch.split(k, lengths, dim=0)
                    for j, (qj, kj) in enumerate(zip(q_splits, k_splits)):
                        q_h = qj.permute(1, 0, 2).float()
                        k_h = kj.permute(1, 2, 0).float()
                        att = torch.softmax((q_h @ k_h) * mod.scaling, dim=-1).mean(dim=0)
                        eye = torch.eye(att.shape[0], dtype=torch.float32, device=att.device)
                        a_aug = 0.5 * eye + 0.5 * att
                        a_aug = a_aug / a_aug.sum(dim=-1, keepdim=True)
                        rollouts[j] = a_aug @ rollouts[j]
            handles.append(blk.attn.register_forward_pre_hook(attn_pre_hook, with_kwargs=True))

        try:
            with torch.no_grad():
                vis_out = vision(orig_pixels, grid_thw=original.image_grid_thw)
                points = tuple(vis_out.last_hidden_state.split(raw_sizes))
                full = tuple(vis_out.pooler_output.split(sizes))
        finally:
            for h in handles:
                h.remove()

        assert len(captured_pe) == 1
        patch_embeds = tuple(captured_pe[0].split(raw_sizes))
        rollouts_np = [r.cpu().numpy() for r in rollouts]
        for j, r_np in enumerate(rollouts_np):
            err = float(np.abs(r_np.sum(axis=-1) - 1.0).max())
            assert err < 1e-3, f'Rollout row sum error {err} on img {j}'

        def project(xs):
            return vision.merger(torch.cat([x.to(full[0].dtype) for x in xs])).split(sizes)

        def payload(xs):
            return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

        # B. 1-step Pre-Projector IG + exact gradient vectors g_j
        points_means = per_image_means(points)
        deltas = [x.float() - m.float() for x, m in zip(points, points_means)]
        pts_req = [x.detach().float().requires_grad_(True) for x in points]
        with activation_offload(), torch.enable_grad():
            h_last = model.model(
                **aff,
                mm_encoder_outputs=payload(project(pts_req)),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[:, -1:, :]
            z_gold = torch.nn.functional.linear(
                h_last,
                lm_head.weight[target_orig_id:target_orig_id + 1],
                None if lm_head.bias is None else lm_head.bias[target_orig_id:target_orig_id + 1],
            ).float().reshape(())
            pre_grads = torch.autograd.grad(z_gold, pts_req, create_graph=False)
        del h_last, z_gold

        pre_scores = [(d * g.detach().float()).sum(-1) for d, g in zip(deltas, pre_grads)]
        pre_kept = [top_token_indices(s, 50).tolist() for s in pre_scores]

        # C. End-to-End Input-Patch IG (before ViT layer 0, through all 27 ViT layers + LLM)
        patch_means = per_image_means(patch_embeds)
        patch_deltas = [x.float() - m.float() for x, m in zip(patch_embeds, patch_means)]
        patch_pts = [x.detach().float().requires_grad_(True) for x in patch_embeds]
        with activation_offload(), replace_patch_embeddings(vision.patch_embed, patch_pts), torch.enable_grad():
            v_out = vision(orig_pixels, grid_thw=original.image_grid_thw)
            mm_pool = tuple(v_out.pooler_output.split(sizes))
            h_last = model.model(
                **aff,
                mm_encoder_outputs=payload(mm_pool),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[:, -1:, :]
            z_patch = torch.nn.functional.linear(
                h_last,
                lm_head.weight[target_orig_id:target_orig_id + 1],
                None if lm_head.bias is None else lm_head.bias[target_orig_id:target_orig_id + 1],
            ).float().reshape(())
            patch_grads = torch.autograd.grad(z_patch, patch_pts, create_graph=False)
        del v_out, mm_pool, h_last, z_patch

        patch_ig_scores = [(d * g.detach().float()).sum(-1) for d, g in zip(patch_deltas, patch_grads)]
        for j, s in enumerate(patch_ig_scores):
            assert torch.isfinite(s).all(), f'Nonfinite patch IG on img {j}'

        # Choose key image (highest total |Pre-IG| energy)
        k_img = int(np.argmax([float(s.abs().sum()) for s in pre_scores]))

        # D. 3 Anchor Token Gradient ERFs on Key Image k_img (ViT-only backward)
        pre_s_k = pre_scores[k_img].cpu().numpy()
        kept_set_k = set(pre_kept[k_img])
        diag_r_k = np.diag(rollouts_np[k_img])
        top_pos = int(np.argmax(pre_s_k))
        kept_candidates = [i for i in pre_kept[k_img] if i != top_pos]
        global_kept = int(min(kept_candidates, key=lambda i: diag_r_k[i]))
        top_neg = int(np.argmin(pre_s_k))

        coords_k = token_coordinates(grids[k_img], merge_size=2)
        anchors_spec = [
            ('top_pos', '最强正IG选中 token', top_pos),
            ('global_kept', '最全局化选中 Hub token', global_kept),
            ('top_neg', '最强负IG被替换 token', top_neg),
        ]
        anchors_out = []
        g_pre_k = pre_grads[k_img].detach().float()
        patch_delta_k = patch_deltas[k_img].detach().float()

        for key_name, label_zh, dst_idx in anchors_spec:
            xp_list = [pe.detach().float().requires_grad_(True) for pe in patch_embeds]
            with activation_offload(), replace_patch_embeddings(vision.patch_embed, xp_list), torch.enable_grad():
                v_out = vision(orig_pixels, grid_thw=original.image_grid_thw)
                h_k = v_out.last_hidden_state.split(raw_sizes)[k_img]
                obj = (h_k[dst_idx].float() * g_pre_k[dst_idx]).sum()
                grad_pk = torch.autograd.grad(obj, xp_list[k_img], create_graph=False)[0].detach().float()
            del v_out, h_k, obj

            erf_mag = grad_pk.norm(dim=-1).cpu().numpy()
            erf_signed = (patch_delta_k * grad_pk).sum(-1).cpu().numpy()
            rollout_src = rollouts_np[k_img][dst_idx, :]

            sy, sx = coords_k[dst_idx]
            erf_grid = spatial_grid(erf_mag, grids[k_img], merge_size=2)
            erf_signed_grid = spatial_grid(erf_signed, grids[k_img], merge_size=2)
            rollout_grid = spatial_grid(rollout_src, grids[k_img], merge_size=2)
            py_erf, px_erf = np.unravel_index(np.argmax(erf_grid), erf_grid.shape)
            py_roll, px_roll = np.unravel_index(np.argmax(rollout_grid), rollout_grid.shape)

            anchors_out.append({
                'key': key_name,
                'label_zh': label_zh,
                'block_index': dst_idx,
                'seat_yx': [int(sy), int(sx)],
                'erf_peak_yx': [int(py_erf), int(px_erf)],
                'rollout_peak_yx': [int(py_roll), int(px_roll)],
                'pre_ig': round(float(pre_s_k[dst_idx]), 5),
                'self_retention': round(float(diag_r_k[dst_idx]), 5),
                'rollout_grid': encode_unsigned(rollout_grid),
                'erf_mag_grid': encode_unsigned(erf_grid),
                'erf_signed_grid': encode_signed(erf_signed_grid),
            })

        # E. Feature-Space Geometry, Cancellation, 2x2 Mixing & Post-Projector Shift
        all_scores_np = np.concatenate([s.cpu().numpy() for s in pre_scores])
        sorted_scores = np.sort(all_scores_np)[::-1]
        cumsum = np.cumsum(sorted_scores)
        pos_mask_all = all_scores_np > 0
        sum_pos = float(all_scores_np[pos_mask_all].sum())
        sum_neg = float(all_scores_np[~pos_mask_all].sum())
        net_sum = float(all_scores_np.sum())
        denom_abs = float(np.abs(all_scores_np).sum())
        cancellation_ratio = 1.0 - abs(net_sum) / max(denom_abs, 1e-12)
        sample_idx = np.unique(np.round(np.linspace(0, len(cumsum) - 1, 100)).astype(int))
        cancellation_curve = {
            'x_pct': np.round((sample_idx + 1) / len(cumsum) * 100.0, 2).tolist(),
            'cumsum': np.round(cumsum[sample_idx], 4).tolist(),
            'sorted_scores': np.round(sorted_scores[sample_idx], 5).tolist(),
            'sum_pos': round(sum_pos, 4),
            'sum_neg': round(sum_neg, 4),
            'net_sum': round(net_sum, 4),
            'cancellation_ratio': round(cancellation_ratio, 5),
            'pos_fraction': round(float(pos_mask_all.mean()), 5),
            'n_tokens_total': int(len(all_scores_np)),
        }

        # Direction vs magnitude decomposition (all images)
        delta_norms_kept, delta_norms_repl = [], []
        cos_kept, cos_repl = [], []
        self_ret_all = []
        block_hist = [0, 0, 0, 0, 0]

        for j in range(len(sizes)):
            d_np = deltas[j].cpu().numpy()
            g_np = pre_grads[j].detach().float().cpu().numpy()
            dn = np.linalg.norm(d_np, axis=-1)
            gn = np.linalg.norm(g_np, axis=-1)
            cos = (d_np * g_np).sum(axis=-1) / np.maximum(dn * gn, 1e-12)
            km = np.zeros(raw_sizes[j], dtype=bool)
            km[pre_kept[j]] = True
            delta_norms_kept.extend(dn[km].tolist())
            delta_norms_repl.extend(dn[~km].tolist())
            cos_kept.extend(cos[km].tolist())
            cos_repl.extend(cos[~km].tolist())
            self_ret_all.extend(np.diag(rollouts_np[j]).tolist())

            counts_2x2 = np.bincount(np.asarray(pre_kept[j], dtype=np.int64) // merge, minlength=sizes[j])
            for cnt in counts_2x2:
                block_hist[int(cnt)] += 1

        total_blocks = sum(block_hist)
        mixed_blocks = block_hist[1] + block_hist[2] + block_hist[3]

        # Key-image 2D PCA in spatial raster order
        d_k = deltas[k_img].cpu().numpy()
        g_k = pre_grads[k_img].detach().float().cpu().numpy()
        dn_k = np.linalg.norm(d_k, axis=-1)
        gn_k = np.linalg.norm(g_k, axis=-1)
        cos_k = (d_k * g_k).sum(axis=-1) / np.maximum(dn_k * gn_k, 1e-12)
        km_k = np.zeros(raw_sizes[k_img], dtype=bool)
        km_k[pre_kept[k_img]] = True

        u_svd, s_svd, _ = np.linalg.svd(d_k, full_matrices=False)
        pc_coords = u_svd[:, :2] * s_svd[:2]
        var_total = float((s_svd ** 2).sum())
        var_exp = [round(float((s_svd[m] ** 2) / max(var_total, 1e-12)), 4) for m in range(2)]

        # Reorder key-image PCA points into (h_p, w_p) raster order
        _, hk_p, wk_p = map(int, grids[k_img])
        raster_to_blk_k = np.empty(raw_sizes[k_img], dtype=np.int64)
        for b_idx, (y, x) in enumerate(coords_k):
            raster_to_blk_k[y * wk_p + x] = b_idx

        pca_points = []
        for r_idx, b_idx in enumerate(raster_to_blk_k):
            pca_points.append({
                'yx': [int(r_idx // wk_p), int(r_idx % wk_p)],
                'pc1': round(float(pc_coords[b_idx, 0]), 3),
                'pc2': round(float(pc_coords[b_idx, 1]), 3),
                'pre_ig': round(float(pre_s_k[b_idx]), 5),
                'kept': int(km_k[b_idx]),
                'delta_norm': round(float(dn_k[b_idx]), 3),
                'cos': round(float(cos_k[b_idx]), 4),
                'self_ret': round(float(diag_r_k[b_idx]), 4),
            })

        # Post-projector L2 shift & direct vocab lens on key image
        with torch.no_grad():
            pre_changed, _ = retain_indices(points, pre_kept)
            pre_masked = project(pre_changed)
            diff_l2 = (pre_masked[k_img].float() - full[k_img].float()).norm(dim=-1).cpu().numpy()
            gh_k, gw_k = hk_p // 2, wk_p // 2
            grp_ig_k = pre_scores[k_img].reshape(-1, 4).sum(-1).cpu().numpy()
            top_g = int(np.argmax(grp_ig_k))
            bot_g = int(np.argmin(grp_ig_k))
            vocab_probe = {}
            for tag, gidx in [('top_ig_group', top_g), ('bot_ig_group', bot_g)]:
                v_full = lm_head(norm(full[k_img][gidx:gidx + 1].to(norm_dev)).to(head_dev))[0].float().cpu()
                v_mean = lm_head(norm(pre_masked[k_img][gidx:gidx + 1].to(norm_dev)).to(head_dev))[0].float().cpu()
                vocab_probe[tag] = {
                    'group_yx': [int(gidx // gw_k), int(gidx % gw_k)],
                    'group_pre_ig': round(float(grp_ig_k[gidx]), 4),
                    'l2_shift': round(float(diff_l2[gidx]), 3),
                    'full_top_tokens': readable_vocab_top(v_full, tok, 4),
                    'mean_top_tokens': readable_vocab_top(v_mean, tok, 4),
                }

        # Per-image spatial maps
        images_out = []
        for j in range(len(sizes)):
            _, hp, wp = map(int, grids[j])
            gh, gw = hp // 2, wp // 2
            pre_g = spatial_grid(pre_scores[j].cpu().numpy(), grids[j], merge_size=2)
            kept_vec = np.zeros(raw_sizes[j], dtype=np.float32)
            kept_vec[pre_kept[j]] = 1.0
            kept_g = spatial_grid(kept_vec, grids[j], merge_size=2)
            patch_ig_g = spatial_grid(patch_ig_scores[j].cpu().numpy(), grids[j], merge_size=2)

            r_np = rollouts_np[j]
            self_ret_g = spatial_grid(np.diag(r_np), grids[j], merge_size=2)
            km_j = kept_vec >= 0.5
            src_kept = r_np[km_j, :].mean(axis=0)
            src_repl = r_np[~km_j, :].mean(axis=0)
            src_kept_g = spatial_grid(src_kept, grids[j], merge_size=2)
            src_repl_g = spatial_grid(src_repl, grids[j], merge_size=2)
            src_diff_g = src_kept_g - src_repl_g
            roll_proj_g = spatial_grid(pre_scores[j].cpu().numpy() @ r_np, grids[j], merge_size=2)

            images_out.append({
                'image_index': j,
                'rel_path': row['images'][j],
                'patch_hw': [hp, wp],
                'group_hw': [gh, gw],
                'pre_ig_grid': encode_signed(pre_g),
                'pre_kept_grid': encode_unsigned(kept_g, fixed_scale=1.0),
                'patch_ig_grid': encode_signed(patch_ig_g),
                'self_ret_grid': encode_unsigned(self_ret_g, fixed_scale=1.0),
                'src_kept_grid': encode_unsigned(src_kept_g),
                'src_repl_grid': encode_unsigned(src_repl_g),
                'src_diff_grid': encode_signed(src_diff_g),
                'rollout_proj_ig_grid': encode_signed(roll_proj_g),
                'rollout_matrix': encode_rollout_matrix(r_np, grids[j], merge=2),
            })

        corr = float(np.corrcoef(
            (pre_scores[k_img].cpu().numpy() @ rollouts_np[k_img]),
            patch_ig_scores[k_img].cpu().numpy(),
        )[0, 1])

        summary_stats = {
            'self_retention_mean': round(float(np.mean(self_ret_all)), 5),
            'self_retention_min': round(float(np.min(self_ret_all)), 5),
            'self_retention_max': round(float(np.max(self_ret_all)), 5),
            'global_aggregation_mean': round(float(1.0 - np.mean(self_ret_all)), 5),
            'delta_norm_kept_mean': round(float(np.mean(delta_norms_kept)), 4),
            'delta_norm_repl_mean': round(float(np.mean(delta_norms_repl)), 4),
            'cos_kept_mean': round(float(np.mean(cos_kept)), 5),
            'cos_repl_mean': round(float(np.mean(cos_repl)), 5),
            'block_mixing_hist': block_hist,
            'mixed_block_pct': round(float(mixed_blocks / max(total_blocks, 1)), 5),
            'rollout_vs_patch_ig_corr': round(corr, 4),
        }

        print(
            f'  key_img={k_img} | self_ret mean={summary_stats["self_retention_mean"]*100:.1f}% '
            f'(global_agg={summary_stats["global_aggregation_mean"]*100:.1f}%) | '
            f'cancel={cancellation_ratio*100:.1f}% | mixed_2x2={summary_stats["mixed_block_pct"]*100:.1f}% | '
            f'cos kept={summary_stats["cos_kept_mean"]:+.3f} vs repl={summary_stats["cos_repl_mean"]:+.3f}',
            flush=True,
        )
        for a in anchors_out:
            print(
                f'    anchor [{a["key"]}] seat={a["seat_yx"]} self_ret={a["self_retention"]*100:.1f}% '
                f'pre_ig={a["pre_ig"]:+.3f} -> erf_peak={a["erf_peak_yx"]} rollout_peak={a["rollout_peak_yx"]}',
                flush=True,
            )

        results[str(row_idx)] = {
            'row_index': row_idx,
            'task': row['metadata']['task_type'],
            'kind': spec['kind'],
            'gold_original': gold,
            'reordered_gold': reordered_gold,
            'letters': letters,
            'image_order': order,
            'reordered_prompt': spec['problem'],
            'historical_outcomes': prev.get('historical_outcomes', {}),
            'key_image_index': k_img,
            'summary_stats': summary_stats,
            'cancellation': cancellation_curve,
            'pca_var_explained': var_exp,
            'pca_points': pca_points,
            'anchors': anchors_out,
            'vocab_probe': vocab_probe,
            'post_l2_shift_grid': encode_unsigned(diff_l2.reshape(gh_k, gw_k)),
            'images': images_out,
        }

        del orig_pixels, points, full, patch_embeds, pre_grads, patch_grads, rollouts
        torch.cuda.empty_cache()

    out_json = OUT / 'vit_mechanism_data.json'
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'\nSaved {out_json} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
