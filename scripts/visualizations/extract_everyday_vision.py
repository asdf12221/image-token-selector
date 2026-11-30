"""Extract complete 3-pillar interpretability data for 5 everyday vision cases (BLINK + MMVP)."""
import base64
from collections import Counter
import io
import json
import os
import re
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
OUT = REPO / 'results/everyday-vision-viz-20261129'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'results/new-datasets-pre-ig-option-reorder-20261120/source/scripts'))
sys.path.insert(0, str(REPO / 'results/more-pre-ig-option-reorder-20261120/source/scripts'))

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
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
from scripts.run_spinbench_pre_ig_prune import groups_for_mask
from scripts.run_visual_ig_ablation import prepare
import run_new_pre_ig_option_reorder as blink_mod
import run_more_pre_ig_option_reorder as mmvp_mod

protocols.ROOT = RES
models.ROOT = RES

FULL_ATTN_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
DECODER_LENS_LAYERS = [15, 23, 27, 31]
ALL_LENS_LAYERS = [0, 15, 23, 27, 31]

CASES = [
    {
        'cid': 'blink178',
        'short_label': '计数 #178',
        'task_zh': '目标/行为计数 (BLINK)',
        'dataset': 'blink',
        'row_index': 178,
        'hist_path': 'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/00178.json',
        'open_prompt': (
            "Describe the people in this photo and explicitly count how many men are actively "
            "looking through a camera viewfinder. Answer in 2-3 concise sentences."
        ),
        'keywords': ['man', 'men', 'camera', 'one', 'two', 'three', 'photo', 'looking'],
    },
    {
        'cid': 'blink937',
        'short_label': '定位框 #937',
        'task_zh': '目标检测框评估 (BLINK)',
        'dataset': 'blink',
        'row_index': 937,
        'hist_path': 'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/00937.json',
        'open_prompt': (
            "Describe the hat in this photo and evaluate whether the labeled Box A or Box B "
            "more tightly and accurately encloses the hat. Answer in 2-3 concise sentences."
        ),
        'keywords': ['hat', 'box', 'head', 'tight', 'edge', 'person', 'A', 'B'],
    },
    {
        'cid': 'blink251',
        'short_label': 'AI鉴伪 #251',
        'task_zh': 'AI生成图鉴伪 (BLINK)',
        'dataset': 'blink',
        'row_index': 251,
        'hist_path': 'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/00251.json',
        'open_prompt': (
            "Compare these four images and describe which visual cues (lighting, texture, anatomy, or artifacts) "
            "make one of them look like a real photograph while the others appear AI-generated. "
            "Briefly state which image (first, second, third, or fourth) looks most real."
        ),
        'keywords': ['real', 'photo', 'AI', 'fake', 'third', 'first', 'second', 'fourth'],
    },
    {
        'cid': 'mmvp090',
        'short_label': 'OCR文字 #90',
        'task_zh': '场景文字/OCR感知 (MMVP)',
        'dataset': 'mmvp',
        'row_index': 90,
        'hist_path': 'results/more-pre-ig-option-reorder-20261120/rows/mmvp/00090.json',
        'open_prompt': (
            "Describe the vehicle and closely inspect its roof lightbar; explicitly state whether "
            "any text or words are visible on the lightbar. Answer in 2-3 concise sentences."
        ),
        'keywords': ['word', 'text', 'light', 'car', 'police', 'yes', 'no', 'sign'],
    },
    {
        'cid': 'mmvp100',
        'short_label': '排球动作 #100',
        'task_zh': '人物运动动作识别 (MMVP)',
        'dataset': 'mmvp',
        'row_index': 100,
        'hist_path': 'results/more-pre-ig-option-reorder-20261120/rows/mmvp/00100.json',
        'open_prompt': (
            "Describe the volleyball player's body posture and arm/hand position, and state whether "
            "she is about to bump (forearm pass) or set (overhead pass) the ball. Answer in 2-3 concise sentences."
        ),
        'keywords': ['volleyball', 'bump', 'set', 'hand', 'arm', 'ball', 'woman', 'pass'],
    },
]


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


def set_attn_impl(model, impl):
    lm = model.model.language_model
    lm.config._attn_implementation = impl
    for idx in FULL_ATTN_LAYERS:
        lm.layers[idx].self_attn.config._attn_implementation = impl


def resolve_keywords(tok, kw_list):
    resolved = []
    for kw in kw_list:
        ids_sp = tok.encode(' ' + kw, add_special_tokens=False)
        ids_raw = tok.encode(kw, add_special_tokens=False)
        if len(ids_sp) == 1:
            tid = ids_sp[0]
        elif len(ids_raw) == 1:
            tid = ids_raw[0]
        else:
            tid = ids_sp[0]
        resolved.append({'kw': kw, 'token_id': int(tid), 'decoded': tok.decode([tid]).strip()})
    return resolved


def top_readable_words(logits_1d, tok, n_keep=6):
    vals, ids = torch.topk(logits_1d, 45)
    out = []
    seen = set()
    for v, tid in zip(vals.tolist(), ids.tolist()):
        raw = tok.decode([tid]).strip()
        if not raw or raw.startswith('<|'):
            continue
        if not any(ch.isalpha() for ch in raw):
            continue
        low = raw.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append([raw, round(float(v), 2)])
        if len(out) >= n_keep:
            break
    return out


def word_jaccard(a, b):
    wa = set(re.findall(r'[a-z0-9]+', a.lower()))
    wb = set(re.findall(r'[a-z0-9]+', b.lower()))
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / max(len(wa | wb), 1)


def make_thumb_b64(pil_img, max_w=320, quality=80):
    img = pil_img.convert('RGB')
    w, h = img.size
    if w > max_w:
        nh = max(1, round(h * max_w / w))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('ascii'), img.size[0], img.size[1]


def load_blink_row(target_idx):
    bl_files = sorted((RES / 'datasets/BLINK').rglob('val-*.parquet'))
    offset = 0
    for pf in bl_files:
        n = pq.ParquetFile(pf).metadata.num_rows
        if offset <= target_idx < offset + n:
            row = pq.read_table(pf).to_pylist()[target_idx - offset]
            row['sub_task'] = pf.parent.name
            return row
        offset += n
    raise IndexError(f'BLINK row {target_idx} not found')


def load_mmvp_row(target_idx):
    lines = (RES / 'datasets/MMVP/evaluation.jsonl').read_text().splitlines()
    return json.loads(lines[target_idx])


def extract_pil_images(dataset, row):
    imgs = []
    if dataset == 'blink':
        for k in ['image_1', 'image_2', 'image_3', 'image_4']:
            v = row.get(k)
            if v is not None:
                b = v['bytes'] if isinstance(v, dict) else v
                imgs.append(Image.open(io.BytesIO(b)).convert('RGB'))
    else:
        imgs.append(Image.open(RES / 'datasets/MMVP' / row['image']).convert('RGB'))
    return imgs


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    img_dir = OUT / 'images'
    img_dir.mkdir(exist_ok=True)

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

    unified = {}

    for spec_cfg in CASES:
        cid = spec_cfg['cid']
        ds = spec_cfg['dataset']
        ridx = spec_cfg['row_index']
        print(f'\n=== Processing {cid} ({ds} #{ridx}) ===', flush=True)

        hist = json.loads((REPO / spec_cfg['hist_path']).read_text())
        if ds == 'blink':
            row = load_blink_row(ridx)
            perm_row, order_opts, letters_str, gold, moved = blink_mod.permute('blink', row, ridx)
            assert order_opts == hist['order'] and gold == hist['gold']
        else:
            row = load_mmvp_row(ridx)
            perm_row, order_opts, letters_str = mmvp_mod.permute('mmvp', row, ridx)
            gold = mmvp_mod.gold_for('mmvp', row)
            assert order_opts == hist['new_to_original'] and gold == hist['gold']

        letters = list(letters_str)
        reordered_gold = letters[order_opts.index(letters.index(gold))]
        target_orig_id = tok.encode(gold, add_special_tokens=False)[0]
        cand_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
        reordered_gold_idx = letters.index(reordered_gold)

        pil_imgs = extract_pil_images(ds, row)
        n_imgs = len(pil_imgs)
        image_order = list(range(n_imgs))
        img_rel_saved = []
        for j, pim in enumerate(pil_imgs):
            sp = img_dir / f'{cid}_img{j}.png'
            pim.save(sp)
            img_rel_saved.append(str(sp))

        orig_spec = protocols.sample(ds, row)
        reord_spec = protocols.sample(ds, perm_row)
        reord_prompt_text = reord_spec['content'][-1]['text']

        original = prepare(adapter, orig_spec)
        reordered = prepare(adapter, reord_spec)
        orig_pixels = original.pop('pixel_values').type(vision.dtype)
        reordered.pop('pixel_values')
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
        reord_aff = dict(reordered)
        reord_aff['position_ids'], _ = model.model.get_rope_index(
            input_ids=reord_aff['input_ids'],
            mm_token_type_ids=reord_aff['mm_token_type_ids'],
            image_grid_thw=reord_aff['image_grid_thw'],
            attention_mask=reord_aff['attention_mask'],
        )

        # ---- PILLAR 2A: Patch embeds + Pre-Projector + 27-layer ViT Rollout ----
        captured_pe = []
        rollouts = [torch.eye(n, dtype=torch.float32, device=orig_pixels.device) for n in raw_sizes]

        def pe_hook(_mod, _args, output):
            captured_pe.append(output.detach())

        handles = [vision.patch_embed.register_forward_hook(pe_hook)]
        for blk in vision.blocks:
            def attn_pre_hook(mod, args, kwargs):
                x_in = args[0] if args else kwargs['hidden_states']
                cu_seqlens = kwargs['cu_seqlens']
                cos, sin = kwargs['position_embeddings']
                seq_len = x_in.shape[0]
                with torch.no_grad():
                    qkv = mod.qkv(x_in).reshape(seq_len, 3, mod.num_heads, -1).permute(1, 0, 2, 3)
                    q, k, _ = qkv.unbind(0)
                    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
                    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
                    for j, (qj, kj) in enumerate(zip(torch.split(q, lengths, dim=0), torch.split(k, lengths, dim=0))):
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

        patch_embeds = tuple(captured_pe[0].split(raw_sizes))
        rollouts_np = [r.cpu().numpy() for r in rollouts]
        for j, r_np in enumerate(rollouts_np):
            err = float(np.abs(r_np.sum(axis=-1) - 1.0).max())
            assert err < 1e-3, f'Rollout error {err}'

        def project(xs):
            return vision.merger(torch.cat([x.to(full[0].dtype) for x in xs])).split(sizes)

        def payload(xs):
            return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

        # ---- PILLAR 1A: 1-step Pre-IG + Post-IG + Prune + Inv ----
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
        inv_kept = [[i for i in range(raw_sizes[j]) if i not in set(pre_kept[j])] for j in range(n_imgs)]

        # Post-IG (1-step)
        full_means = per_image_means(full)
        full_deltas = [x.float() - m.float() for x, m in zip(full, full_means)]
        full_req = [x.detach().float().requires_grad_(True) for x in full]
        with activation_offload(), torch.enable_grad():
            h_last = model.model(
                **aff,
                mm_encoder_outputs=payload(tuple(x.to(full[0].dtype) for x in full_req)),
                use_cache=False,
                return_dict=True,
            ).last_hidden_state[:, -1:, :]
            z_post = torch.nn.functional.linear(
                h_last,
                lm_head.weight[target_orig_id:target_orig_id + 1],
                None if lm_head.bias is None else lm_head.bias[target_orig_id:target_orig_id + 1],
            ).float().reshape(())
            post_grads = torch.autograd.grad(z_post, full_req, create_graph=False)
        del h_last, z_post
        post_scores = [(d * g.detach().float()).sum(-1) for d, g in zip(full_deltas, post_grads)]
        post_kept = [top_token_indices(s, 50).tolist() for s in post_scores]

        with torch.no_grad():
            feats_full = full
            feats_kept = project(retain_indices(points, pre_kept)[0])
            feats_post = retain_indices(full, post_kept)[0]
            feats_inv = project(retain_indices(points, inv_kept)[0])

        kept_frac = [
            np.bincount(np.asarray(pre_kept[j], dtype=np.int64) // merge, minlength=sizes[j]).astype(np.float32) / float(merge)
            for j in range(n_imgs)
        ]
        chance_share = float(sum(float(kf.sum()) for kf in kept_frac) / max(sum(sizes), 1))

        prune_groups = [groups_for_mask(sizes[j], merge, pre_kept[j]) for j in range(n_imgs)]
        ids_reord = reordered.input_ids
        attn_reord = reordered.attention_mask
        n_reord = ids_reord.shape[-1]
        visual_reord = (ids_reord[0] == model.config.image_token_id).nonzero().flatten()
        slots_reord = visual_reord.split(sizes)
        rope_reord, _ = model.model.get_rope_index(
            input_ids=ids_reord,
            mm_token_type_ids=reordered.mm_token_type_ids,
            image_grid_thw=reordered.image_grid_thw,
            attention_mask=attn_reord,
        )
        keep_seq = torch.ones(n_reord, dtype=torch.bool, device=ids_reord.device)
        keep_seq[visual_reord] = False
        gathered_prune = []
        for j, positions in enumerate(slots_reord):
            gidx = torch.as_tensor(prune_groups[j], device=ids_reord.device, dtype=torch.long)
            keep_seq[positions.index_select(0, gidx)] = True
            x = points[j].reshape(sizes[j], merge, -1)
            gathered_prune.append(x.index_select(0, gidx.to(x.device)).flatten(0, 1))
        with torch.no_grad():
            prune_feats = vision.merger(
                torch.cat([g.to(full[0].dtype) for g in gathered_prune])
            ).split([len(prune_groups[j]) for j in range(n_imgs)])
        short_ids = ids_reord[:, keep_seq]
        short_attn = attn_reord[:, keep_seq]
        reduced_len = short_ids.shape[1]
        short_pos = torch.cat(
            [torch.arange(reduced_len, device=ids_reord.device).view(1, 1, -1), rope_reord[:, :, keep_seq]],
            dim=0,
        )
        prune_feed = dict(input_ids=short_ids, attention_mask=short_attn, position_ids=short_pos)

        # ---- PILLAR 1B: 32-Layer Logit Lens ----
        def run_logit_lens(feed_dict, mm_feats):
            recs = [None] * len(lm.layers)
            hs = []
            for l_idx, layer_mod in enumerate(lm.layers):
                def hook(_m, _a, output, l_idx=l_idx):
                    h = output[0] if isinstance(output, tuple) else output
                    h_last = h[:, -1:, :].detach()
                    with torch.no_grad():
                        logits = lm_head(norm(h_last.to(norm_dev)).to(head_dev))[0, 0].float()
                        cand = logits[cand_ids]
                        probs = torch.softmax(cand, dim=0)
                        gv = float(cand[reordered_gold_idx])
                        fv = float(max(cand[k] for k in range(len(cand_ids)) if k != reordered_gold_idx))
                        recs[l_idx] = {
                            'layer': l_idx,
                            'cand_logits': [round(float(v), 4) for v in cand],
                            'cand_probs': [round(float(v), 5) for v in probs],
                            'margin': round(gv - fv, 4),
                            'pred_letter': letters[int(cand.argmax())],
                        }
                hs.append(layer_mod.register_forward_hook(hook))
            try:
                with torch.no_grad():
                    model.model.rope_deltas = None
                    model.model(**feed_dict, mm_encoder_outputs=payload(mm_feats), use_cache=False, return_dict=True)
            finally:
                for h in hs:
                    h.remove()
            return recs

        lens_data = {
            'reordered_full': run_logit_lens(reord_aff, feats_full),
            'reordered_pre_ig_mean': run_logit_lens(reord_aff, feats_kept),
            'reordered_post_ig_mean': run_logit_lens(reord_aff, feats_post),
            'reordered_pre_ig_prune': run_logit_lens(prune_feed, prune_feats),
        }

        live_gen = {}
        n_rp = reordered.input_ids.shape[1]
        for ck, fv in [('full', feats_full), ('kept', feats_kept), ('post', feats_post), ('inv', feats_inv)]:
            with torch.no_grad():
                model.model.rope_deltas = None
                gids = model.generate(**reordered, mm_encoder_outputs=payload(fv), do_sample=False, use_cache=True, max_new_tokens=8)[0, n_rp:].tolist()
            live_gen[ck] = tok.decode(gids, skip_special_tokens=True).strip()
        print(
            f'  live gen -> full={live_gen["full"]!r} kept={live_gen["kept"]!r} post={live_gen["post"]!r} inv={live_gen["inv"]!r} '
            f'| hist -> full={hist["conditions"]["reordered_full"]["prediction"][:15]!r} kept={hist["conditions"]["reordered_mean"]["prediction"][:15]!r}',
            flush=True,
        )

        # ---- PILLAR 1C: 8-Layer Full-Attention Routing ----
        vis_cpu = visual_reord.cpu()
        slot_slices = []
        off = 0
        for j in range(n_imgs):
            slot_slices.append((j, off, off + sizes[j]))
            off += sizes[j]

        def run_eager_attn(mm_feats):
            attn_layers = {}
            hs = []
            for l_idx in FULL_ATTN_LAYERS:
                def ah(_m, _a, output, l_idx=l_idx):
                    att = output[1]
                    assert att is not None
                    last_row = att[0, :, -1, :].float()
                    vis_att = last_row.index_select(-1, vis_cpu.to(last_row.device)).mean(dim=0).cpu()
                    attn_layers[l_idx] = (vis_att, float(vis_att.sum()))
                hs.append(lm.layers[l_idx].self_attn.register_forward_hook(ah))
            try:
                set_attn_impl(model, 'eager')
                with torch.no_grad():
                    model.model.rope_deltas = None
                    model.model(**reord_aff, mm_encoder_outputs=payload(mm_feats), use_cache=False, output_attentions=True, return_dict=True)
            finally:
                set_attn_impl(model, 'sdpa')
                for h in hs:
                    h.remove()
            per_img_attn = {j: [] for j in range(n_imgs)}
            routing = []
            for l_idx in FULL_ATTN_LAYERS:
                vis_att, total_vis = attn_layers[l_idx]
                kwm, rwm = 0.0, 0.0
                imass = [0.0] * n_imgs
                for j, s0, s1 in slot_slices:
                    vec = vis_att[s0:s1].numpy().astype(np.float32)
                    per_img_attn[j].append(vec)
                    kf = kept_frac[j]
                    imass[j] = float(vec.sum())
                    kwm += float((vec * kf).sum())
                    rwm += float((vec * (1.0 - kf)).sum())
                denom = kwm + rwm
                routing.append({
                    'layer': l_idx,
                    'visual_mass': round(total_vis, 6),
                    'kept_weighted_mass': round(kwm, 6),
                    'replaced_weighted_mass': round(rwm, 6),
                    'kept_share': round(kwm / denom if denom > 1e-12 else 0.0, 6),
                    'chance_share': round(chance_share, 6),
                    'image_mass': [round(m, 6) for m in imass],
                })
            return per_img_attn, routing

        attn_full, routing_full = run_eager_attn(feats_full)
        attn_mean, routing_mean = run_eager_attn(feats_kept)

        # ---- PILLAR 2B: End-to-End Input-Patch IG + 3 Anchor Token Gradient ERFs ----
        patch_means = per_image_means(patch_embeds)
        patch_deltas = [x.float() - m.float() for x, m in zip(patch_embeds, patch_means)]
        patch_pts = [x.detach().float().requires_grad_(True) for x in patch_embeds]
        with activation_offload(), replace_patch_embeddings(vision.patch_embed, patch_pts), torch.enable_grad():
            v_out = vision(orig_pixels, grid_thw=original.image_grid_thw)
            mm_pool = tuple(v_out.pooler_output.split(sizes))
            h_last = model.model(**aff, mm_encoder_outputs=payload(mm_pool), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
            z_patch = torch.nn.functional.linear(
                h_last,
                lm_head.weight[target_orig_id:target_orig_id + 1],
                None if lm_head.bias is None else lm_head.bias[target_orig_id:target_orig_id + 1],
            ).float().reshape(())
            patch_grads = torch.autograd.grad(z_patch, patch_pts, create_graph=False)
        del v_out, mm_pool, h_last, z_patch
        patch_ig_scores = [(d * g.detach().float()).sum(-1) for d, g in zip(patch_deltas, patch_grads)]

        k_img = int(np.argmax([float(s.abs().sum()) for s in pre_scores]))
        pre_s_k = pre_scores[k_img].cpu().numpy()
        diag_r_k = np.diag(rollouts_np[k_img])
        top_pos = int(np.argmax(pre_s_k))
        global_kept = int(min([i for i in pre_kept[k_img] if i != top_pos], key=lambda i: diag_r_k[i]))
        top_neg = int(np.argmin(pre_s_k))
        coords_k = token_coordinates(grids[k_img], merge_size=2)
        g_pre_k = pre_grads[k_img].detach().float()

        anchors_out = []
        for akey, albl, dst_idx in [
            ('top_pos', '最强正IG选中 token', top_pos),
            ('global_kept', '最全局化选中 Hub token', global_kept),
            ('top_neg', '最强负IG被替换 token', top_neg),
        ]:
            xp_list = [pe.detach().float().requires_grad_(True) for pe in patch_embeds]
            with activation_offload(), replace_patch_embeddings(vision.patch_embed, xp_list), torch.enable_grad():
                v_out = vision(orig_pixels, grid_thw=original.image_grid_thw)
                h_k = v_out.last_hidden_state.split(raw_sizes)[k_img]
                obj = (h_k[dst_idx].float() * g_pre_k[dst_idx]).sum()
                grad_pk = torch.autograd.grad(obj, xp_list[k_img], create_graph=False)[0].detach().float()
            del v_out, h_k, obj
            erf_mag = grad_pk.norm(dim=-1).cpu().numpy()
            rollout_src = rollouts_np[k_img][dst_idx, :]
            sy, sx = coords_k[dst_idx]
            erf_g = spatial_grid(erf_mag, grids[k_img], merge_size=2)
            roll_g = spatial_grid(rollout_src, grids[k_img], merge_size=2)
            py_e, px_e = np.unravel_index(np.argmax(erf_g), erf_g.shape)
            py_r, px_r = np.unravel_index(np.argmax(roll_g), roll_g.shape)
            anchors_out.append({
                'key': akey,
                'label_zh': albl,
                'block_index': dst_idx,
                'seat_yx': [int(sy), int(sx)],
                'erf_peak_yx': [int(py_e), int(px_e)],
                'rollout_peak_yx': [int(py_r), int(px_r)],
                'pre_ig': round(float(pre_s_k[dst_idx]), 5),
                'self_retention': round(float(diag_r_k[dst_idx]), 5),
                'rollout_grid': encode_unsigned(roll_g),
                'erf_mag_grid': encode_unsigned(erf_g),
            })

        # ---- PILLAR 2C: Cancellation, PCA, Cos, 2x2 Mixing ----
        all_scores_np = np.concatenate([s.cpu().numpy() for s in pre_scores])
        sorted_scores = np.sort(all_scores_np)[::-1]
        cumsum = np.cumsum(sorted_scores)
        pos_m = all_scores_np > 0
        sum_pos, sum_neg, net_sum = float(all_scores_np[pos_m].sum()), float(all_scores_np[~pos_m].sum()), float(all_scores_np.sum())
        cancel_ratio = 1.0 - abs(net_sum) / max(float(np.abs(all_scores_np).sum()), 1e-12)
        sidx = np.unique(np.round(np.linspace(0, len(cumsum) - 1, 100)).astype(int))
        cancellation_curve = {
            'x_pct': np.round((sidx + 1) / len(cumsum) * 100.0, 2).tolist(),
            'cumsum': np.round(cumsum[sidx], 4).tolist(),
            'sum_pos': round(sum_pos, 4),
            'sum_neg': round(sum_neg, 4),
            'net_sum': round(net_sum, 4),
            'cancellation_ratio': round(cancel_ratio, 5),
        }

        dn_kept, dn_repl, cos_kept, cos_repl, sret_all = [], [], [], [], []
        block_hist = [0, 0, 0, 0, 0]
        for j in range(n_imgs):
            d_np = deltas[j].cpu().numpy()
            g_np = pre_grads[j].detach().float().cpu().numpy()
            dn = np.linalg.norm(d_np, axis=-1)
            gn = np.linalg.norm(g_np, axis=-1)
            cos = (d_np * g_np).sum(axis=-1) / np.maximum(dn * gn, 1e-12)
            km = np.zeros(raw_sizes[j], dtype=bool)
            km[pre_kept[j]] = True
            dn_kept.extend(dn[km].tolist())
            dn_repl.extend(dn[~km].tolist())
            cos_kept.extend(cos[km].tolist())
            cos_repl.extend(cos[~km].tolist())
            sret_all.extend(np.diag(rollouts_np[j]).tolist())
            cnts = np.bincount(np.asarray(pre_kept[j], dtype=np.int64) // merge, minlength=sizes[j])
            for c_val in cnts:
                block_hist[int(c_val)] += 1
        mixed_pct = (block_hist[1] + block_hist[2] + block_hist[3]) / max(sum(block_hist), 1)

        d_k = deltas[k_img].cpu().numpy()
        g_k = pre_grads[k_img].detach().float().cpu().numpy()
        dn_k = np.linalg.norm(d_k, axis=-1)
        gn_k = np.linalg.norm(g_k, axis=-1)
        cos_k = (d_k * g_k).sum(axis=-1) / np.maximum(dn_k * gn_k, 1e-12)
        km_k = np.zeros(raw_sizes[k_img], dtype=bool)
        km_k[pre_kept[k_img]] = True
        u_svd, s_svd, _ = np.linalg.svd(d_k, full_matrices=False)
        pc_coords = u_svd[:, :2] * s_svd[:2]
        var_tot = float((s_svd ** 2).sum())
        var_exp = [round(float((s_svd[m] ** 2) / max(var_tot, 1e-12)), 4) for m in range(2)]
        _, hk_p, wk_p = map(int, grids[k_img])
        raster_to_blk_k = np.empty(raw_sizes[k_img], dtype=np.int64)
        for b_idx, (y, x) in enumerate(coords_k):
            raster_to_blk_k[y * wk_p + x] = b_idx
        pca_points = []
        for r_i, b_i in enumerate(raster_to_blk_k):
            pca_points.append({
                'yx': [int(r_i // wk_p), int(r_i % wk_p)],
                'pc1': round(float(pc_coords[b_i, 0]), 2),
                'pc2': round(float(pc_coords[b_i, 1]), 2),
                'pre_ig': round(float(pre_s_k[b_i]), 4),
                'kept': int(km_k[b_i]),
                'delta_norm': round(float(dn_k[b_i]), 2),
                'cos': round(float(cos_k[b_i]), 4),
                'self_ret': round(float(diag_r_k[b_i]), 4),
            })

        # ---- PILLAR 3: Multi-Layer Visual Vocab Lens + 3-Way Open-Ended Captions ----
        gh_k, gw_k = hk_p // 2, wk_p // 2
        kf_k = kept_frac[k_img]
        grp_pre_ig_k = pre_scores[k_img].reshape(-1, 4).sum(-1).cpu().numpy()
        high_m = kf_k >= 0.75
        if int(high_m.sum()) < 2:
            high_m = kf_k >= 0.5
        low_m = kf_k <= 0.25
        if int(low_m.sum()) < 2:
            low_m = kf_k < 0.5
        kw_info = resolve_keywords(tok, spec_cfg['keywords'])
        kw_ids = [x['token_id'] for x in kw_info]
        k_vis_slice = slots_reord[k_img]

        vocab_data = {}
        margins_3way = {}
        for cname, feats in [('full', feats_full), ('kept', feats_kept), ('inv', feats_inv)]:
            cap_vis = {}
            cap_ans = []
            hs = []
            for l_idx in DECODER_LENS_LAYERS:
                def vh(_m, _a, output, l_idx=l_idx):
                    h = output[0] if isinstance(output, tuple) else output
                    cap_vis[l_idx] = h[0].index_select(0, k_vis_slice.to(h.device)).detach().cpu()
                    if l_idx == 31:
                        cap_ans.append(h[:, -1:, :].detach())
                hs.append(lm.layers[l_idx].register_forward_hook(vh))
            try:
                with torch.no_grad():
                    model.model.rope_deltas = None
                    model.model(**reord_aff, mm_encoder_outputs=payload(feats), use_cache=False, return_dict=True)
            finally:
                for h in hs:
                    h.remove()

            with torch.no_grad():
                ans_l = lm_head(norm(cap_ans[0].to(norm_dev)).to(head_dev))[0, 0].float()
                cand = ans_l[cand_ids]
                gv = float(cand[reordered_gold_idx])
                fv = float(max(cand[k] for k in range(len(cand_ids)) if k != reordered_gold_idx))
                pred_l = letters[int(cand.argmax())]
                margins_3way[cname] = {
                    'margin': round(gv - fv, 4),
                    'pred_letter': pred_l,
                    'correct': pred_l == reordered_gold,
                }

            layer_vecs = {0: feats[k_img].detach().cpu(), **cap_vis}
            l_out = {}
            for l_idx in ALL_LENS_LAYERS:
                hc = layer_vecs[l_idx]
                nt = len(hc)
                all_top6 = []
                kw_mat = np.zeros((nt, len(kw_ids)), dtype=np.float32)
                ent_arr = np.zeros(nt, dtype=np.float32)
                with torch.no_grad():
                    for s0 in range(0, nt, 64):
                        s1 = min(nt, s0 + 64)
                        lb = lm_head(norm(hc[s0:s1].to(norm_dev)).to(head_dev)).float()
                        pb = torch.softmax(lb, dim=-1)
                        ent_arr[s0:s1] = (-(pb * torch.log(pb.clamp_min(1e-12))).sum(dim=-1)).cpu().numpy()
                        kw_mat[s0:s1, :] = lb[:, kw_ids].cpu().numpy()
                        lcpu = lb.cpu()
                        for r in range(s1 - s0):
                            all_top6.append(top_readable_words(lcpu[r], tok, 6))
                t1_hi = Counter(w[0][0] for w, f in zip(all_top6, high_m) if f and w).most_common(10)
                t1_lo = Counter(w[0][0] for w, f in zip(all_top6, low_m) if f and w).most_common(10)
                l_out[str(l_idx)] = {
                    'entropy_high_mean': round(float(ent_arr[high_m].mean()), 3),
                    'entropy_low_mean': round(float(ent_arr[low_m].mean()), 3),
                    'kw_high_mean': np.round(kw_mat[high_m].mean(axis=0), 3).tolist(),
                    'kw_low_mean': np.round(kw_mat[low_m].mean(axis=0), 3).tolist(),
                    'top1_freq_high': [[w, int(c)] for w, c in t1_hi],
                    'top1_freq_low': [[w, int(c)] for w, c in t1_lo],
                    'per_token_top6': all_top6,
                    'kw_grids': {kw_info[ki]['kw']: encode_signed(kw_mat[:, ki].reshape(gh_k, gw_k)) for ki in range(len(kw_info))},
                }
            vocab_data[cname] = l_out

        open_content = [item for item in orig_spec['content'] if item['type'] != 'text'] + [{'type': 'text', 'text': spec_cfg['open_prompt']}]
        open_inp = prepare(adapter, {'content': open_content, 'system': orig_spec.get('system')})
        open_inp.pop('pixel_values')
        assert open_inp.image_grid_thw.tolist() == grids
        n_op = open_inp.input_ids.shape[1]
        captions = {}
        for cname, feats in [('full', feats_full), ('kept', feats_kept), ('inv', feats_inv)]:
            with torch.no_grad():
                model.model.rope_deltas = None
                gids = model.generate(**open_inp, mm_encoder_outputs=payload(feats), do_sample=False, use_cache=True, max_new_tokens=160)[0, n_op:].tolist()
            captions[cname] = tok.decode(gids, skip_special_tokens=True).strip()
            print(f'  [CAPTION {cname}]: {captions[cname][:160]}', flush=True)

        thumbnails, attn_imgs, vit_imgs = [], [], []
        for j in range(n_imgs):
            _, hp, wp = map(int, grids[j])
            gh, gw = hp // 2, wp // 2
            tb64, tw, th = make_thumb_b64(pil_imgs[j])
            role = f'图像 {j + 1}' if n_imgs > 1 else '输入图像'
            if cid == 'blink251' and j == 2:
                role = '图像 3 [真实照]'
            thumbnails.append({
                'image_index': j,
                'role': role,
                'saved_path': img_rel_saved[j],
                'b64': tb64,
                'w': tw,
                'h': th,
                'patch_hw': [hp, wp],
                'group_hw': [gh, gw],
            })
            pre_g = spatial_grid(pre_scores[j].cpu().numpy(), grids[j], merge_size=2)
            kv = np.zeros(raw_sizes[j], dtype=np.float32)
            kv[pre_kept[j]] = 1.0
            kept_g = spatial_grid(kv, grids[j], merge_size=2)
            fl_g = [vec.reshape(gh, gw) for vec in attn_full[j]]
            ml_g = [vec.reshape(gh, gw) for vec in attn_mean[j]]
            attn_imgs.append({
                'pre_ig_grid': encode_signed(pre_g),
                'pre_kept_grid': encode_unsigned(kept_g, fixed_scale=1.0),
                'kept_frac_grid': encode_unsigned(kept_frac[j].reshape(gh, gw), fixed_scale=1.0),
                'attn_full_grid': encode_unsigned(np.mean(np.stack(fl_g, 0), 0)),
                'attn_mean_grid': encode_unsigned(np.mean(np.stack(ml_g, 0), 0)),
                'attn_full_layers': [encode_unsigned(g) for g in fl_g],
                'attn_mean_layers': [encode_unsigned(g) for g in ml_g],
            })
            r_np = rollouts_np[j]
            km_j = kv >= 0.5
            src_diff_g = spatial_grid(r_np[km_j, :].mean(0) - r_np[~km_j, :].mean(0), grids[j], merge_size=2)
            vit_imgs.append({
                'patch_ig_grid': encode_signed(spatial_grid(patch_ig_scores[j].cpu().numpy(), grids[j], merge_size=2)),
                'self_ret_grid': encode_unsigned(spatial_grid(np.diag(r_np), grids[j], merge_size=2), fixed_scale=1.0),
                'src_diff_grid': encode_signed(src_diff_g),
                'rollout_matrix': encode_rollout_matrix(r_np, grids[j], merge=2),
            })

        order_desc = np.argsort(grp_pre_ig_k)[::-1]
        top_pos_groups = [int(g) for g in order_desc if kf_k[g] >= 0.5][:4]
        top_neg_groups = [int(g) for g in order_desc[::-1] if kf_k[g] < 0.5][:4]

        def cond_from_lens(lname, pred_txt=None):
            last = lens_data[lname][-1]
            return {
                'prediction': pred_txt or last['pred_letter'],
                'terminal_letter': last['pred_letter'],
                'correct': last['pred_letter'] == reordered_gold,
            }

        unified[cid] = {
            'meta': {
                'cid': cid,
                'short_label': spec_cfg['short_label'],
                'row_index': ridx,
                'task': spec_cfg['task_zh'],
                'dataset': ds,
                'gold_original': gold,
                'reordered_gold': reordered_gold,
                'letters': letters,
                'image_order': image_order,
                'key_image_index': k_img,
                'reordered_prompt': reord_prompt_text,
                'historical_outcomes': {
                    'reordered_full': {
                        'prediction': hist['conditions']['reordered_full']['prediction'],
                        'terminal_letter': lens_data['reordered_full'][-1]['pred_letter'],
                        'correct': bool(hist['conditions']['reordered_full'].get('official_correct', hist['conditions']['reordered_full'].get('terminal_correct', False))),
                    },
                    'reordered_pre_ig_mean': {
                        'prediction': hist['conditions']['reordered_mean']['prediction'],
                        'terminal_letter': lens_data['reordered_pre_ig_mean'][-1]['pred_letter'],
                        'correct': bool(hist['conditions']['reordered_mean'].get('official_correct', hist['conditions']['reordered_mean'].get('terminal_correct', True))),
                    },
                    'reordered_post_ig_mean': cond_from_lens('reordered_post_ig_mean', live_gen['post']),
                    'reordered_pre_ig_prune': cond_from_lens('reordered_pre_ig_prune'),
                },
                'margins_3way': margins_3way,
                'chance_share': round(chance_share, 6),
                'full_attn_layers': FULL_ATTN_LAYERS,
            },
            'thumbnails': thumbnails,
            'attn': {
                'attention_routing': {'full': routing_full, 'pre_ig_mean': routing_mean},
                'logit_lens': lens_data,
                'images': attn_imgs,
            },
            'vit': {
                'summary_stats': {
                    'self_retention_mean': round(float(np.mean(sret_all)), 5),
                    'global_aggregation_mean': round(float(1.0 - np.mean(sret_all)), 5),
                    'delta_norm_kept_mean': round(float(np.mean(dn_kept)), 4),
                    'delta_norm_repl_mean': round(float(np.mean(dn_repl)), 4),
                    'cos_kept_mean': round(float(np.mean(cos_kept)), 5),
                    'cos_repl_mean': round(float(np.mean(cos_repl)), 5),
                    'block_mixing_hist': block_hist,
                    'mixed_block_pct': round(float(mixed_pct), 5),
                },
                'cancellation': cancellation_curve,
                'pca_var_explained': var_exp,
                'pca_points': pca_points,
                'anchors': anchors_out,
                'images': vit_imgs,
            },
            'sem': {
                'key_group_hw': [gh_k, gw_k],
                'kept_frac_grid': np.round(kf_k.reshape(gh_k, gw_k), 2).tolist(),
                'group_pre_ig_grid': np.round(grp_pre_ig_k.reshape(gh_k, gw_k), 4).tolist(),
                'top_pos_groups': top_pos_groups,
                'top_neg_groups': top_neg_groups,
                'keywords': [x['kw'] for x in kw_info],
                'vocab_lens': vocab_data,
                'open_prompt': spec_cfg['open_prompt'],
                'captions': captions,
                'caption_jaccard_vs_full': {
                    'kept': round(word_jaccard(captions['full'], captions['kept']), 4),
                    'inv': round(word_jaccard(captions['full'], captions['inv']), 4),
                },
            },
        }

        print(
            f'  summary -> L31 full={margins_3way["full"]["margin"]:+.2f} kept={margins_3way["kept"]["margin"]:+.2f} inv={margins_3way["inv"]["margin"]:+.2f} | '
            f'kept_share {np.mean([r["kept_share"] for r in routing_full])*100:.1f}%->{np.mean([r["kept_share"] for r in routing_mean])*100:.1f}% | '
            f'cancel={cancel_ratio*100:.1f}% | mixed_2x2={mixed_pct*100:.1f}%',
            flush=True,
        )

        del orig_pixels, points, full, patch_embeds, pre_grads, post_grads, patch_grads, rollouts
        torch.cuda.empty_cache()

    out_json = OUT / 'everyday_vision_data.json'
    out_json.write_text(json.dumps(unified, ensure_ascii=False, indent=2) + '\n')
    print(f'\nSaved {out_json} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
