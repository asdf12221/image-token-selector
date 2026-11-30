"""Extract carried-information visualizations (channel-decomposed input IG + Jacobian retention + 2x2 occlusion) for 5 everyday vision cases."""
import base64
import io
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
OUT = REPO / 'results/carried-info-viz-20261130'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'results/new-datasets-pre-ig-option-reorder-20261120/source/scripts'))
sys.path.insert(0, str(REPO / 'results/more-pre-ig-option-reorder-20261120/source/scripts'))

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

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
from scripts.run_visual_ig_ablation import prepare
import run_new_pre_ig_option_reorder as blink_mod
import run_more_pre_ig_option_reorder as mmvp_mod

protocols.ROOT = RES
models.ROOT = RES

CASES = [
    {
        'cid': 'blink178',
        'short_label': '计数 #178',
        'task_zh': '目标/行为计数 (BLINK)',
        'dataset': 'blink',
        'row_index': 178,
        'hist_path': 'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/00178.json',
    },
    {
        'cid': 'blink937',
        'short_label': '定位框 #937',
        'task_zh': '目标检测框评估 (BLINK)',
        'dataset': 'blink',
        'row_index': 937,
        'hist_path': 'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/00937.json',
    },
    {
        'cid': 'blink251',
        'short_label': 'AI鉴伪 #251',
        'task_zh': 'AI生成图鉴伪 (BLINK)',
        'dataset': 'blink',
        'row_index': 251,
        'hist_path': 'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/00251.json',
    },
    {
        'cid': 'mmvp090',
        'short_label': 'OCR文字 #90',
        'task_zh': '场景文字/OCR感知 (MMVP)',
        'dataset': 'mmvp',
        'row_index': 90,
        'hist_path': 'results/more-pre-ig-option-reorder-20261120/rows/mmvp/00090.json',
    },
    {
        'cid': 'mmvp100',
        'short_label': '排球动作 #100',
        'task_zh': '人物运动动作识别 (MMVP)',
        'dataset': 'mmvp',
        'row_index': 100,
        'hist_path': 'results/more-pre-ig-option-reorder-20261120/rows/mmvp/00100.json',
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


def safe_pearson(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    img_dir = OUT / 'images'
    img_dir.mkdir(exist_ok=True)

    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    # Note: checkpoint_vision is NOT enabled during Phase A so Hutchinson retain_graph=True runs fast.
    tok = adapter.processor.tokenizer
    vision = model.model.visual
    lm_head = model.lm_head
    merge = model.config.vision_config.spatial_merge_size ** 2
    assert merge == 4

    def project(xs, target_dtype):
        return vision.merger(torch.cat([x.to(target_dtype) for x in xs])).split([x.shape[0] // merge for x in xs])

    def payload(xs):
        return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

    cache = {}

    # Load everyday_vision_data.json to align pre_kept masks 1:1 with everyday_vision_workbench.html
    ev_all = json.loads((REPO / 'results/everyday-vision-viz-20261129/everyday_vision_data.json').read_text())

    # ==================== PHASE A: Uncheckpointed ViT (Hutchinson + Block Occlusion) ====================
    print('\n================ PHASE A: ViT Jacobian Retention & 2x2 Occlusion ================', flush=True)
    for spec_cfg in CASES:
        cid = spec_cfg['cid']
        ds = spec_cfg['dataset']
        ridx = spec_cfg['row_index']
        print(f'\n[Phase A] {cid} ({ds} #{ridx})', flush=True)

        hist = json.loads((REPO / spec_cfg['hist_path']).read_text())
        if ds == 'blink':
            row = load_blink_row(ridx)
            perm_row, order_opts, letters_str, gold, _moved = blink_mod.permute('blink', row, ridx)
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
        gold_reord_id = cand_ids[reordered_gold_idx]

        pil_imgs = extract_pil_images(ds, row)
        n_imgs = len(pil_imgs)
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

        # Capture patch_embeds and un-intervened ViT features
        captured_pe = []
        handle = vision.patch_embed.register_forward_hook(lambda _m, _a, out: captured_pe.append(out.detach()))
        try:
            with torch.no_grad():
                vis_out = vision(orig_pixels, grid_thw=original.image_grid_thw)
                points = tuple(vis_out.last_hidden_state.split(raw_sizes))
                full = tuple(vis_out.pooler_output.split(sizes))
        finally:
            handle.remove()

        patch_embeds = tuple(captured_pe[0].split(raw_sizes))
        v_dtype = full[0].dtype

        # 1-step Pre-IG selection mask on original prompt (matches everyday_vision pipeline)
        points_means = per_image_means(points)
        deltas = [x.float() - m.float() for x, m in zip(points, points_means)]
        pts_req = [x.detach().float().requires_grad_(True) for x in points]
        with activation_offload(), torch.enable_grad():
            h_last = model.model(
                **aff,
                mm_encoder_outputs=payload(project(pts_req, v_dtype)),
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
        live_kept = [top_token_indices(s, 50).tolist() for s in pre_scores]
        ev_case = ev_all[cid]
        pre_kept = []
        for j in range(n_imgs):
            d_ev = ev_case['attn']['images'][j]['pre_kept_grid']
            arr_ev = (np.frombuffer(base64.b64decode(d_ev['b64']), dtype=np.uint8).astype(np.float32) / 255.0 * d_ev['scale']).reshape(d_ev['shape'])
            coords_j = token_coordinates(grids[j], merge_size=2)
            pk_ev = [i for i, (yy, xx) in enumerate(coords_j) if arr_ev[yy, xx] >= 0.5]
            pre_kept.append(pk_ev)
        overlap = sum(len(set(a) & set(b)) for a, b in zip(live_kept, pre_kept)) / max(sum(len(a) for a in pre_kept), 1)
        print(f'  mask alignment vs everyday_vision_workbench: {overlap*100:.2f}%', flush=True)
        inv_kept = [[i for i in range(raw_sizes[j]) if i not in set(pre_kept[j])] for j in range(n_imgs)]
        km_list = []
        for j in range(n_imgs):
            km = torch.zeros(raw_sizes[j], 1, dtype=torch.float32, device=points[j].device)
            km[pre_kept[j], 0] = 1.0
            km_list.append(km)

        with torch.no_grad():
            feats_full = full
            feats_kept = project(retain_indices(points, pre_kept)[0], v_dtype)
            feats_inv = project(retain_indices(points, inv_kept)[0], v_dtype)

        # Find runner_up_id under reord_aff + Full
        cand_t = torch.tensor(cand_ids, device=lm_head.weight.device, dtype=torch.long)
        cond_eval = {}
        runner_up_id = None
        for cname, feats in [('full', feats_full), ('kept', feats_kept), ('inv', feats_inv)]:
            with torch.no_grad():
                model.model.rope_deltas = None
                hl = model.model(**reord_aff, mm_encoder_outputs=payload(feats), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
                logits = lm_head(hl.to(lm_head.weight.device))[0, 0].float()
                cl = logits.index_select(0, cand_t)
                cond_eval[cname] = {'cand_logits': cl.cpu().tolist(), 'pred': letters[int(cl.argmax())]}
                if cname == 'full':
                    wrong_idx = max([i for i in range(len(letters)) if i != reordered_gold_idx], key=lambda i: cl[i].item())
                    runner_up_id = cand_ids[wrong_idx]
        for cname in cond_eval:
            cl = cond_eval[cname]['cand_logits']
            ru_idx = cand_ids.index(runner_up_id)
            cond_eval[cname]['margin'] = round(float(cl[reordered_gold_idx] - cl[ru_idx]), 4)
            cond_eval[cname]['correct'] = (cond_eval[cname]['pred'] == reordered_gold)

        print(
            f'  reord margins -> full={cond_eval["full"]["margin"]:+.3f}({cond_eval["full"]["pred"]}) '
            f'kept={cond_eval["kept"]["margin"]:+.3f}({cond_eval["kept"]["pred"]}) '
            f'inv={cond_eval["inv"]["margin"]:+.3f}({cond_eval["inv"]["pred"]}) | gold={reordered_gold} runner_up={letters[cand_ids.index(runner_up_id)]}',
            flush=True,
        )
        assert cond_eval['kept']['margin'] > cond_eval['full']['margin'], 'Expected Kept margin > Full margin'

        # Single-image ViT slicing + Hutchinson (2A/2B) + 2x2 finite block occlusion (2C)
        p_off = 0
        per_img_phase_a = []
        for j in range(n_imgs):
            n_tok = raw_sizes[j]
            px_j = orig_pixels[p_off:p_off + n_tok]
            p_off += n_tok
            grid_j = original.image_grid_thw[j:j + 1]

            if j == 0:
                with torch.no_grad():
                    vj_check = vision(px_j, grid_thw=grid_j).last_hidden_state
                rel_l2 = float((vj_check - points[j]).float().norm().item() / max(points[j].float().norm().item(), 1e-8))
                print(f'  single-image ViT slice sanity rel_l2={rel_l2:.5f}', flush=True)
                assert rel_l2 < 0.08, f'Single image ViT mismatch rel_l2={rel_l2}'

            km_j = km_list[j]
            gen = torch.Generator(device=points[j].device).manual_seed(42 + j * 1000)

            # Method 2A: ViT-output Hutchinson Jacobian (K=96)
            K_vit = 96
            xp_j = patch_embeds[j].detach().float().requires_grad_(True)
            with replace_patch_embeddings(vision.patch_embed, [xp_j]), torch.enable_grad():
                h_j = vision(px_j, grid_thw=grid_j).last_hidden_state.float()
            e_kept = torch.zeros(n_tok, dtype=torch.float32, device=h_j.device)
            e_repl = torch.zeros(n_tok, dtype=torch.float32, device=h_j.device)
            for k in range(K_vit):
                z = torch.randint(0, 2, h_j.shape, generator=gen, device=h_j.device, dtype=torch.float32) * 2.0 - 1.0
                g_k = torch.autograd.grad((h_j * (km_j * z)).sum(), xp_j, retain_graph=True)[0]
                g_r = torch.autograd.grad((h_j * ((1.0 - km_j) * z)).sum(), xp_j, retain_graph=(k < K_vit - 1))[0]
                e_kept += g_k.pow(2).sum(dim=-1)
                e_repl += g_r.pow(2).sum(dim=-1)
            e_kept /= float(K_vit)
            e_repl /= float(K_vit)
            ret_vit = (e_kept / (e_kept + e_repl + 1e-12)).detach().cpu().numpy()
            del h_j, xp_j, g_k, g_r
            torch.cuda.empty_cache()

            # Method 2B: Post-Merger mean-replaced Hutchinson Jacobian (K=48)
            K_post = 48
            xp_j = patch_embeds[j].detach().float().requires_grad_(True)
            with replace_patch_embeddings(vision.patch_embed, [xp_j]), torch.enable_grad():
                h_j = vision(px_j, grid_thw=grid_j).last_hidden_state.float()
                h_mean_j = h_j.mean(dim=0, keepdim=True)
                h_k = km_j * h_j + (1.0 - km_j) * h_mean_j
                h_i = (1.0 - km_j) * h_j + km_j * h_mean_j
                y_k = vision.merger(h_k.to(v_dtype)).float()
                y_i = vision.merger(h_i.to(v_dtype)).float()
            e_pk = torch.zeros(n_tok, dtype=torch.float32, device=y_k.device)
            e_pi = torch.zeros(n_tok, dtype=torch.float32, device=y_k.device)
            for k in range(K_post):
                z = torch.randint(0, 2, y_k.shape, generator=gen, device=y_k.device, dtype=torch.float32) * 2.0 - 1.0
                gk = torch.autograd.grad((y_k * z).sum(), xp_j, retain_graph=True)[0]
                gi = torch.autograd.grad((y_i * z).sum(), xp_j, retain_graph=(k < K_post - 1))[0]
                e_pk += gk.pow(2).sum(dim=-1)
                e_pi += gi.pow(2).sum(dim=-1)
            e_pk /= float(K_post)
            e_pi /= float(K_post)
            ret_post = (e_pk / (e_pk + e_pi + 1e-12)).detach().cpu().numpy()
            del h_j, h_k, h_i, y_k, y_i, xp_j, gk, gi
            torch.cuda.empty_cache()

            # Method 2C: Exact 2x2 Input-Block Finite Occlusion Verification
            n_blk = sizes[j]
            with torch.no_grad():
                h0 = points[j].float()
                hm0 = h0.mean(dim=0, keepdim=True)
                y_full_0 = vision.merger(h0.to(v_dtype)).float()
                y_kept_0 = vision.merger((km_j * h0 + (1.0 - km_j) * hm0).to(v_dtype)).float()
                y_inv_0 = vision.merger(((1.0 - km_j) * h0 + km_j * hm0).to(v_dtype)).float()
                pe_mean_j = patch_embeds[j].mean(dim=0, keepdim=True)
                occ_full = np.zeros(n_blk, dtype=np.float32)
                occ_kept = np.zeros(n_blk, dtype=np.float32)
                occ_inv = np.zeros(n_blk, dtype=np.float32)
                for b in range(n_blk):
                    pe_mod = patch_embeds[j].clone()
                    pe_mod[4 * b:4 * b + 4] = pe_mean_j
                    with replace_patch_embeddings(vision.patch_embed, [pe_mod]):
                        hm = vision(px_j, grid_thw=grid_j).last_hidden_state.float()
                    hmm = hm.mean(dim=0, keepdim=True)
                    yf = vision.merger(hm.to(v_dtype)).float()
                    yk = vision.merger((km_j * hm + (1.0 - km_j) * hmm).to(v_dtype)).float()
                    yi = vision.merger(((1.0 - km_j) * hm + km_j * hmm).to(v_dtype)).float()
                    occ_full[b] = float((yf - y_full_0).norm().item())
                    occ_kept[b] = float((yk - y_kept_0).norm().item())
                    occ_inv[b] = float((yi - y_inv_0).norm().item())

            occ_share = (occ_kept ** 2) / (occ_kept ** 2 + occ_inv ** 2 + 1e-12)
            occ_vs_full = occ_kept / (occ_full + 1e-12)
            r_post_occ = safe_pearson(ret_post.reshape(-1, 4).mean(axis=-1), occ_share)
            r_vit_occ = safe_pearson(ret_vit.reshape(-1, 4).mean(axis=-1), occ_share)

            km_np = (km_j[:, 0].cpu().numpy() > 0.5)
            print(
                f'  img{j}: ret_vit kept={ret_vit[km_np].mean()*100:.1f}% repl={ret_vit[~km_np].mean()*100:.1f}% | '
                f'ret_post kept={ret_post[km_np].mean()*100:.1f}% repl={ret_post[~km_np].mean()*100:.1f}% | '
                f'r(post,occ)={r_post_occ:.3f} r(vit,occ)={r_vit_occ:.3f}',
                flush=True,
            )
            per_img_phase_a.append({
                'ret_vit': ret_vit,
                'ret_post': ret_post,
                'occ_share': occ_share,
                'occ_vs_full': occ_vs_full,
                'r_post_occ': r_post_occ,
                'r_vit_occ': r_vit_occ,
            })

        cache[cid] = {
            'spec_cfg': spec_cfg,
            'ds': ds,
            'ridx': ridx,
            'gold_orig': gold,
            'reordered_gold': reordered_gold,
            'letters': letters,
            'order_opts': order_opts,
            'reord_prompt_text': reord_prompt_text,
            'runner_up_id': runner_up_id,
            'gold_reord_id': gold_reord_id,
            'runner_up_letter': letters[cand_ids.index(runner_up_id)],
            'cond_eval': cond_eval,
            'pil_imgs': pil_imgs,
            'img_rel_saved': img_rel_saved,
            'orig_pixels': orig_pixels.cpu(),
            'image_grid_thw': original.image_grid_thw.cpu(),
            'grids': grids,
            'raw_sizes': raw_sizes,
            'sizes': sizes,
            'reord_dev': reord_aff['input_ids'].device,
            'reord_aff': {k: v.cpu() for k, v in reord_aff.items()},
            'patch_embeds': [x.detach().cpu() for x in patch_embeds],
            'points': [x.detach().cpu() for x in points],
            'v_dtype': v_dtype,
            'pre_scores': [s.detach().cpu() for s in pre_scores],
            'pre_kept': pre_kept,
            'km_list': [k.detach().cpu() for k in km_list],
            'phase_a_imgs': per_img_phase_a,
        }
        del orig_pixels, points, full, patch_embeds, pre_grads
        torch.cuda.empty_cache()

    # ==================== PHASE B: Checkpointed ViT (1-step Channel IG + Full Linear Split) ====================
    print('\n================ PHASE B: 1-step Channel-Decomposed Input-Patch IG ================', flush=True)
    checkpoint_vision(model.model.visual)

    results = {}
    v_dev = vision.patch_embed.proj.weight.device

    for spec_cfg in CASES:
        cid = spec_cfg['cid']
        st = cache[cid]
        print(f'\n[Phase B] {cid}', flush=True)

        n_imgs = len(st['pil_imgs'])
        grids = st['grids']
        raw_sizes = st['raw_sizes']
        sizes = st['sizes']
        v_dtype = st['v_dtype']
        orig_pixels = st['orig_pixels'].to(v_dev)
        grid_thw = st['image_grid_thw'].to(v_dev)
        reord_aff = {k: v.to(st['reord_dev']) for k, v in st['reord_aff'].items()}
        patch_embeds = [x.to(v_dev) for x in st['patch_embeds']]
        points = [x.to(v_dev) for x in st['points']]
        km_list = [k.to(v_dev) for k in st['km_list']]
        pre_scores = st['pre_scores']
        pre_kept = st['pre_kept']

        gold_reord_id = st['gold_reord_id']
        runner_up_id = st['runner_up_id']
        w_margin = (lm_head.weight[gold_reord_id] - lm_head.weight[runner_up_id]).unsqueeze(0)
        b_margin = None if lm_head.bias is None else (lm_head.bias[gold_reord_id:gold_reord_id + 1] - lm_head.bias[runner_up_id:runner_up_id + 1])

        patch_means = per_image_means(patch_embeds)
        patch_deltas = [x.float() - m.float() for x, m in zip(patch_embeds, patch_means)]

        def forward_channel(xp_list, mode):
            v_out = vision(orig_pixels, grid_thw=grid_thw)
            h_list = v_out.last_hidden_state.split(raw_sizes)
            if mode == 'full':
                h_use = h_list
            elif mode == 'kept':
                h_use = [km * h.float() + (1.0 - km) * h.float().mean(dim=0, keepdim=True).detach() for h, km in zip(h_list, km_list)]
            elif mode == 'inv':
                h_use = [(1.0 - km) * h.float() + km * h.float().mean(dim=0, keepdim=True).detach() for h, km in zip(h_list, km_list)]
            else:
                raise ValueError(mode)
            mm_pool = vision.merger(torch.cat([h.to(v_dtype) for h in h_use])).split(sizes)
            model.model.rope_deltas = None
            h_last = model.model(**reord_aff, mm_encoder_outputs=payload(mm_pool), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
            z_margin = torch.nn.functional.linear(h_last.to(w_margin.device), w_margin, b_margin).float().reshape(())
            return z_margin

        def eval_at_alpha(alpha_val, mode):
            xp = [(m.float() + alpha_val * d).detach() for m, d in zip(patch_means, patch_deltas)]
            with torch.no_grad(), replace_patch_embeddings(vision.patch_embed, xp):
                return float(forward_channel(xp, mode).item())

        ig_1step = {}
        completeness = {}
        for mode in ['full', 'kept', 'inv']:
            m0 = eval_at_alpha(0.0, mode)
            m1 = eval_at_alpha(1.0, mode)
            xp = [x.detach().float().requires_grad_(True) for x in patch_embeds]
            with activation_offload(), replace_patch_embeddings(vision.patch_embed, xp), torch.enable_grad():
                z_m = forward_channel(xp, mode)
                grads = torch.autograd.grad(z_m, xp, create_graph=False)
            ig_1step[mode] = [(patch_deltas[j] * grads[j].detach().float()).sum(dim=-1).cpu().numpy() for j in range(n_imgs)]
            del z_m, grads
            ig_sum = float(sum(float(arr.sum()) for arr in ig_1step[mode]))
            completeness[mode] = {
                'margin_alpha0': round(m0, 4),
                'margin_alpha1': round(m1, 4),
                'delta_margin': round(m1 - m0, 4),
                'ig_sum': round(ig_sum, 4),
            }
            print(f'  1-step IG [{mode}]: m0={m0:+.3f} -> m1={m1:+.3f} (dm={m1-m0:+.3f}) vs sum_IG={ig_sum:+.3f}', flush=True)

        # Method 1B: Exact @alpha=1.0 Full Linear Split (via Kept vs via Replaced seats)
        full_1step_ig = ig_1step['full']

        pts_req = [x.detach().float().requires_grad_(True) for x in points]
        with activation_offload(), torch.enable_grad():
            mm_p = project(pts_req, v_dtype)
            model.model.rope_deltas = None
            h_l = model.model(**reord_aff, mm_encoder_outputs=payload(mm_p), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
            z_p = torch.nn.functional.linear(h_l.to(w_margin.device), w_margin, b_margin).float().reshape(())
            g_pre_full = torch.autograd.grad(z_p, pts_req, create_graph=False)
        del h_l, z_p

        def split_through_vit(keep_mask_bool):
            xp_s = [x.detach().float().requires_grad_(True) for x in patch_embeds]
            with activation_offload(), replace_patch_embeddings(vision.patch_embed, xp_s), torch.enable_grad():
                v_out = vision(orig_pixels, grid_thw=grid_thw)
                h_list = v_out.last_hidden_state.split(raw_sizes)
                obj = sum(
                    (h_list[j].float() * ((km_list[j] if keep_mask_bool else (1.0 - km_list[j])) * g_pre_full[j].detach().float())).sum()
                    for j in range(n_imgs)
                )
                gs = torch.autograd.grad(obj, xp_s, create_graph=False)
            del v_out, obj
            return [(patch_deltas[j] * gs[j].detach().float()).sum(dim=-1).cpu().numpy() for j in range(n_imgs)]

        full_via_kept = split_through_vit(True)
        full_via_repl = split_through_vit(False)
        a_vec = np.concatenate([full_via_kept[j] + full_via_repl[j] for j in range(n_imgs)])
        b_vec = np.concatenate([full_1step_ig[j] for j in range(n_imgs)])
        split_cos = float(np.dot(a_vec, b_vec) / max(np.linalg.norm(a_vec) * np.linalg.norm(b_vec), 1e-12))
        split_rel_l2 = float(np.linalg.norm(a_vec - b_vec) / max(np.linalg.norm(b_vec), 1e-12))
        split_rel_err = max(
            float(np.abs(full_via_kept[j] + full_via_repl[j] - full_1step_ig[j]).max())
            / max(float(np.abs(full_1step_ig[j]).max()), 1e-8)
            for j in range(n_imgs)
        )
        print(f'  @alpha=1.0 linear split: cos={split_cos:.5f}, rel_l2={split_rel_l2:.5f}, rel_linf={split_rel_err:.5f}', flush=True)
        assert split_cos > 0.99 and split_rel_l2 < 0.05 and split_rel_err < 0.15, (
            f'Split check failed: cos={split_cos}, rel_l2={split_rel_l2}, rel_linf={split_rel_err}'
        )
        via_kept_energy_share = float(
            sum(float(np.abs(x).sum()) for x in full_via_kept)
            / max(sum(float(np.abs(x).sum() + np.abs(y).sum()) for x, y in zip(full_via_kept, full_via_repl)), 1e-12)
        )

        k_img = int(np.argmax([float(s.abs().sum()) for s in pre_scores]))

        # Build JSON payload for this case
        thumbnails, img_payloads = [], []
        all_kept_vit, all_repl_vit = [], []
        all_kept_post, all_repl_post = [], []
        all_occ_share, all_occ_vs_full = [], []
        total_cross_blocks = 0

        for j in range(n_imgs):
            _, hp, wp = map(int, grids[j])
            gh, gw = hp // 2, wp // 2
            tb64, tw, th = make_thumb_b64(st['pil_imgs'][j])
            role = f'图像 {j + 1}' if n_imgs > 1 else '输入图像'
            if cid == 'blink251' and j == 2:
                role = '图像 3 [真实照]'
            thumbnails.append({
                'image_index': j,
                'role': role,
                'saved_path': st['img_rel_saved'][j],
                'b64': tb64,
                'w': tw,
                'h': th,
                'patch_hw': [hp, wp],
                'group_hw': [gh, gw],
            })

            pa = st['phase_a_imgs'][j]
            km_vec = km_list[j][:, 0].cpu().numpy()
            km_bool = km_vec > 0.5
            all_kept_vit.extend(pa['ret_vit'][km_bool].tolist())
            all_repl_vit.extend(pa['ret_vit'][~km_bool].tolist())
            all_kept_post.extend(pa['ret_post'][km_bool].tolist())
            all_repl_post.extend(pa['ret_post'][~km_bool].tolist())
            all_occ_share.extend(pa['occ_share'].tolist())
            all_occ_vs_full.extend(pa['occ_vs_full'].tolist())

            seat_g = spatial_grid(km_vec, grids[j], merge_size=2)
            pre_ig_g = spatial_grid(pre_scores[j].numpy(), grids[j], merge_size=2)
            ig_full_g = spatial_grid(ig_1step['full'][j], grids[j], merge_size=2)
            ig_kept_g = spatial_grid(ig_1step['kept'][j], grids[j], merge_size=2)
            ig_inv_g = spatial_grid(ig_1step['inv'][j], grids[j], merge_size=2)
            net_diff_g = ig_kept_g - ig_inv_g
            fvk_g = spatial_grid(full_via_kept[j], grids[j], merge_size=2)
            fvr_g = spatial_grid(full_via_repl[j], grids[j], merge_size=2)
            ret_vit_g = spatial_grid(pa['ret_vit'], grids[j], merge_size=2)
            ret_post_g = spatial_grid(pa['ret_post'], grids[j], merge_size=2)
            occ_share_g = pa['occ_share'].reshape(gh, gw)
            occ_vs_full_g = pa['occ_vs_full'].reshape(gh, gw)

            # Count counter-intuitive patches: own seat is Replaced (seat_g < 0.5) yet ret_vit >= 0.40
            cross_mask = (seat_g < 0.5) & (ret_vit_g >= 0.40)
            n_cross = int(cross_mask.sum())
            total_cross_blocks += n_cross

            img_payloads.append({
                'seat_grid': encode_unsigned(seat_g, fixed_scale=1.0),
                'pre_ig_grid': encode_signed(pre_ig_g),
                'ig_full_grid': encode_signed(ig_full_g),
                'ig_kept_grid': encode_signed(ig_kept_g),
                'ig_inv_grid': encode_signed(ig_inv_g),
                'net_diff_grid': encode_signed(net_diff_g),
                'full_via_kept_grid': encode_signed(fvk_g),
                'full_via_repl_grid': encode_signed(fvr_g),
                'ret_vit_grid': encode_unsigned(ret_vit_g, fixed_scale=1.0),
                'ret_post_grid': encode_unsigned(ret_post_g, fixed_scale=1.0),
                'occ_share_grid': encode_unsigned(occ_share_g, fixed_scale=1.0),
                'occ_vs_full_grid': encode_unsigned(occ_vs_full_g),
                'img_stats': {
                    'kept_seat_ret_vit': round(float(pa['ret_vit'][km_bool].mean()), 4),
                    'repl_seat_ret_vit': round(float(pa['ret_vit'][~km_bool].mean()), 4),
                    'kept_seat_ret_post': round(float(pa['ret_post'][km_bool].mean()), 4),
                    'repl_seat_ret_post': round(float(pa['ret_post'][~km_bool].mean()), 4),
                    'occ_share_mean': round(float(pa['occ_share'].mean()), 4),
                    'occ_vs_full_mean': round(float(pa['occ_vs_full'].mean()), 4),
                    'r_post_occ': round(float(pa['r_post_occ']), 4),
                    'r_vit_occ': round(float(pa['r_vit_occ']), 4),
                    'cross_seat_patches': n_cross,
                },
            })

        # Top cross-seat patches on key image
        pa_k = st['phase_a_imgs'][k_img]
        seat_k = spatial_grid(km_list[k_img][:, 0].cpu().numpy(), grids[k_img], merge_size=2)
        rv_k = spatial_grid(pa_k['ret_vit'], grids[k_img], merge_size=2)
        rp_k = spatial_grid(pa_k['ret_post'], grids[k_img], merge_size=2)
        igk_k = spatial_grid(ig_1step['kept'][k_img], grids[k_img], merge_size=2)
        igf_k = spatial_grid(ig_1step['full'][k_img], grids[k_img], merge_size=2)
        _, hkp, wkp = map(int, grids[k_img])
        top_cross = []
        repl_coords = np.argwhere(seat_k < 0.5)
        if len(repl_coords) > 0:
            order_c = np.argsort([rv_k[y, x] for y, x in repl_coords])[::-1][:8]
            for idx_c in order_c:
                yy, xx = map(int, repl_coords[idx_c])
                top_cross.append({
                    'yx': [yy, xx],
                    'ret_vit': round(float(rv_k[yy, xx]), 4),
                    'ret_post': round(float(rp_k[yy, xx]), 4),
                    'ig_kept': round(float(igk_k[yy, xx]), 4),
                    'ig_full': round(float(igf_k[yy, xx]), 4),
                })

        r_post_k = pa_k['r_post_occ']
        r_vit_k = pa_k['r_vit_occ']

        results[cid] = {
            'meta': {
                'cid': cid,
                'short_label': spec_cfg['short_label'],
                'task': spec_cfg['task_zh'],
                'dataset': st['ds'],
                'row_index': st['ridx'],
                'gold_original': st['gold_orig'],
                'reordered_gold': st['reordered_gold'],
                'runner_up': st['runner_up_letter'],
                'letters': st['letters'],
                'key_image_index': k_img,
                'image_order': list(range(n_imgs)),
                'reordered_prompt': st['reord_prompt_text'],
                'cond_eval': st['cond_eval'],
                'completeness': completeness,
                'split_rel_err': round(split_rel_err, 5),
                'split_cos': round(split_cos, 6),
                'split_rel_l2': round(split_rel_l2, 5),
            },
            'summary': {
                'kept_seat_ret_vit_mean': round(float(np.mean(all_kept_vit)), 4),
                'repl_seat_ret_vit_mean': round(float(np.mean(all_repl_vit)), 4),
                'kept_seat_ret_post_mean': round(float(np.mean(all_kept_post)), 4),
                'repl_seat_ret_post_mean': round(float(np.mean(all_repl_post)), 4),
                'occ_share_mean': round(float(np.mean(all_occ_share)), 4),
                'occ_vs_full_mean': round(float(np.mean(all_occ_vs_full)), 4),
                'r_post_occ_key': round(float(r_post_k), 4),
                'r_vit_occ_key': round(float(r_vit_k), 4),
                'ig_full_sum': completeness['full']['ig_sum'],
                'ig_kept_sum': completeness['kept']['ig_sum'],
                'ig_inv_sum': completeness['inv']['ig_sum'],
                'ig_kept_pos_sum': round(float(sum(float(a[a > 0].sum()) for a in ig_1step['kept'])), 4),
                'ig_kept_neg_sum': round(float(sum(float(a[a < 0].sum()) for a in ig_1step['kept'])), 4),
                'ig_inv_pos_sum': round(float(sum(float(a[a > 0].sum()) for a in ig_1step['inv'])), 4),
                'ig_inv_neg_sum': round(float(sum(float(a[a < 0].sum()) for a in ig_1step['inv'])), 4),
                'via_kept_energy_share': round(via_kept_energy_share, 4),
                'cross_seat_patches': total_cross_blocks,
                'top_cross_key': top_cross,
            },
            'thumbnails': thumbnails,
            'images': img_payloads,
        }

        del orig_pixels, grid_thw, patch_embeds, points, km_list, g_pre_full
        torch.cuda.empty_cache()

    out_json = OUT / 'carried_info_data.json'
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'\nSaved {out_json} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
