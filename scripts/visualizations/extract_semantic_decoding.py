"""Extract multi-layer visual vocab projections and 3-way open-ended captions."""
import base64
from collections import Counter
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
OUT = REPO / 'results/semantic-decoding-20261129'
VIT_JSON = REPO / 'results/vit-mechanism-viz-20261129/vit_mechanism_data.json'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from evaluation import models, protocols
from evaluation.entropy_ig_retention import retain_indices
from evaluation.visual_ig import (
    activation_offload,
    checkpoint_decoder_for_attribution,
    integrated_gradients,
    top_token_indices,
)
from scripts.run_pre_ig_option_reorder import reorder
from scripts.run_visual_ig_ablation import prepare

protocols.ROOT = RES
models.ROOT = RES

ROW_INDICES = [1830, 2530, 297, 2419, 1291]
DECODER_LENS_LAYERS = [15, 23, 27, 31]
ALL_LENS_LAYERS = [0, 15, 23, 27, 31]

OPEN_PROMPTS = {
    1830: (
        "<image>\nDescribe the main objects in this scene and clearly state whether the red mug "
        "is in front of or behind the yellow mustard bottle from the camera's viewpoint. Answer in 2-3 concise sentences."
    ),
    2530: (
        "<image>\n<image>\nDescribe the object shown in these two images and explain which direction "
        "(clockwise or counterclockwise from a top-down view) it rotates from image 1 to image 2. Answer in 2-3 concise sentences."
    ),
    297: (
        "Front view: <image>\nView 1: <image>\nView 2: <image>\nFor each of the three images, concisely describe "
        "the person's head orientation (facing forward, turned to the viewer's left, or turned to the viewer's right) in 3 short sentences."
    ),
    2419: (
        "Reference: <image>\nView 1: <image>\nView 2: <image>\nView 3: <image>\nView 4: <image>\nBriefly describe "
        "the object's orientation in the reference image and compare how each of the four views is rotated relative to it (1 short phrase per view)."
    ),
    1291: (
        "<image>\nDescribe the main objects on the table from left to right from the viewer's perspective, "
        "explicitly noting the relative left/right positions of the large clamp and the mug. Answer in 2-3 concise sentences."
    ),
}

KEYWORDS = {
    1830: ['mug', 'cup', 'bottle', 'yellow', 'red', 'front', 'behind', 'bowl'],
    2530: ['bed', 'wood', 'clockwise', 'counter', 'left', 'right', 'rotate', 'front'],
    297: ['face', 'head', 'person', 'front', 'left', 'right', 'profile', 'turn'],
    2419: ['sofa', 'couch', 'chair', 'front', 'back', 'left', 'right', 'side'],
    1291: ['mug', 'cup', 'clamp', 'cube', 'bowl', 'left', 'right', 'middle'],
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
        'scale': round(absmax, 6),
        'b64': base64.b64encode(q.tobytes()).decode('ascii'),
        'shape': [int(x) for x in arr.shape],
        'signed': True,
    }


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


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    vit_data = json.loads(VIT_JSON.read_text()) if VIT_JSON.exists() else {}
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

    eos_ids = model.generation_config.eos_token_id
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)

    results = {}

    for row_idx in ROW_INDICES:
        print(f'\n=== Semantic Decoding for Row {row_idx} ===', flush=True)
        row = rows[row_idx]
        prev = vit_data.get(str(row_idx), {})
        new_to_orig = prev.get('image_order')
        # Retrieve new_to_original from historical pre-ig row
        hist_pre = json.loads((REPO / f'results/full-pre-ig-option-reorder-20261119/rows/{row_idx:05d}.json').read_text())
        new_to_orig = hist_pre['new_to_original']
        spec = reorder(row, new_to_orig)
        order = spec['image_order']
        gold = row['answer'].strip()
        letters = list(spec['letters'])
        reordered_gold = letters[new_to_orig.index(letters.index(gold))]
        target_orig_id = tok.encode(gold, add_special_tokens=False)[0]
        cand_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
        reordered_gold_idx = letters.index(reordered_gold)

        original = prepare(adapter, protocols.sample('spinbench', row))
        reordered = prepare(adapter, protocols.sample('spinbench', spec))
        orig_pixels = original.pop('pixel_values')
        reordered.pop('pixel_values')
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

        with activation_offload():
            pre_scores, _ = integrated_gradients(points, value_pre, steps=1)

        pre_kept = [top_token_indices(s, 50).tolist() for s in pre_scores]
        inv_kept = []
        for j in range(len(sizes)):
            kset = set(pre_kept[j])
            inv_kept.append([i for i in range(len(pre_scores[j])) if i not in kset])

        with torch.no_grad():
            feats_full = full
            feats_kept = project(retain_indices(points, pre_kept)[0])
            feats_inv = project(retain_indices(points, inv_kept)[0])

        k_img = prev.get('key_image_index')
        if k_img is None:
            k_img = int(np.argmax([float(s.abs().sum()) for s in pre_scores]))

        kept_frac_k = np.bincount(np.asarray(pre_kept[k_img], dtype=np.int64) // merge, minlength=sizes[k_img]).astype(np.float32) / float(merge)
        grp_pre_ig_k = pre_scores[k_img].reshape(-1, 4).sum(-1).cpu().numpy()
        gh_k, gw_k = int(grids[k_img][1]) // 2, int(grids[k_img][2]) // 2

        high_mask = kept_frac_k >= 0.75
        if int(high_mask.sum()) < 2:
            high_mask = kept_frac_k >= 0.5
        low_mask = kept_frac_k <= 0.25
        if int(low_mask.sum()) < 2:
            low_mask = kept_frac_k < 0.5

        kw_info = resolve_keywords(tok, KEYWORDS[row_idx])
        kw_ids = [x['token_id'] for x in kw_info]
        print('  Keywords:', [(x['kw'], x['decoded']) for x in kw_info], flush=True)

        # Find key image visual token positions in reordered prompt
        vis_reord = (reordered.input_ids[0] == model.config.image_token_id).nonzero().flatten()
        offset = 0
        k_vis_slice = None
        for j in order:
            cnt = sizes[j]
            if j == k_img:
                k_vis_slice = vis_reord[offset:offset + cnt]
                break
            offset += cnt
        assert k_vis_slice is not None and len(k_vis_slice) == sizes[k_img]

        # A. Multi-Layer Visual Vocab Projection under 3 conditions
        cond_feats = [('full', feats_full), ('kept', feats_kept), ('inv', feats_inv)]
        vocab_data = {}
        margins_3way = {}

        for cname, feats in cond_feats:
            captured_vis = {}
            captured_ans = []
            handles = []
            for l_idx in DECODER_LENS_LAYERS:
                def hook(_mod, _args, output, l_idx=l_idx):
                    h = output[0] if isinstance(output, tuple) else output
                    captured_vis[l_idx] = h[0].index_select(0, k_vis_slice.to(h.device)).detach().cpu()
                    if l_idx == 31:
                        captured_ans.append(h[:, -1:, :].detach())
                handles.append(lm.layers[l_idx].register_forward_hook(hook))
            try:
                with torch.no_grad():
                    model.model.rope_deltas = None
                    model.model(
                        **reord_aff,
                        mm_encoder_outputs=payload([feats[j] for j in order]),
                        use_cache=False,
                        return_dict=True,
                    )
            finally:
                for h in handles:
                    h.remove()

            # Answer L31 margin
            with torch.no_grad():
                ans_norm = norm(captured_ans[0].to(norm_dev))
                ans_logits = lm_head(ans_norm.to(head_dev))[0, 0].float()
                cand = ans_logits[cand_ids]
                gold_v = float(cand[reordered_gold_idx])
                foil_v = float(max(cand[k] for k in range(len(cand_ids)) if k != reordered_gold_idx))
                margins_3way[cname] = {
                    'margin': round(gold_v - foil_v, 4),
                    'pred_letter': letters[int(cand.argmax())],
                    'correct': letters[int(cand.argmax())] == reordered_gold,
                    'cand_logits': [round(float(x), 3) for x in cand],
                }

            # Project key image visual tokens at L0, L15, L23, L27, L31
            layer_vis_vecs = {0: feats[k_img].detach().cpu()}
            layer_vis_vecs.update(captured_vis)

            layers_out = {}
            for l_idx in ALL_LENS_LAYERS:
                h_cpu = layer_vis_vecs[l_idx]
                n_tok = len(h_cpu)
                all_top6 = []
                kw_mat = np.zeros((n_tok, len(kw_ids)), dtype=np.float32)
                ent_arr = np.zeros(n_tok, dtype=np.float32)
                with torch.no_grad():
                    for s0 in range(0, n_tok, 64):
                        s1 = min(n_tok, s0 + 64)
                        hb = h_cpu[s0:s1].to(norm_dev)
                        logits_b = lm_head(norm(hb).to(head_dev)).float()
                        probs_b = torch.softmax(logits_b, dim=-1)
                        ent_b = -(probs_b * torch.log(probs_b.clamp_min(1e-12))).sum(dim=-1)
                        ent_arr[s0:s1] = ent_b.cpu().numpy()
                        kw_mat[s0:s1, :] = logits_b[:, kw_ids].cpu().numpy()
                        logits_cpu = logits_b.cpu()
                        for r in range(s1 - s0):
                            all_top6.append(top_readable_words(logits_cpu[r], tok, n_keep=6))

                # Aggregate keyword logits for High-Kept vs Low-Kept groups
                kw_high_mean = np.round(kw_mat[high_mask].mean(axis=0), 3).tolist()
                kw_low_mean = np.round(kw_mat[low_mask].mean(axis=0), 3).tolist()

                # Top frequent top-1 words in High-Kept vs Low-Kept
                top1_high = Counter(w[0][0] for w, flag in zip(all_top6, high_mask) if flag and w).most_common(10)
                top1_low = Counter(w[0][0] for w, flag in zip(all_top6, low_mask) if flag and w).most_common(10)

                layers_out[str(l_idx)] = {
                    'entropy_high_mean': round(float(ent_arr[high_mask].mean()), 3),
                    'entropy_low_mean': round(float(ent_arr[low_mask].mean()), 3),
                    'kw_high_mean': kw_high_mean,
                    'kw_low_mean': kw_low_mean,
                    'top1_freq_high': [[w, int(c)] for w, c in top1_high],
                    'top1_freq_low': [[w, int(c)] for w, c in top1_low],
                    'per_token_top6': all_top6,
                    'kw_grids': {
                        kw_info[ki]['kw']: encode_signed(kw_mat[:, ki].reshape(gh_k, gw_k))
                        for ki in range(len(kw_info))
                    },
                }

            vocab_data[cname] = layers_out

        print('  3-way L31 margins:', margins_3way, flush=True)

        # B. 3-Way Open-Ended Patch-to-Text Caption Generation
        open_spec = {'problem': OPEN_PROMPTS[row_idx], 'images': row['images']}
        open_inp = prepare(adapter, protocols.sample('spinbench', open_spec))
        open_inp.pop('pixel_values')
        assert open_inp.image_grid_thw.tolist() == grids
        n_open_prompt = open_inp.input_ids.shape[1]

        captions = {}
        for cname, feats in cond_feats:
            with torch.no_grad():
                model.model.rope_deltas = None
                gen_ids = model.generate(
                    **open_inp,
                    mm_encoder_outputs=payload(feats),
                    do_sample=False,
                    use_cache=True,
                    max_new_tokens=180,
                )[0, n_open_prompt:].tolist()
            text_out = tok.decode(gen_ids, skip_special_tokens=True).strip()
            captions[cname] = text_out
            print(f'  [CAPTION {cname}]: {text_out}', flush=True)

        jac_kept = round(word_jaccard(captions['full'], captions['kept']), 4)
        jac_inv = round(word_jaccard(captions['full'], captions['inv']), 4)

        # Top-4 positive kept groups & Top-4 negative replaced groups (sorted by grp_pre_ig_k)
        order_desc = np.argsort(grp_pre_ig_k)[::-1]
        top_pos_groups = [int(g) for g in order_desc if kept_frac_k[g] >= 0.5][:4]
        top_neg_groups = [int(g) for g in order_desc[::-1] if kept_frac_k[g] < 0.5][:4]

        results[str(row_idx)] = {
            'row_index': row_idx,
            'task': row['metadata']['task_type'],
            'kind': spec['kind'],
            'gold_original': gold,
            'reordered_gold': reordered_gold,
            'letters': letters,
            'image_order': order,
            'key_image_index': k_img,
            'key_image_rel_path': row['images'][k_img],
            'key_group_hw': [gh_k, gw_k],
            'kept_frac_grid': np.round(kept_frac_k.reshape(gh_k, gw_k), 2).tolist(),
            'group_pre_ig_grid': np.round(grp_pre_ig_k.reshape(gh_k, gw_k), 4).tolist(),
            'top_pos_groups': top_pos_groups,
            'top_neg_groups': top_neg_groups,
            'keywords': [x['kw'] for x in kw_info],
            'keywords_resolved': kw_info,
            'margins_3way': margins_3way,
            'vocab_lens': vocab_data,
            'open_prompt': OPEN_PROMPTS[row_idx],
            'captions': captions,
            'caption_jaccard_vs_full': {'kept': jac_kept, 'inv': jac_inv},
        }

        del full, points, feats_full, feats_kept, feats_inv, pre_scores
        torch.cuda.empty_cache()

    out_json = OUT / 'semantic_decoding_data.json'
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print(f'\nSaved {out_json} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
