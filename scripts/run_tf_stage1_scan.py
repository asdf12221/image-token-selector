"""Stage 1: Training-Free Inference-Time Discovery & Fast Falsification Benchmark (SpinBench 300 + BLINK 300)."""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ.update(
    SHUFFLE_LLM_INPUT_TOKENS='0',
    SHUFFLE_IMAGE_PATCH_TOKENS='0',
    TOKENIZERS_PARALLELISM='false',
    HF_HUB_OFFLINE='1',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
)

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
OUT = REPO / 'results/training-free-discovery-20261130'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'results/new-datasets-pre-ig-option-reorder-20261120/source/scripts'))

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from evaluation import models, protocols
from evaluation.image_shuffle_tasks import stratum
from evaluation.option_permutation import balanced_permutations
from evaluation.visual_ig import (
    activation_offload,
    checkpoint_decoder_for_attribution,
    per_image_means,
)
from scripts.run_pre_ig_option_reorder import reorder
from scripts.run_visual_ig_ablation import prepare
import run_new_pre_ig_option_reorder as blink_mod

protocols.ROOT = RES
models.ROOT = RES

N_PER_TASK = 300
PAIR_NAMES = ('sign', '50', '25', 'r1')
SINGLE_NAMES = (
    'A1_sym_top50',
    'A2_sym_pos',
    'A3_sym_r1_strip',
    'A4a_sym_r1_push',
    'A4b_sym_soft_gate',
    'AB1_orth_top50',
    'AB2_orth_r1_strip',
)


def stratified_sample(indices_by_stratum, total_n, seed_str):
    total_avail = sum(len(v) for v in indices_by_stratum.values())
    counts = {k: (len(v) * total_n) // total_avail for k, v in indices_by_stratum.items()}
    rem = total_n - sum(counts.values())
    order_keys = sorted(
        indices_by_stratum.keys(),
        key=lambda k: (-((len(indices_by_stratum[k]) * total_n) % total_avail), k),
    )
    for k in order_keys[:rem]:
        counts[k] += 1
    rng = random.Random(seed_str)
    chosen = []
    for k in sorted(indices_by_stratum.keys()):
        chosen.extend(rng.sample(indices_by_stratum[k], counts[k]))
    rng.shuffle(chosen)
    assert len(chosen) == total_n
    return sorted(chosen), counts


def load_all_spinbench_rows():
    lines = (RES / 'datasets/SpinBench/test.jsonl').read_text().splitlines()
    return [json.loads(line) for line in lines]


def load_all_blink_rows():
    rows = []
    bl_files = sorted((RES / 'datasets/BLINK').rglob('val-*.parquet'))
    for pf in bl_files:
        tbl = pq.read_table(pf).to_pylist()
        sub = pf.parent.name
        for r in tbl:
            r['sub_task'] = sub
            rows.append(r)
    return rows


def setup_plan():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'rows').mkdir(exist_ok=True)

    sb_rows = load_all_spinbench_rows()
    sb_strata = defaultdict(list)
    for i, r in enumerate(sb_rows):
        sb_strata[stratum('spinbench', r)].append(i)
    sb_ids, sb_counts = stratified_sample(sb_strata, N_PER_TASK, 'tf-discovery-20261130:spinbench')

    sb_items = []
    for i in sb_ids:
        r = sb_rows[i]
        identity, order1, *_ = balanced_permutations(r, i)
        assert reorder(r, identity)['problem'] == r['problem']
        spec1 = reorder(r, order1)
        gold = r['answer'].strip()
        letters = spec1['letters']
        assert gold in letters
        reord_gold = letters[order1.index(letters.index(gold))]
        hpath = REPO / f'results/full-pre-ig-option-reorder-20261119/rows/{i:05d}.json'
        hist = json.loads(hpath.read_text())
        assert hist['new_to_original'] == order1 and hist['gold'] == gold
        sb_items.append({
            'dataset': 'spinbench',
            'row_index': i,
            'uid': f'sb_{i:05d}',
            'stratum': stratum('spinbench', r),
            'order1': order1,
            'image_order': spec1['image_order'],
            'kind': spec1['kind'],
            'letters': list(letters),
            'gold_orig': gold,
            'reordered_gold': reord_gold,
            'hist_full_correct': bool(hist['conditions']['reordered_full']['terminal_correct']),
            'hist_mean_correct': bool(hist['conditions']['reordered_mean']['terminal_correct']),
        })

    bl_rows = load_all_blink_rows()
    bl_strata = defaultdict(list)
    for i, r in enumerate(bl_rows):
        bl_strata[r['sub_task']].append(i)
    bl_ids, bl_counts = stratified_sample(bl_strata, N_PER_TASK, 'tf-discovery-20261130:blink')

    bl_items = []
    for i in bl_ids:
        r = bl_rows[i]
        perm_row, order1, letters_str, gold, _moved = blink_mod.permute('blink', r, i)
        reord_gold = letters_str[order1.index(letters_str.index(gold))]
        hpath = REPO / f'results/new-datasets-pre-ig-option-reorder-20261120/rows/blink/{i:05d}.json'
        hist = json.loads(hpath.read_text())
        assert hist['order'] == order1 and hist['gold'] == gold
        bl_items.append({
            'dataset': 'blink',
            'row_index': i,
            'uid': r['idx'],
            'stratum': r['sub_task'],
            'order1': order1,
            'image_order': None,
            'kind': 'blink_mc',
            'letters': list(letters_str),
            'gold_orig': gold,
            'reordered_gold': reord_gold,
            'hist_full_correct': bool(hist['conditions']['reordered_full']['official_correct']),
            'hist_mean_correct': bool(hist['conditions']['reordered_mean']['official_correct']),
            'hist_full_term_correct': bool(hist['conditions']['reordered_full']['terminal_correct']),
            'hist_mean_term_correct': bool(hist['conditions']['reordered_mean']['terminal_correct']),
        })

    # Interleave SpinBench & BLINK so all shards are balanced
    items = []
    for q_idx, (a, b) in enumerate(zip(sb_items, bl_items)):
        a['plan_id'] = 2 * q_idx
        b['plan_id'] = 2 * q_idx + 1
        items.append(a)
        items.append(b)

    manifest = {
        'n_total': len(items),
        'n_spinbench': len(sb_items),
        'n_blink': len(bl_items),
        'sb_strata_counts': sb_counts,
        'bl_strata_counts': bl_counts,
        'items': items,
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved manifest.json with {len(items)} items ({len(sb_items)} spinbench + {len(bl_items)} blink)', flush=True)
    return manifest


def build_swapped_test_input(adapter, item, raw_row, spec_or_perm, c1, c2, sizes):
    """Construct exact Top-2 (c1 <-> c2) swapped test prompt using ZERO gold info."""
    ds = item['dataset']
    if ds == 'blink':
        prompt = spec_or_perm['prompt']
        matches = list(re.finditer(r'(?m)^\(([A-F])\)[ \t]+([^\n]+)', prompt))
        displayed = [m[2].strip() for m in matches]
        swapped_disp = list(displayed)
        swapped_disp[c1], swapped_disp[c2] = swapped_disp[c2], swapped_disp[c1]
        q = prompt
        for match, val in reversed(list(zip(matches, swapped_disp, strict=True))):
            q = q[:match.start(2)] + val + q[match.end(2):]
        swap_spec_row = dict(spec_or_perm, prompt=q)
        swap_sample = protocols.sample('blink', swap_spec_row)
        img_perm = list(range(len(sizes)))
    else:
        order2 = list(item['order1'])
        order2[c1], order2[c2] = order2[c2], order2[c1]
        spec2 = reorder(raw_row, order2)
        kind = spec_or_perm['kind']
        if kind == 'text':
            assert c1 != c2 and spec2['image_order'] == spec_or_perm['image_order']
            img_perm = list(range(len(sizes)))
        else:
            first = int(kind == 'reference_images')
            img_perm = list(range(len(sizes)))
            img_perm[first + c1], img_perm[first + c2] = img_perm[first + c2], img_perm[first + c1]
            expected_io = [spec_or_perm['image_order'][m] for m in img_perm]
            assert spec2['image_order'] == expected_io, (spec2['image_order'], expected_io)
        swap_sample = protocols.sample('spinbench', spec2)
    feed2 = prepare(adapter, swap_sample)
    return feed2, img_perm


def op_top_pct(points, p_means, s_list, pct, invert=False):
    out = []
    for pts, pm, s in zip(points, p_means, s_list):
        sc = -s if invert else s
        n = len(sc)
        k = max(1, (n * pct) // 100)
        idx = torch.topk(sc, k, largest=True).indices
        res = pm.float().expand_as(pts).clone()
        res[idx] = pts[idx].float()
        out.append(res)
    return tuple(out)


def op_sign(points, p_means, s_list, keep_pos=True):
    out = []
    for pts, pm, s in zip(points, p_means, s_list):
        mask = (s > 0) if keep_pos else (s < 0)
        res = pm.float().expand_as(pts).clone()
        if mask.any():
            res[mask] = pts[mask].float()
        out.append(res)
    return tuple(out)


def op_rank1(points, g_list, s_list, strip_neg=True, boost_pos=0.0):
    out = []
    for pts, g, s in zip(points, g_list, s_list):
        gn2 = g.pow(2).sum(dim=-1, keepdim=True) + 1e-12
        h = pts.float().clone()
        if strip_neg:
            neg = torch.clamp(s, max=0.0).unsqueeze(-1)
            h = h - (neg / gn2) * g
        if boost_pos > 0.0:
            pos = torch.clamp(s, min=0.0).unsqueeze(-1)
            h = h + boost_pos * (pos / gn2) * g
        out.append(h)
    return tuple(out)


def op_soft_gate(points, p_means, deltas, s_list):
    out = []
    for _pts, pm, d, s in zip(points, p_means, deltas, s_list):
        std = s.std().clamp_min(1e-6)
        gate = 2.0 * torch.sigmoid(s / std).unsqueeze(-1)
        out.append(pm.float() + gate * d)
    return tuple(out)


def process_item(adapter, model, item, raw_row, sanity_swap_vit=False):
    tok = adapter.processor.tokenizer
    vision = model.model.visual
    lm_head = model.lm_head
    merge = model.config.vision_config.spatial_merge_size ** 2

    if item['dataset'] == 'blink':
        spec_or_perm, order1, letters_str, _gold, _moved = blink_mod.permute('blink', raw_row, item['row_index'])
        assert order1 == item['order1'] and list(letters_str) == item['letters']
        sample1 = protocols.sample('blink', spec_or_perm)
    else:
        spec_or_perm = reorder(raw_row, item['order1'])
        assert spec_or_perm['image_order'] == item['image_order']
        sample1 = protocols.sample('spinbench', spec_or_perm)

    feed1 = prepare(adapter, sample1)
    pixels1 = feed1.pop('pixel_values')
    grids1 = feed1.image_grid_thw.tolist()
    aff1 = dict(feed1)
    aff1['position_ids'], _ = model.model.get_rope_index(
        input_ids=aff1['input_ids'],
        mm_token_type_ids=aff1['mm_token_type_ids'],
        image_grid_thw=aff1['image_grid_thw'],
        attention_mask=aff1['attention_mask'],
    )

    with torch.no_grad():
        v_out = model.model.get_image_features(pixels1, feed1.image_grid_thw, return_dict=True)
        full = tuple(v_out.pooler_output)
        sizes = [len(x) for x in full]
        points = tuple(v_out.last_hidden_state.split([s * merge for s in sizes]))
        v_dtype = full[0].dtype
    del pixels1, v_out

    def project(xs):
        return vision.merger(torch.cat([x.to(v_dtype) for x in xs])).split(sizes)

    def payload(xs):
        return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

    p_means = per_image_means(points)
    with torch.no_grad():
        mean_pts = tuple(m.float().expand_as(x) for x, m in zip(points, p_means))
        mean_feats = project(mean_pts)
        del mean_pts

    cand_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in item['letters']]
    cand_t = torch.tensor(cand_ids, device=lm_head.weight.device, dtype=torch.long)

    @torch.no_grad()
    def eval_logits(aff_dict, mm_feats):
        model.model.rope_deltas = None
        hl = model.model(**aff_dict, mm_encoder_outputs=payload(mm_feats), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        logits = lm_head(hl.to(lm_head.weight.device))[0, 0].float()
        return logits.index_select(0, cand_t).cpu().numpy()

    z_full = eval_logits(aff1, full)
    z_mean = eval_logits(aff1, mean_feats)
    top_order = np.argsort(z_full)[::-1]
    c1, c2 = int(top_order[0]), int(top_order[1])

    # Move cached features/points off GPU during backward to avoid linear-attn chunk OOM on huge BLINK images
    full_cpu = tuple(x.cpu() for x in full)
    mean_cpu = tuple(x.cpu() for x in mean_feats)
    points_cpu = tuple(x.cpu() for x in points)
    pmeans_cpu = tuple(x.cpu() for x in p_means)
    v_dev = points[0].device
    del full, mean_feats, points, p_means
    torch.cuda.empty_cache()

    # Pass 1: Symmetric candidate-mean 1-step Pre-IG
    w_sym = lm_head.weight[cand_ids].float().mean(dim=0, keepdim=True).to(lm_head.weight.dtype)
    b_sym = None if lm_head.bias is None else lm_head.bias[cand_ids].float().mean(dim=0, keepdim=True).to(lm_head.weight.dtype)
    pts_req = [x.to(v_dev).float().requires_grad_(True) for x in points_cpu]
    with activation_offload(), torch.enable_grad():
        model.model.rope_deltas = None
        h_sym = model.model(**aff1, mm_encoder_outputs=payload(project(pts_req)), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        f_sym = torch.nn.functional.linear(h_sym.to(w_sym.device), w_sym, b_sym).float().reshape(())
        g_sym_raw = torch.autograd.grad(f_sym, pts_req, create_graph=False)
    del h_sym, f_sym, pts_req
    g_sym_cpu = [g.detach().float().cpu() for g in g_sym_raw]
    del g_sym_raw
    torch.cuda.empty_cache()

    # Pass 2: Top-2 contrastive 1-step Pre-IG (z[c1] - z[c2])
    w_diff = (lm_head.weight[cand_ids[c1]] - lm_head.weight[cand_ids[c2]]).unsqueeze(0).to(lm_head.weight.dtype)
    b_diff = None if lm_head.bias is None else (lm_head.bias[cand_ids[c1]:cand_ids[c1] + 1] - lm_head.bias[cand_ids[c2]:cand_ids[c2] + 1])
    pts_req2 = [x.to(v_dev).float().requires_grad_(True) for x in points_cpu]
    with activation_offload(), torch.enable_grad():
        model.model.rope_deltas = None
        h_diff = model.model(**aff1, mm_encoder_outputs=payload(project(pts_req2)), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        f_diff = torch.nn.functional.linear(h_diff.to(w_diff.device), w_diff, b_diff).float().reshape(())
        g_diff_raw = torch.autograd.grad(f_diff, pts_req2, create_graph=False)
    del h_diff, f_diff, pts_req2
    g_diff_cpu = [g.detach().float().cpu() for g in g_diff_raw]
    del g_diff_raw
    torch.cuda.empty_cache()

    # Restore tensors to GPU for lightweight no_grad operator evaluation
    full = tuple(x.to(v_dev) for x in full_cpu)
    mean_feats = tuple(x.to(v_dev) for x in mean_cpu)
    points = tuple(x.to(v_dev) for x in points_cpu)
    p_means = tuple(x.to(v_dev) for x in pmeans_cpu)
    deltas = [x.float() - m.float() for x, m in zip(points, p_means)]
    g_sym = [g.to(v_dev) for g in g_sym_cpu]
    g_diff = [g.to(v_dev) for g in g_diff_cpu]
    s_sym = [(d * g).sum(dim=-1) for d, g in zip(deltas, g_sym)]
    s_diff = [(d * g).sum(dim=-1) for d, g in zip(deltas, g_diff)]
    del full_cpu, mean_cpu, points_cpu, pmeans_cpu, g_sym_cpu, g_diff_cpu

    feed2, img_perm = build_swapped_test_input(adapter, item, raw_row, spec_or_perm, c1, c2, sizes)
    pixels2 = feed2.pop('pixel_values')
    assert feed2.image_grid_thw.tolist() == [grids1[m] for m in img_perm]
    if sanity_swap_vit:
        with torch.no_grad():
            v2_out = model.model.get_image_features(pixels2, feed2.image_grid_thw, return_dict=True)
            for new_j, orig_m in enumerate(img_perm):
                assert torch.allclose(v2_out.pooler_output[new_j], full[orig_m], atol=1e-2, rtol=1e-2), (
                    f'Swap ViT feature mismatch on {item["uid"]} img {new_j}'
                )
        del v2_out
    del pixels2

    aff2 = dict(feed2)
    aff2['position_ids'], _ = model.model.get_rope_index(
        input_ids=aff2['input_ids'],
        mm_token_type_ids=aff2['mm_token_type_ids'],
        image_grid_thw=aff2['image_grid_thw'],
        attention_mask=aff2['attention_mask'],
    )
    swap_feats = lambda xs: tuple(xs[m] for m in img_perm)
    z_swap_full = eval_logits(aff2, swap_feats(full))
    z_swap_mean = eval_logits(aff2, swap_feats(mean_feats))

    # Decision-Orthogonal Gradient (Mainline AB)
    g_orth, s_orth = [], []
    for j in range(len(points)):
        coeff = (g_sym[j] * g_diff[j]).sum(dim=-1, keepdim=True) / (g_diff[j].pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        go = g_sym[j] - coeff * g_diff[j]
        g_orth.append(go)
        s_orth.append((deltas[j] * go).sum(dim=-1))

    # Evaluate single-stream methods on aff1
    single_logits = {}
    with torch.no_grad():
        single_specs = {
            'A1_sym_top50': op_top_pct(points, p_means, s_sym, 50, False),
            'A2_sym_pos': op_sign(points, p_means, s_sym, True),
            'A3_sym_r1_strip': op_rank1(points, g_sym, s_sym, strip_neg=True, boost_pos=0.0),
            'A4a_sym_r1_push': op_rank1(points, g_sym, s_sym, strip_neg=True, boost_pos=0.5),
            'A4b_sym_soft_gate': op_soft_gate(points, p_means, deltas, s_sym),
            'AB1_orth_top50': op_top_pct(points, p_means, s_orth, 50, False),
            'AB2_orth_r1_strip': op_rank1(points, g_orth, s_orth, strip_neg=True, boost_pos=0.0),
        }
        for name, pts_mod in single_specs.items():
            single_logits[name] = [round(float(v), 5) for v in eval_logits(aff1, project(pts_mod))]

    # Evaluate Dual-stream pairs on both aff1 and aff2
    neg_g_diff = [-g for g in g_diff]
    neg_s_diff = [-s for s in s_diff]
    dual_logits = {}
    with torch.no_grad():
        pair_specs = {
            'sign': (op_sign(points, p_means, s_diff, True), op_sign(points, p_means, s_diff, False)),
            '50': (op_top_pct(points, p_means, s_diff, 50, False), op_top_pct(points, p_means, s_diff, 50, True)),
            '25': (op_top_pct(points, p_means, s_diff, 25, False), op_top_pct(points, p_means, s_diff, 25, True)),
            'r1': (
                op_rank1(points, g_diff, s_diff, strip_neg=True, boost_pos=0.0),
                op_rank1(points, neg_g_diff, neg_s_diff, strip_neg=True, boost_pos=0.0),
            ),
        }
        for pk, (pts_p, pts_n) in pair_specs.items():
            fp = project(pts_p)
            fn = project(pts_n)
            dual_logits[pk] = {
                'pos_P1': [round(float(v), 5) for v in eval_logits(aff1, fp)],
                'neg_P1': [round(float(v), 5) for v in eval_logits(aff1, fn)],
                'pos_P2': [round(float(v), 5) for v in eval_logits(aff2, swap_feats(fp))],
                'neg_P2': [round(float(v), 5) for v in eval_logits(aff2, swap_feats(fn))],
            }

    all_s_sym = torch.cat(s_sym).cpu().numpy()
    all_s_diff = torch.cat(s_diff).cpu().numpy()
    cancel_sym = float(1.0 - abs(all_s_sym.sum()) / max(np.abs(all_s_sym).sum(), 1e-12))
    cancel_diff = float(1.0 - abs(all_s_diff.sum()) / max(np.abs(all_s_diff).sum(), 1e-12))
    del full, mean_feats, points, p_means, deltas, g_sym, g_diff, g_orth, s_sym, s_diff, s_orth
    torch.cuda.empty_cache()

    return {
        **item,
        'c1': c1,
        'c2': c2,
        'img_perm': img_perm,
        'z_full': [round(float(v), 5) for v in z_full],
        'z_mean': [round(float(v), 5) for v in z_mean],
        'z_swap_full': [round(float(v), 5) for v in z_swap_full],
        'z_swap_mean': [round(float(v), 5) for v in z_swap_mean],
        'single': single_logits,
        'dual': dual_logits,
        'diag': {
            'cancel_sym': round(cancel_sym, 5),
            'cancel_diff': round(cancel_diff, 5),
            'pos_frac_sym': round(float((all_s_sym > 0).mean()), 4),
            'pos_frac_diff': round(float((all_s_diff > 0).mean()), 4),
            'full_pred_letter': item['letters'][c1],
            'full_correct': item['letters'][c1] == item['reordered_gold'],
        },
    }


def run_smoke():
    manifest = json.loads((OUT / 'manifest.json').read_text()) if (OUT / 'manifest.json').exists() else setup_plan()
    items = manifest['items']
    sb_rows = load_all_spinbench_rows()
    bl_rows = load_all_blink_rows()

    # Pick 1 text SpinBench, 1 reference_images SpinBench, and 2 BLINK items
    picked = []
    for cond in [
        lambda x: x['dataset'] == 'spinbench' and x['kind'] == 'text',
        lambda x: x['dataset'] == 'spinbench' and x['kind'] == 'reference_images',
        lambda x: x['dataset'] == 'blink',
    ]:
        for it in items:
            if cond(it) and it['plan_id'] not in [p['plan_id'] for p in picked]:
                picked.append(it)
                break
    for it in items:
        if it['dataset'] == 'blink' and it['plan_id'] not in [p['plan_id'] for p in picked]:
            picked.append(it)
            break

    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)

    for it in picked:
        t0 = time.time()
        raw_row = sb_rows[it['row_index']] if it['dataset'] == 'spinbench' else bl_rows[it['row_index']]
        rec = process_item(adapter, model, it, raw_row, sanity_swap_vit=True)
        dt = time.time() - t0
        for key, vec in rec['single'].items():
            assert np.isfinite(vec).all(), f'NaN in {key}'
        print(
            f"[SMOKE OK {dt:.2f}s] {it['uid']} ({it['kind']}) gold={it['reordered_gold']} "
            f"full={rec['diag']['full_pred_letter']}({rec['diag']['full_correct']}) | "
            f"hist_full={it['hist_full_correct']} z_full={[round(x,2) for x in rec['z_full']]}",
            flush=True,
        )


def run_worker(shard, num_shards):
    manifest = json.loads((OUT / 'manifest.json').read_text())
    my_items = [it for k, it in enumerate(manifest['items']) if k % num_shards == shard]
    sb_rows = load_all_spinbench_rows()
    bl_rows = load_all_blink_rows()

    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)

    t_start = time.time()
    done_now = 0
    for idx_in_shard, it in enumerate(my_items):
        out_p = OUT / f'rows/{it["plan_id"]:04d}.json'
        if out_p.exists():
            continue
        raw_row = sb_rows[it['row_index']] if it['dataset'] == 'spinbench' else bl_rows[it['row_index']]
        rec = process_item(adapter, model, it, raw_row, sanity_swap_vit=(idx_in_shard < 2))
        tmp_p = out_p.with_suffix('.tmp')
        tmp_p.write_text(json.dumps(rec))
        tmp_p.replace(out_p)
        done_now += 1
        if done_now % 15 == 0 or idx_in_shard == len(my_items) - 1:
            print(f'[Shard {shard}] {idx_in_shard + 1}/{len(my_items)} ({time.time() - t_start:.1f}s)', flush=True)


def mcnemar_exact(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    p_half = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_half)


def score_predictors(recs):
    # Return dict of method_name -> list of predicted option indices per rec
    preds = defaultdict(list)
    for r in recs:
        L = len(r['letters'])
        zf = np.asarray(r['z_full'], dtype=np.float64)
        zm = np.asarray(r['z_mean'], dtype=np.float64)
        zsf = np.asarray(r['z_swap_full'], dtype=np.float64)
        zsm = np.asarray(r['z_swap_mean'], dtype=np.float64)
        c1, c2 = r['c1'], r['c2']

        def swap_vec(v):
            sv = np.array(v, dtype=np.float64)
            sv[c1], sv[c2] = sv[c2], sv[c1]
            return sv

        preds['full'].append(int(np.argmax(zf)))
        preds['prior_sub_05'].append(int(np.argmax(zf - 0.5 * zm)))
        preds['prior_sub_10'].append(int(np.argmax(zf - 1.0 * zm)))

        # B0_full_swap: debias Top-2 pair using full prompt swap
        zsf_orig = swap_vec(zsf)
        b0_score = (zf[c1] - zf[c2]) + (zsf[c2] - zsf[c1])
        preds['B0_full_swap'].append(c1 if b0_score > 0 else c2)
        # Also test full-vector B0 swap argmax & prior-subtracted swap
        preds['B0_swap_all'].append(int(np.argmax(0.5 * (zf + zsf_orig))))
        zsm_orig = swap_vec(zsm)
        b0_net = ((zf[c1] - zm[c1]) - (zf[c2] - zm[c2])) + ((zsf[c2] - zsm[c2]) - (zsf[c1] - zsm[c1]))
        preds['B0_full_swap_net'].append(c1 if b0_net > 0 else c2)

        for sname in SINGLE_NAMES:
            sv = np.asarray(r['single'][sname], dtype=np.float64)
            preds[sname].append(int(np.argmax(sv)))
            preds[f'{sname}_sub_mean'].append(int(np.argmax(sv - 0.5 * zm)))

        for pk in PAIR_NAMES:
            dl = r['dual'][pk]
            zp1 = np.asarray(dl['pos_P1'], dtype=np.float64)
            zn1 = np.asarray(dl['neg_P1'], dtype=np.float64)
            zp2 = np.asarray(dl['pos_P2'], dtype=np.float64)
            zn2 = np.asarray(dl['neg_P2'], dtype=np.float64)

            preds[f'B1_superpos_{pk}'].append(int(np.argmax(zp1 + zn1 - zm)))
            pv = (zp1[c1] - zp1[c2]) + (zn1[c1] - zn1[c2]) - 2.0 * (zm[c1] - zm[c2])
            preds[f'B1_purevis_{pk}'].append(c1 if pv > 0 else c2)
            preds[f'B2_release_{pk}'].append(int(np.argmax(zp1 + zn1 - zf)))

            # B3_swap: compare isolated support of c1 in pos stream vs c2 in neg stream, swap-debiased
            e1 = 0.5 * ((zp1[c1] - zp1[c2]) + (zp2[c2] - zp2[c1]))
            e2 = 0.5 * ((zn1[c2] - zn1[c1]) + (zn2[c1] - zn2[c2]))
            preds[f'B3_swap_{pk}'].append(c1 if e1 > e2 else c2)

            # B3_swap_net: subtract mean-baseline swap margins
            e1_net = 0.5 * (((zp1[c1] - zm[c1]) - (zp1[c2] - zm[c2])) + ((zp2[c2] - zsm[c2]) - (zp2[c1] - zsm[c1])))
            e2_net = 0.5 * (((zn1[c2] - zm[c2]) - (zn1[c1] - zm[c1])) + ((zn2[c1] - zsm[c1]) - (zn2[c2] - zsm[c2])))
            preds[f'B3_swap_net_{pk}'].append(c1 if e1_net > e2_net else c2)

            # B4_solo: just positive stream P1 or P1+P2 average
            preds[f'B4_pos_P1_{pk}'].append(int(np.argmax(zp1)))
            zp2_orig = swap_vec(zp2)
            preds[f'B4_pos_swapavg_{pk}'].append(int(np.argmax(0.5 * (zp1 + zp2_orig))))

    return preds


def evaluate_subset(recs, preds):
    n = len(recs)
    gold_ok = {m: [recs[i]['letters'][preds[m][i]] == recs[i]['reordered_gold'] for i in range(n)] for m in preds}
    base_full = gold_ok['full']
    base_b0 = gold_ok['B0_full_swap']
    hist_full = [r['hist_full_correct'] for r in recs]
    hist_mean = [r['hist_mean_correct'] for r in recs]

    rows = []
    for m in preds:
        ok = gold_ok[m]
        acc = sum(ok) / n
        df = acc - sum(base_full) / n
        g_f = sum(a and not b for a, b in zip(ok, base_full))
        l_f = sum(not a and b for a, b in zip(ok, base_full))
        p_f = mcnemar_exact(g_f, l_f)
        db0 = acc - sum(base_b0) / n
        g_b0 = sum(a and not b for a, b in zip(ok, base_b0))
        l_b0 = sum(not a and b for a, b in zip(ok, base_b0))
        rows.append({
            'method': m,
            'correct': sum(ok),
            'n': n,
            'acc_pct': round(acc * 100, 2),
            'delta_full_pp': round(df * 100, 2),
            'gained_vs_full': g_f,
            'lost_vs_full': l_f,
            'mcnemar_p': round(p_f, 5),
            'delta_b0_pp': round(db0 * 100, 2),
            'g_l_vs_b0': f'+{g_b0}/-{l_b0}',
        })
    rows.sort(key=lambda x: (-x['acc_pct'], x['method']))
    ref = {
        'hist_reordered_full_pct': round(sum(hist_full) / n * 100, 2),
        'hist_reordered_mean_oracle_pct': round(sum(hist_mean) / n * 100, 2),
        'stage1_full_logit_pct': round(sum(base_full) / n * 100, 2),
    }
    return ref, rows


def analyze():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    row_files = sorted((OUT / 'rows').glob('*.json'))
    recs = [json.loads(p.read_text()) for p in row_files]
    assert len(recs) == manifest['n_total'], f'Expected {manifest["n_total"]} rows, found {len(recs)}'

    summary = {}
    for subset_name, sub_recs in [
        ('combined_600', recs),
        ('spinbench_300', [r for r in recs if r['dataset'] == 'spinbench']),
        ('blink_300', [r for r in recs if r['dataset'] == 'blink']),
    ]:
        preds = score_predictors(sub_recs)
        ref, table = evaluate_subset(sub_recs, preds)
        summary[subset_name] = {'ref': ref, 'table': table}

        print(f'\n==================== {subset_name} (n={len(sub_recs)}) ====================')
        print(f'Refs: hist_full={ref["hist_reordered_full_pct"]}% | stage1_full_logit={ref["stage1_full_logit_pct"]}% | hist_GOLD_ORACLE={ref["hist_reordered_mean_oracle_pct"]}%')
        print(f'{"Method":<26} {"Acc%":>6} {"vsFull":>8} {"G/L":>9} {"p_val":>8} {"vsB0":>8} {"G/L_B0":>9}')
        for r in table:
            print(
                f'{r["method"]:<26} {r["acc_pct"]:>6.2f} {r["delta_full_pp"]:>+8.2f} '
                f'{("+" + str(r["gained_vs_full"]) + "/-" + str(r["lost_vs_full"])):>9} '
                f'{r["mcnemar_p"]:>8.4f} {r["delta_b0_pp"]:>+8.2f} {r["g_l_vs_b0"]:>9}'
            )

    (OUT / 'stage1_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nSaved stage1_summary.json', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('plan', 'smoke', 'worker', 'analyze'), required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=7)
    args = ap.parse_args()
    if args.mode == 'plan':
        setup_plan()
    elif args.mode == 'smoke':
        run_smoke()
    elif args.mode == 'worker':
        run_worker(args.shard, args.num_shards)
    else:
        analyze()


if __name__ == '__main__':
    main()
