"""
Object-Attention Top-50% Pre-Projector Mean-Replacement Experiment on SpinBench.

Tests the user's hypothesis:
"Keep the Top-50% Pre-Projector visual tokens whose ViT attention focuses on the
foreground object, and mean-replace the remaining 50%."

Evaluated strictly under the Option-Reorder (P1) protocol on the 174 stratified
SpinBench items from Stage 1-4 (135 confirmed-box items + 39 fallback items),
using official greedy model.generate (SB_BUDGETS=(512, 4096)) and official scorer.
Pure torch.no_grad() forward-only; zero gold leakage; fits on 1x 24 GiB GPU.
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.update(
    SHUFFLE_LLM_INPUT_TOKENS="0",
    SHUFFLE_IMAGE_PATCH_TOKENS="0",
    TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1",
)

REPO = Path("/home/jingyue/icml2027/projects/image-token-selector")
RES = Path("/home/jingyue/icml2027")
TF_ROWS_DIR = REPO / "results/training-free-discovery-20261130/rows"
OBJ_ROWS_DIR = REPO / "results/object-region-spinbench-20261103/rows"
OUT_DIR = REPO / "results/object-attn-retention-20261208"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

from evaluation import models, protocols
from evaluation.entropy_ig_retention import retain_indices
from evaluation.patch_embedding_ig import token_coordinates
from evaluation.visual_ig import per_image_means, top_token_indices
from scripts.run_pre_ig_option_reorder import explicit_terminal_letter, reorder
from scripts.run_visual_ig_ablation import prepare

protocols.ROOT = RES
models.ROOT = RES

SB_BUDGETS = (512, 4096)
CONDITIONS = [
    "full",
    "vit_rollout_obj_50",
    "vit_rollout_obj_nonlocal_50",
    "vit_last4_obj_50",
    "obj_seat_50",
    "vit_rollout_sal_50",
    "random_50",
]
OBJ_CONDITIONS = {
    "vit_rollout_obj_50",
    "vit_rollout_obj_nonlocal_50",
    "vit_last4_obj_50",
    "obj_seat_50",
}


def load_tf_spinbench_items():
    items = []
    for p in sorted(glob.glob(str(TF_ROWS_DIR / "*.json"))):
        d = json.load(open(p))
        if d.get("dataset") == "spinbench":
            items.append(d)
    items.sort(key=lambda x: x["plan_id"])
    return items


def load_object_selection(row_index: int):
    rdir = OBJ_ROWS_DIR / f"{row_index:05d}"
    res_path = rdir / "result.json"
    sel_path = rdir / "selection.json"
    if not res_path.is_file() or not sel_path.is_file():
        return False, None
    rd = json.load(open(res_path))
    sd = json.load(open(sel_path))
    confirmed = (
        rd.get("localization_status") == "confirmed"
        and sd.get("status") == "confirmed"
    )
    return confirmed, sd


def compute_patch_object_mask(grid_thw, objects, merge_size=2):
    """
    Map normalized [0, 1000] object boxes onto raw Pre-Projector patch tokens
    in Qwen3.5's exact 2x2 block-grouped order.

    Returns:
      binary_mask: float32 array of shape [N], 1.0 if patch intersects any object box
      overlap_frac: float32 array of shape [N], max intersection fraction in [0, 1]
      neg_dist: float32 array of shape [N], negative distance to nearest object box center
    """
    t_p, h_p, w_p = map(int, grid_thw)
    assert t_p == 1, f"Expected T=1 for image, got {t_p}"
    n_tok = h_p * w_p
    coords = token_coordinates(grid_thw, merge_size=merge_size)
    assert len(coords) == n_tok

    boxes = []
    for obj in objects or []:
        b = obj.get("box_1000")
        if b and len(b) == 4:
            x1, y1, x2, y2 = [float(v) for v in b]
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))

    binary_mask = np.zeros(n_tok, dtype=np.float32)
    overlap_frac = np.zeros(n_tok, dtype=np.float32)
    neg_dist = np.zeros(n_tok, dtype=np.float32)

    if not boxes:
        return binary_mask, overlap_frac, neg_dist

    pw = 1000.0 / w_p
    ph = 1000.0 / h_p
    p_area = pw * ph

    for idx, (y, x) in enumerate(coords):
        px1 = x * pw
        px2 = (x + 1) * pw
        py1 = y * ph
        py2 = (y + 1) * ph
        pcx = 0.5 * (px1 + px2)
        pcy = 0.5 * (py1 + py2)

        best_ov = 0.0
        best_d2 = float("inf")
        for bx1, by1, bx2, by2 in boxes:
            ix = max(0.0, min(px2, bx2) - max(px1, bx1))
            iy = max(0.0, min(py2, by2) - max(py1, by1))
            if ix > 0.0 and iy > 0.0:
                ov = (ix * iy) / p_area
                if ov > best_ov:
                    best_ov = ov
            bcx = 0.5 * (bx1 + bx2)
            bcy = 0.5 * (by1 + by2)
            d2 = (pcx - bcx) ** 2 + (pcy - bcy) ** 2
            if d2 < best_d2:
                best_d2 = d2

        overlap_frac[idx] = best_ov
        if best_ov > 0.0:
            binary_mask[idx] = 1.0
        neg_dist[idx] = -math.sqrt(best_d2)

    return binary_mask, overlap_frac, neg_dist


def extract_vit_rollout_and_last4(vision, pixels, grid_thw, raw_sizes, sizes):
    """
    Run vision encoder once under torch.no_grad() and capture:
      - points: tuple of Pre-Projector tensors [N_j, D_v]
      - full: tuple of Post-Projector tensors [N_j/4, D_llm]
      - rollouts: list of [N_j, N_j] float32 27-layer Attention Rollout matrices
      - last4_attn: list of [N_j, N_j] float32 mean raw attention of last 4 ViT layers
    """
    n_blocks = len(vision.blocks)
    last4_start = max(0, n_blocks - 4)
    rollouts = [torch.eye(n, dtype=torch.float32, device=pixels.device) for n in raw_sizes]
    last4_sum = [torch.zeros((n, n), dtype=torch.float32, device=pixels.device) for n in raw_sizes]
    last4_count = 0

    handles = []
    for blk_idx, blk in enumerate(vision.blocks):
        def attn_pre_hook(mod, args, kwargs, blk_idx=blk_idx):
            nonlocal last4_count
            x_in = args[0] if args else kwargs["hidden_states"]
            cu_seqlens = kwargs["cu_seqlens"]
            cos, sin = kwargs["position_embeddings"]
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
                    if blk_idx >= last4_start:
                        last4_sum[j] = last4_sum[j] + att
                if blk_idx >= last4_start:
                    last4_count += 1

        handles.append(blk.attn.register_forward_pre_hook(attn_pre_hook, with_kwargs=True))

    try:
        with torch.no_grad():
            vis_out = vision(pixels, grid_thw=grid_thw)
            points = tuple(vis_out.last_hidden_state.split(raw_sizes))
            full = tuple(vis_out.pooler_output.split(sizes))
    finally:
        for h in handles:
            h.remove()

    assert last4_count == (n_blocks - last4_start), f"last4_count={last4_count}"
    rollouts_np = [r.cpu().numpy() for r in rollouts]
    last4_np = [(s / float(last4_count)).cpu().numpy() for s in last4_sum]

    for j, r_np in enumerate(rollouts_np):
        err = float(np.abs(r_np.sum(axis=-1) - 1.0).max())
        assert err < 1e-3, f"Rollout row sum error {err} on img {j}"
    for j, a_np in enumerate(last4_np):
        err = float(np.abs(a_np.sum(axis=-1) - 1.0).max())
        assert err < 1e-3, f"Last4 row sum error {err} on img {j}"

    return points, full, rollouts_np, last4_np


def generate_answer(adapter, model, inputs_no_px, mm_payload, letters, reordered_gold):
    """Official greedy generation with SB_BUDGETS=(512, 4096) and explicit_terminal_letter."""
    tok = adapter.processor.tokenizer
    input_len = int(inputs_no_px["input_ids"].shape[1])
    pred_text = ""
    gen_tokens = 0
    budget_used = SB_BUDGETS[0]
    for budget in SB_BUDGETS:
        budget_used = budget
        with torch.no_grad():
            out_ids = model.generate(
                **inputs_no_px,
                mm_encoder_outputs=mm_payload,
                max_new_tokens=budget,
                do_sample=False,
                use_cache=True,
            )
        new_ids = out_ids[0, input_len:]
        gen_tokens = int(new_ids.shape[0])
        pred_text = tok.decode(new_ids, skip_special_tokens=True).strip()
        if gen_tokens < budget:
            break

    parsed, rule = explicit_terminal_letter(pred_text)
    correct = (parsed == reordered_gold) if parsed in letters else False
    return {
        "prediction": pred_text[:300],
        "parsed": parsed,
        "rule": rule,
        "correct": bool(correct),
        "gen_tokens": gen_tokens,
        "budget": budget_used,
    }


def overlap_rate(idx_a, idx_b):
    if torch.is_tensor(idx_a):
        idx_a = idx_a.tolist()
    if torch.is_tensor(idx_b):
        idx_b = idx_b.tolist()
    if len(idx_a) == 0:
        return 0.0
    sa = set(int(x) for x in idx_a)
    sb = set(int(x) for x in idx_b)
    return len(sa & sb) / float(len(sa))


def run_items(mode: str, limit: int = 0):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_out = OUT_DIR / "rows"
    rows_out.mkdir(parents=True, exist_ok=True)

    tf_items = load_tf_spinbench_items()
    if mode == "smoke":
        # Pick 3 confirmed-box items (covering text/reference/candidate) + 1 failed-box item
        confirmed_picks = []
        seen_kinds = set()
        failed_pick = None
        for it in tf_items:
            conf, _ = load_object_selection(it["row_index"])
            if conf and it["kind"] not in seen_kinds:
                confirmed_picks.append(it)
                seen_kinds.add(it["kind"])
            elif not conf and failed_pick is None:
                failed_pick = it
            if len(confirmed_picks) >= 3 and failed_pick is not None:
                break
        tf_items = confirmed_picks + ([failed_pick] if failed_pick else [])
        print(f"[SMOKE] Selected {len(tf_items)} items: {[x['row_index'] for x in tf_items]}", flush=True)
    elif limit > 0:
        tf_items = tf_items[:limit]

    sb_rows = protocols.load_rows("spinbench")

    t0 = time.time()
    print("[MODEL] Loading Qwen3.5-9B...", flush=True)
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    model.eval()
    vision = model.model.visual
    merge_size = int(model.config.vision_config.spatial_merge_size)
    merge_sq = merge_size ** 2
    assert merge_sq == 4
    print(f"[MODEL] Loaded in {time.time() - t0:.1f}s on device={next(vision.parameters()).device}", flush=True)

    def project(xs, sizes, dtype):
        return vision.merger(torch.cat([x.to(dtype) for x in xs])).split(sizes)

    def payload(xs):
        return {"image": BaseModelOutputWithPooling(pooler_output=tuple(xs))}

    done_count = 0
    for idx_i, item in enumerate(tf_items):
        plan_id = int(item["plan_id"])
        row_index = int(item["row_index"])
        out_path = rows_out / f"{plan_id:04d}.json"
        if mode != "smoke" and out_path.is_file():
            done_count += 1
            continue

        item_t0 = time.time()
        row = sb_rows[row_index]
        order1 = list(item["order1"])
        spec = reorder(row, order1)
        image_order = list(spec["image_order"])
        letters = list(spec["letters"])
        reordered_gold = item["reordered_gold"]
        assert image_order == list(item["image_order"]), "image_order mismatch"
        assert letters == list(item["letters"]), "letters mismatch"

        confirmed, sel_data = load_object_selection(row_index)
        if confirmed:
            assert len(sel_data["images"]) == len(image_order), (
                f"img count mismatch row {row_index}: {len(sel_data['images'])} vs {len(image_order)}"
            )

        reordered_sample = protocols.sample("spinbench", spec)
        prepared = prepare(adapter, reordered_sample)
        pixels = prepared.pop("pixel_values").type(vision.dtype)
        grids = prepared.image_grid_thw.tolist()
        raw_sizes = [int(g[0] * g[1] * g[2]) for g in grids]
        sizes = [s // merge_sq for s in raw_sizes]

        points, full, rollouts_np, last4_np = extract_vit_rollout_and_last4(
            vision, pixels, prepared.image_grid_thw, raw_sizes, sizes
        )
        points_means = per_image_means(points)
        full_dtype = full[0].dtype

        # Build Top-50% kept indices per condition
        kept_by_cond = {}
        diag = {
            "num_images": len(grids),
            "raw_sizes": raw_sizes,
            "has_confirmed_boxes": bool(confirmed),
        }

        # 1. Box-free conditions: vit_rollout_sal_50, random_50
        sal_kept = []
        rand_kept = []
        for j, r_np in enumerate(rollouts_np):
            n_tok = r_np.shape[0]
            sal_scores = torch.from_numpy(r_np.sum(axis=0))  # incoming rollout saliency
            sal_kept.append(top_token_indices(sal_scores, 50))

            rng = np.random.RandomState(20261208 + row_index * 100 + j)
            perm = rng.permutation(n_tok)
            k50 = int(sal_kept[-1].numel())
            rand_kept.append(torch.from_numpy(np.sort(perm[:k50])).long())

        kept_by_cond["vit_rollout_sal_50"] = sal_kept
        kept_by_cond["random_50"] = rand_kept

        # 2. Object-box conditions (if confirmed)
        if confirmed:
            ro_obj_kept = []
            ro_obj_nl_kept = []
            l4_obj_kept = []
            seat_kept = []
            obj_fracs = []
            ro_cv_list = []
            l4_cv_list = []

            for j, (grid, r_np, l4_np) in enumerate(zip(grids, rollouts_np, last4_np)):
                orig_j = image_order[j]
                img_sel = sel_data["images"][orig_j]
                bin_mask, ov_frac, neg_dist = compute_patch_object_mask(
                    grid, img_sel.get("objects", []), merge_size=merge_size
                )
                n_tok = len(bin_mask)
                obj_frac = float(bin_mask.mean())
                obj_fracs.append(round(obj_frac, 4))

                # Score 1: 27-layer ViT Rollout onto object patches
                s_ro = r_np @ bin_mask  # shape [N]
                ro_obj_kept.append(top_token_indices(torch.from_numpy(s_ro), 50))
                ro_cv_list.append(float(s_ro.std() / (s_ro.mean() + 1e-12)))

                # Score 2: Non-local 27-layer ViT Rollout onto object patches (zero diagonal)
                r_nl = r_np.copy()
                np.fill_diagonal(r_nl, 0.0)
                s_ro_nl = r_nl @ bin_mask
                ro_obj_nl_kept.append(top_token_indices(torch.from_numpy(s_ro_nl), 50))

                # Score 3: Last-4-layer raw ViT attention onto object patches
                s_l4 = l4_np @ bin_mask
                l4_obj_kept.append(top_token_indices(torch.from_numpy(s_l4), 50))
                l4_cv_list.append(float(s_l4.std() / (s_l4.mean() + 1e-12)))

                # Score 4: Spatial seat on object (overlap_frac primary, -dist tie-break)
                # Normalize neg_dist to small tie-break in (-0.5, 0]
                nd_scale = float(np.max(np.abs(neg_dist))) + 1e-6
                s_seat = ov_frac * 10.0 + (neg_dist / nd_scale)
                seat_kept.append(top_token_indices(torch.from_numpy(s_seat), 50))

            kept_by_cond["vit_rollout_obj_50"] = ro_obj_kept
            kept_by_cond["vit_rollout_obj_nonlocal_50"] = ro_obj_nl_kept
            kept_by_cond["vit_last4_obj_50"] = l4_obj_kept
            kept_by_cond["obj_seat_50"] = seat_kept

            diag["mean_obj_frac"] = round(float(np.mean(obj_fracs)), 4)
            diag["rollout_obj_cv"] = round(float(np.mean(ro_cv_list)), 4)
            diag["last4_obj_cv"] = round(float(np.mean(l4_cv_list)), 4)
            diag["overlap_ro_vs_seat"] = round(
                float(np.mean([overlap_rate(a, b) for a, b in zip(ro_obj_kept, seat_kept)])), 4
            )
            diag["overlap_ro_nl_vs_seat"] = round(
                float(np.mean([overlap_rate(a, b) for a, b in zip(ro_obj_nl_kept, seat_kept)])), 4
            )
            diag["overlap_l4_vs_seat"] = round(
                float(np.mean([overlap_rate(a, b) for a, b in zip(l4_obj_kept, seat_kept)])), 4
            )
            diag["overlap_ro_vs_l4"] = round(
                float(np.mean([overlap_rate(a, b) for a, b in zip(ro_obj_kept, l4_obj_kept)])), 4
            )
            diag["overlap_ro_vs_sal"] = round(
                float(np.mean([overlap_rate(a, b) for a, b in zip(ro_obj_kept, sal_kept)])), 4
            )

        # Evaluate conditions with official greedy generate
        results = {}
        # Full first
        results["full"] = generate_answer(
            adapter, model, prepared, payload(full), letters, reordered_gold
        )

        for cond in CONDITIONS[1:]:
            if cond in OBJ_CONDITIONS and not confirmed:
                results[cond] = dict(results["full"], fallback_to_full=True)
                continue
            kept_list = kept_by_cond[cond]
            replaced_pts = []
            for pt, mn, k in zip(points, points_means, kept_list):
                res = mn.to(pt.dtype).expand_as(pt).clone()
                k_dev = k.to(pt.device)
                res[k_dev] = pt[k_dev]
                replaced_pts.append(res)
            replaced_pts = tuple(replaced_pts)
            proj_feat = project(replaced_pts, sizes, full_dtype)
            results[cond] = generate_answer(
                adapter, model, prepared, payload(proj_feat), letters, reordered_gold
            )
            results[cond]["fallback_to_full"] = False

        rec = {
            "plan_id": plan_id,
            "row_index": row_index,
            "uid": item.get("uid"),
            "kind": item.get("kind"),
            "stratum": item.get("stratum"),
            "reordered_gold": reordered_gold,
            "hist_full_correct": bool(item["hist_full_correct"]),
            "has_confirmed_boxes": bool(confirmed),
            "diag": diag,
            "results": results,
            "seconds": round(time.time() - item_t0, 2),
        }

        if mode != "smoke":
            tmp_path = out_path.with_suffix(".json.tmp")
            with open(tmp_path, "w") as f:
                json.dump(rec, f, ensure_ascii=False)
            tmp_path.replace(out_path)

        done_count += 1
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        full_match = (results["full"]["correct"] == bool(item["hist_full_correct"]))
        print(
            f"[{done_count}/{len(tf_items)}] plan={plan_id:04d} row={row_index:04d} "
            f"conf={int(confirmed)} kind={item['kind'][:4]} "
            f"full={int(results['full']['correct'])}(match={int(full_match)}) "
            f"ro_obj={int(results['vit_rollout_obj_50']['correct'])} "
            f"ro_nl={int(results['vit_rollout_obj_nonlocal_50']['correct'])} "
            f"l4_obj={int(results['vit_last4_obj_50']['correct'])} "
            f"seat={int(results['obj_seat_50']['correct'])} "
            f"sal={int(results['vit_rollout_sal_50']['correct'])} "
            f"rnd={int(results['random_50']['correct'])} "
            f"t={rec['seconds']:.1f}s peak={peak_gb:.2f}GB",
            flush=True,
        )

    if mode == "smoke":
        print(f"[SMOKE DONE] Peak VRAM = {torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB", flush=True)


def exact_mcnemar_p(gained: int, lost: int) -> float:
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    # Two-sided exact binomial test p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def analyze():
    row_files = sorted(glob.glob(str(OUT_DIR / "rows/*.json")))
    records = [json.load(open(p)) for p in row_files]
    n_all = len(records)
    conf_recs = [r for r in records if r["has_confirmed_boxes"]]
    n_conf = len(conf_recs)

    full_parity = sum(1 for r in records if r["results"]["full"]["correct"] == r["hist_full_correct"])

    def summarize_subset(recs, label):
        n = len(recs)
        full_c = [r["results"]["full"]["correct"] for r in recs]
        full_acc = sum(full_c) / float(n) if n else 0.0
        table = {}
        for cond in CONDITIONS:
            c = [r["results"][cond]["correct"] for r in recs]
            acc = sum(c) / float(n) if n else 0.0
            gained = sum(1 for f, x in zip(full_c, c) if (not f) and x)
            lost = sum(1 for f, x in zip(full_c, c) if f and (not x))
            p_val = exact_mcnemar_p(gained, lost)
            table[cond] = {
                "correct": int(sum(c)),
                "total": n,
                "acc": round(acc * 100.0, 2),
                "delta_pp": round((acc - full_acc) * 100.0, 2),
                "gained": gained,
                "lost": lost,
                "mcnemar_p": round(p_val, 5),
            }
        return {"label": label, "n": n, "conditions": table}

    by_kind = {}
    for k in sorted(set(r["kind"] for r in conf_recs)):
        sub = [r for r in conf_recs if r["kind"] == k]
        by_kind[k] = summarize_subset(sub, f"confirmed_{k}")

    # Diagnostic averages on confirmed subset
    diag_keys = [
        "mean_obj_frac",
        "rollout_obj_cv",
        "last4_obj_cv",
        "overlap_ro_vs_seat",
        "overlap_ro_nl_vs_seat",
        "overlap_l4_vs_seat",
        "overlap_ro_vs_l4",
        "overlap_ro_vs_sal",
    ]
    diag_avg = {}
    for dk in diag_keys:
        vals = [r["diag"][dk] for r in conf_recs if dk in r.get("diag", {})]
        if vals:
            diag_avg[dk] = round(float(np.mean(vals)), 4)

    summary = {
        "n_all": n_all,
        "n_confirmed": n_conf,
        "full_parity_vs_stage1_4": f"{full_parity}/{n_all}",
        "confirmed_subset": summarize_subset(conf_recs, "confirmed_box_subset"),
        "all_174": summarize_subset(records, "all_174_with_fallback"),
        "confirmed_by_kind": by_kind,
        "diagnostics_confirmed": diag_avg,
    }

    sum_path = OUT_DIR / "summary.json"
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"=== SUMMARY (n_all={n_all}, n_confirmed={n_conf}, full_parity={full_parity}/{n_all}) ===")
    for sec_name in ("confirmed_subset", "all_174"):
        sec = summary[sec_name]
        print(f"\n--- {sec['label']} (n={sec['n']}) ---")
        for cond in CONDITIONS:
            st = sec["conditions"][cond]
            print(
                f"  {cond:28s}: {st['correct']:3d}/{st['total']} = {st['acc']:6.2f}% "
                f"({st['delta_pp']:+6.2f} pp) | +{st['gained']}/-{st['lost']} | p={st['mcnemar_p']:.4f}"
            )
    print("\n--- Diagnostics (confirmed subset) ---")
    for k, v in diag_avg.items():
        print(f"  {k:26s}: {v:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "run", "analyze"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.mode in ("smoke", "run"):
        run_items(args.mode, limit=args.limit)
    elif args.mode == "analyze":
        analyze()


if __name__ == "__main__":
    main()
