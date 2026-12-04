#!/usr/bin/env python3
"""
Broad Training-Free Inference-Time Probes for Image Token Selector (Qwen3.5-9B).

Tests three orthogonal training-free hypotheses in a single unified pass per sample
(strictly in reordered option order, zero gold leakage, zero backprop):

  Probe 1 (Route A — Mid-to-Late Visual Anchoring / Counter-Flip Decoding):
    - Full 32-layer Logit Lens for unmodified `full` (X) and Pre-Merger `mean` (mu).
    - Visual-Delta Contrastive Decoding: z_L31(X) - alpha * z_L31(mu)
    - Counter-Flip Mid-Late Anchoring:   z_L31(X) - alpha * z_L31(mu)
                                       + beta * (z_Lmid(X) - z_Lmid(mu))

  Probe 2 (Route C — Surgical Visual-Sink Pre-Merger Mean Replacement):
    - Replace ONLY top 1% / 3% / 5% extreme visual sink tokens (4 image corners,
      ViT Rollout Col-Hub sinks, or Pre-Merger norm outliers) with per-image mean mu,
      leaving the remaining 95%-99% visual tokens untouched.

  Probe 3 (Route B — Centered Rollout Left Singular Vector `u1` Object Ensembling):
    - Compute centered ViT rollout R_tilde = R - mean_row(R) = U S V^T (with
      automatic spectral feature-affinity fallback if ViT attention weights are not
      exposed under FlashAttention/SDPA).
    - Split each image into K=2 complementary semantic object views via `u1 > median`
      and `u1 <= median`, run Pre-Merger mean replacement on each view, and evaluate
      sensitivity-weighted & mid-late consistency-weighted ensembling (+ 2-way oracle).

Usage (from repo root of https://github.com/asdf12221/image-token-selector):
  # 1. Quick 10-question smoke test
  CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_broad_probes.py run \
      --resources . --output results/tf-broad-probes-smoke --limit 10

  # 2. Stratified 300-question SpinBench scan (resumable)
  CUDA_VISIBLE_DEVICES=0 python scripts/run_tf_broad_probes.py run \
      --resources . --output results/tf-broad-probes-300 --n-samples 300

  # 3. Recompute summary table from saved rows
  python scripts/run_tf_broad_probes.py report --output results/tf-broad-probes-300
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# Allow dropping this file directly into <repo>/scripts/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SHUFFLE_LLM_INPUT_TOKENS", "0")
os.environ.setdefault("SHUFFLE_IMAGE_PATCH_TOKENS", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MID_LAYERS = (14, 15, 16, 17, 18, 20, 22, 24)
ALPHA_GRID = (0.0, 0.3, 0.5, 0.8, 1.0)
BETA_GRID = (0.5, 1.0, 2.0)
SINK_PCTS = (1, 3, 5)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def stratified_sample_indices(rows: list[dict], n_samples: int, seed: int = 42) -> list[int]:
    if n_samples <= 0 or n_samples >= len(rows):
        return list(range(len(rows)))
    by_task: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        task = row.get("metadata", {}).get("task_type", "unknown")
        by_task[task].append(idx)

    total = len(rows)
    counts = {k: (len(v) * n_samples) // total for k, v in by_task.items()}
    rem = n_samples - sum(counts.values())
    order = sorted(by_task.keys(), key=lambda k: (-((len(by_task[k]) * n_samples) % total), k))
    for k in order[:rem]:
        counts[k] += 1

    rng = random.Random(seed)
    chosen: list[int] = []
    for k in sorted(by_task.keys()):
        chosen.extend(rng.sample(by_task[k], counts[k]))
    return sorted(chosen)


def candidate_margin(logits: np.ndarray, gold_idx: int) -> float:
    gold_val = float(logits[gold_idx])
    foils = [float(logits[i]) for i in range(len(logits)) if i != gold_idx]
    return gold_val - max(foils) if foils else 0.0


def pred_is_correct(logits: np.ndarray, gold_idx: int) -> bool:
    return int(np.argmax(logits)) == gold_idx


def paired_bootstrap_ci(
    a_correct: list[int], b_correct: list[int], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean_diff_pp, ci_low_pp, ci_high_pp) for (a - b)."""
    a = np.asarray(a_correct, dtype=np.float64)
    b = np.asarray(b_correct, dtype=np.float64)
    diff = a - b
    mean_pp = float(diff.mean() * 100.0)
    if len(diff) < 2:
        return mean_pp, mean_pp, mean_pp
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return mean_pp, float(lo), float(hi)


# ---------------------------------------------------------------------------
# ViT Rollout & Zero-Shot `u1` Object Partitioning
# ---------------------------------------------------------------------------

class ViTAttentionRolloutCapture:
    """
    Lightweight hook to capture per-layer ViT attention weights and compute
    per-image attention rollout R_i (N_i x N_i).

    Works cleanly when the vision encoder runs with eager attention (returning
    attention weights). If the vision encoder uses FlashAttention/SDPA and does
    not expose attention weights, `rollouts` stays empty and the caller falls
    back seamlessly to centered pre-merger feature-affinity SVD.
    """

    def __init__(self, vision_model: torch.nn.Module):
        self.vision = vision_model
        self.handles: list[Any] = []
        self.layer_attns: list[torch.Tensor] = []

    def __enter__(self):
        blocks = getattr(self.vision, "blocks", None)
        if blocks is not None:
            for blk in blocks:
                attn = getattr(blk, "attn", None)
                if attn is not None:
                    self.handles.append(attn.register_forward_hook(self._hook))
        return self

    def _hook(self, _module, _inputs, output):
        # Eager attention modules typically return (attn_out, attn_weights)
        if isinstance(output, tuple) and len(output) >= 2 and isinstance(output[1], torch.Tensor):
            w = output[1].detach()
            if w.ndim == 4:
                # (B, H, N, N) -> head-averaged (N, N)
                w = w[0].float().mean(dim=0).cpu()
                self.layer_attns.append(w)
            elif w.ndim == 3:
                w = w.float().mean(dim=0).cpu()
                self.layer_attns.append(w)

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def compute_per_image_rollouts(self, token_counts: list[int]) -> list[np.ndarray] | None:
        if not self.layer_attns:
            return None
        total_n = sum(token_counts)
        valid = [w for w in self.layer_attns if w.shape[0] == total_n and w.shape[1] == total_n]
        if not valid:
            return None

        # Compute rollout block-by-block per image to avoid cross-image leakage
        rollouts: list[np.ndarray] = []
        offset = 0
        for n in token_counts:
            eye = torch.eye(n, dtype=torch.float32)
            R = eye.clone()
            for w in valid:
                sub = w[offset : offset + n, offset : offset + n]
                a = 0.5 * sub + 0.5 * eye
                a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                R = a @ R
            rollouts.append(R.numpy())
            offset += n
        return rollouts


def compute_image_structural_maps(
    pre_tokens: torch.Tensor,
    grid_hw: tuple[int, int],
    rollout: np.ndarray | None,
    spatial_merge_size: int,
) -> dict[str, Any]:
    """
    For one image's pre-merger tokens (N, D) on grid (H, W):
      - `u1`: left singular vector of centered rollout R_tilde (or centered
              cosine-affinity fallback), providing zero-shot semantic object split.
      - `col_hub`: incoming rollout hubness score per token (or mean affinity).
      - `norm_score`: ||x_i - mu||_2 deviation norm per token.
      - `corner_mask`: four physical corner patches in Qwen pre-merger order.
    """
    x = pre_tokens.detach().float().cpu()
    n = x.shape[0]
    gh, gw = grid_hw
    mu = x.mean(dim=0, keepdim=True)
    norm_score = torch.norm(x - mu, dim=-1).numpy()

    source = "vit_rollout"
    if rollout is not None and rollout.shape == (n, n):
        R = rollout.astype(np.float32)
        col_hub = R.mean(axis=0)
        R_tilde = R - R.mean(axis=0, keepdims=True)
    else:
        # Spectral fallback: centered cosine affinity of pre-merger ViT tokens
        source = "spectral_affinity_fallback"
        x_norm = F.normalize(x, dim=-1).numpy()
        A = x_norm @ x_norm.T
        col_hub = A.mean(axis=0)
        R_tilde = A - A.mean(axis=0, keepdims=True)

    # Top-1 left singular vector u1 (receiver / semantic object partition)
    U, S, _ = np.linalg.svd(R_tilde, full_matrices=False)
    u1 = U[:, 0]
    var1 = float((S[0] ** 2) / (np.sum(S ** 2) + 1e-12))

    # Qwen packs each spatial merge block contiguously in `pre_tokens`.
    corner_mask = np.zeros((gh, gw), dtype=bool)
    corner_mask[0, 0] = True
    corner_mask[0, -1] = True
    corner_mask[-1, 0] = True
    corner_mask[-1, -1] = True
    m = spatial_merge_size
    corner_flat = corner_mask.reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)
    assert len(corner_flat) == n

    return {
        "source": source,
        "u1": u1,
        "var1": var1,
        "col_hub": col_hub,
        "norm_score": norm_score,
        "corner_mask": corner_flat,
    }


def apply_pre_merger_mean_replace(
    points: tuple[torch.Tensor, ...],
    drop_masks: list[np.ndarray],
) -> tuple[torch.Tensor, ...]:
    """Replace tokens where drop_mask[j] == True with that image's mean vector mu_j."""
    out = []
    for x, dmask in zip(points, drop_masks, strict=True):
        x_new = x.clone()
        mu = x.float().mean(dim=0, keepdim=True).to(x.dtype)
        idx = torch.as_tensor(dmask, dtype=torch.bool, device=x.device)
        if idx.any():
            x_new[idx] = mu
        out.append(x_new)
    return tuple(out)


# ---------------------------------------------------------------------------
# Core Per-Sample Evaluation
# ---------------------------------------------------------------------------

def run_single_sample(adapter, row: dict, row_index: int) -> dict[str, Any]:
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation import protocols
    from scripts.run_pre_ig_option_reorder import balanced_permutations, reorder
    from scripts.run_visual_ig_ablation import prepare

    model = adapter.model
    tok = adapter.processor.tokenizer
    vision = model.model.visual

    # Build deterministic reordered prompt (same protocol as run_spinbench_pre_ig_mean.py)
    _identity, perm, *_ = balanced_permutations(row, row_index)
    spec = reorder(row, perm)
    letters: list[str] = list(spec["letters"])
    gold_orig = row["answer"].strip()
    orig_gold_pos = letters.index(gold_orig)
    # In reordered spec, new_to_original[new_idx] = orig_idx
    gold_reordered_idx = perm.index(orig_gold_pos)
    gold_reordered_letter = letters[gold_reordered_idx]

    cand_token_ids = []
    for letter in letters:
        token_id, = tok.encode(letter, add_special_tokens=False)
        cand_token_ids.append(token_id)
    reordered = prepare(adapter, protocols.sample("spinbench", spec))

    pixel_values = reordered.pop("pixel_values")
    image_grid_thw = reordered.image_grid_thw
    grids = image_grid_thw.tolist()  # [[T, H, W], ...]

    # 1. Extract Pre-Merger visual tokens (+ ViT rollout if exposed)
    with torch.no_grad():
        with ViTAttentionRolloutCapture(vision) as cap:
            vis_out = model.model.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
        full_post = tuple(vis_out.pooler_output)
        post_sizes = [len(x) for x in full_post]
        spatial_merge_size = model.config.vision_config.spatial_merge_size
        pre_sizes = [s * spatial_merge_size ** 2 for s in post_sizes]
        points = tuple(vis_out.last_hidden_state.split(pre_sizes))
        rollouts = cap.compute_per_image_rollouts(pre_sizes)

        aff = dict(reordered)
        aff["position_ids"], _ = model.model.get_rope_index(
            input_ids=aff["input_ids"],
            mm_token_type_ids=aff["mm_token_type_ids"],
            image_grid_thw=aff["image_grid_thw"],
            attention_mask=aff["attention_mask"],
        )

    def project(xs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        cat = torch.cat([x.to(full_post[0].dtype) for x in xs], dim=0)
        return vision.merger(cat).split(post_sizes)

    def payload(xs: tuple[torch.Tensor, ...]) -> dict[str, Any]:
        return {"image": BaseModelOutputWithPooling(pooler_output=tuple(xs))}

    lm_head = model.lm_head
    final_norm = model.model.language_model.norm
    cand_w = lm_head.weight[cand_token_ids]  # (C, D)
    cand_b = None if lm_head.bias is None else lm_head.bias[cand_token_ids]

    def forward_layer_logits(
        xs_pre: tuple[torch.Tensor, ...], all_layers: bool = True
    ) -> np.ndarray:
        """
        Run one forward pass and return candidate logits:
          - if all_layers=True:  shape (num_layers, C) via Logit Lens (L0..L_{N-1})
          - if all_layers=False: shape (C,) for final layer only
        """
        with torch.no_grad():
            model.model.rope_deltas = None
            out = model.model(
                **aff,
                mm_encoder_outputs=payload(project(xs_pre)),
                use_cache=False,
                return_dict=True,
                output_hidden_states=all_layers,
            )
            if not all_layers:
                h = out.last_hidden_state[:, -1, :]  # already post-norm
                logits = F.linear(h, cand_w, cand_b).float().squeeze(0).cpu().numpy()
                return logits

            # hidden_states[0] is embeddings; hidden_states[1:] are layer 0..L-1 outputs
            hs = (*out.hidden_states[1:-1], out.last_hidden_state)
            layer_logits = []
            for li, h_l in enumerate(hs):
                h_last = (out.last_hidden_state if li == len(hs) - 1 else h_l)[:, -1, :]
                if li < len(hs) - 1:
                    h_last = final_norm(h_last)
                lg = F.linear(h_last, cand_w, cand_b).float().squeeze(0).cpu().numpy()
                layer_logits.append(lg)
            return np.stack(layer_logits, axis=0)  # (L, C)

    # 2. Structural maps per image (u1, col_hub, norm_score, corner_mask)
    struct_maps = []
    for j, x_j in enumerate(points):
        _t, gh, gw = grids[j]
        r_j = None if rollouts is None else rollouts[j]
        struct_maps.append(compute_image_structural_maps(x_j, (gh, gw), r_j, spatial_merge_size))

    # ------------------------------------------------------------------
    # PROBE 1: Full vs Mean Baseline across ALL Decoder Layers (L0..L31)
    # ------------------------------------------------------------------
    all_drop = [np.ones(len(x), dtype=bool) for x in points]
    mean_points = apply_pre_merger_mean_replace(points, all_drop)

    logits_full_layers = forward_layer_logits(points, all_layers=True)        # (L, C)
    logits_mean_layers = forward_layer_logits(mean_points, all_layers=True)   # (L, C)

    # ------------------------------------------------------------------
    # PROBE 2: Surgical Visual-Sink Mean Replacement (Corners / ColHub / Norm)
    # ------------------------------------------------------------------
    probe2_logits: dict[str, list[float]] = {}

    # 2a. 4 corners per image
    corner_masks = [m["corner_mask"] for m in struct_maps]
    pts_corners = apply_pre_merger_mean_replace(points, corner_masks)
    probe2_logits["sink_corners"] = forward_layer_logits(pts_corners, all_layers=False).tolist()

    # 2b. Top p% ViT Col-Hub sinks & Pre-Merger Norm outliers
    for pct in SINK_PCTS:
        hub_masks = []
        norm_masks = []
        for m in struct_maps:
            n_tok = len(m["col_hub"])
            k = max(1, int(round(n_tok * pct / 100.0)))
            hm = np.zeros(n_tok, dtype=bool)
            hm[np.argsort(m["col_hub"])[-k:]] = True
            hub_masks.append(hm)

            nm = np.zeros(n_tok, dtype=bool)
            nm[np.argsort(m["norm_score"])[-k:]] = True
            norm_masks.append(nm)

        pts_hub = apply_pre_merger_mean_replace(points, hub_masks)
        pts_norm = apply_pre_merger_mean_replace(points, norm_masks)
        probe2_logits[f"sink_colhub_top{pct}pct"] = forward_layer_logits(
            pts_hub, all_layers=False
        ).tolist()
        probe2_logits[f"sink_norm_top{pct}pct"] = forward_layer_logits(
            pts_norm, all_layers=False
        ).tolist()

    # ------------------------------------------------------------------
    # PROBE 3: Zero-Shot `u1` Complementary Object Partition Ensembling
    # ------------------------------------------------------------------
    # Drop u1 <= median (keep u1_pos) vs Drop u1 > median (keep u1_neg)
    drop_for_pos = [m["u1"] <= np.median(m["u1"]) for m in struct_maps]
    drop_for_neg = [~dm for dm in drop_for_pos]

    pts_u1_pos = apply_pre_merger_mean_replace(points, drop_for_pos)
    pts_u1_neg = apply_pre_merger_mean_replace(points, drop_for_neg)

    # Run all_layers=True so we can also score mid-to-late consistency!
    logits_u1_pos_layers = forward_layer_logits(pts_u1_pos, all_layers=True)
    logits_u1_neg_layers = forward_layer_logits(pts_u1_neg, all_layers=True)

    return {
        "row_index": row_index,
        "task": row.get("metadata", {}).get("task_type", "unknown"),
        "letters": letters,
        "gold_orig": gold_orig,
        "gold_reordered_letter": gold_reordered_letter,
        "gold_reordered_idx": gold_reordered_idx,
        "n_images": len(points),
        "rollout_source": struct_maps[0]["source"] if struct_maps else "none",
        "u1_var1_mean": float(np.mean([m["var1"] for m in struct_maps])),
        "full_layers": logits_full_layers.tolist(),
        "mean_layers": logits_mean_layers.tolist(),
        "probe2_logits": probe2_logits,
        "u1_pos_layers": logits_u1_pos_layers.tolist(),
        "u1_neg_layers": logits_u1_neg_layers.tolist(),
    }


# ---------------------------------------------------------------------------
# Offline Report & Aggregation
# ---------------------------------------------------------------------------

def build_report(out_dir: Path) -> dict[str, Any]:
    rows_dir = out_dir / "rows"
    files = sorted(rows_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No row results found in {rows_dir}")
    records = [read_json(p) for p in files]
    n = len(records)
    num_layers = len(records[0]["full_layers"])

    # Baseline L31
    base_corr: list[int] = []
    base_margins: list[float] = []
    for r in records:
        g = r["gold_reordered_idx"]
        lg = np.asarray(r["full_layers"][-1], dtype=np.float64)
        base_corr.append(int(pred_is_correct(lg, g)))
        base_margins.append(candidate_margin(lg, g))

    def eval_method(name: str, preds_corr: list[int], margins: list[float]) -> dict[str, Any]:
        acc = float(np.mean(preds_corr) * 100.0)
        delta_pp, lo, hi = paired_bootstrap_ci(preds_corr, base_corr)
        return {
            "name": name,
            "acc_pct": round(acc, 2),
            "delta_pp": round(delta_pp, 2),
            "ci95_pp": [round(lo, 2), round(hi, 2)],
            "mean_margin": round(float(np.mean(margins)), 3),
        }

    summary: dict[str, Any] = {
        "n_samples": n,
        "num_layers": num_layers,
        "rollout_sources": {
            s: sum(1 for r in records if r.get("rollout_source") == s)
            for s in sorted({r.get("rollout_source", "none") for r in records})
        },
        "baseline_L31": eval_method("full_L31", base_corr, base_margins),
        "probe1_layer_curve": [],
        "probe1_counter_flip": [],
        "probe2_surgical_sinks": [],
        "probe3_u1_ensembling": [],
    }

    # --- Probe 1a: Every layer Logit Lens accuracy ---
    for li in range(num_layers):
        c_list, m_list = [], []
        for r in records:
            g = r["gold_reordered_idx"]
            lg = np.asarray(r["full_layers"][li], dtype=np.float64)
            c_list.append(int(pred_is_correct(lg, g)))
            m_list.append(candidate_margin(lg, g))
        summary["probe1_layer_curve"].append(eval_method(f"full_L{li:02d}", c_list, m_list))

    # --- Probe 1b: Visual-Delta & Mid-Late Counter-Flip Decoding ---
    for alpha in ALPHA_GRID:
        if alpha > 0:
            c_list, m_list = [], []
            for r in records:
                g = r["gold_reordered_idx"]
                zf = np.asarray(r["full_layers"][-1], dtype=np.float64)
                zm = np.asarray(r["mean_layers"][-1], dtype=np.float64)
                lg = zf - alpha * zm
                c_list.append(int(pred_is_correct(lg, g)))
                m_list.append(candidate_margin(lg, g))
            summary["probe1_counter_flip"].append(
                eval_method(f"vis_delta_L31_a{alpha}", c_list, m_list)
            )

    for lmid in MID_LAYERS:
        if lmid >= num_layers:
            continue
        for alpha in (0.0, 0.5, 1.0):
            for beta in BETA_GRID:
                c_list, m_list = [], []
                for r in records:
                    g = r["gold_reordered_idx"]
                    zf31 = np.asarray(r["full_layers"][-1], dtype=np.float64)
                    zm31 = np.asarray(r["mean_layers"][-1], dtype=np.float64)
                    zf_m = np.asarray(r["full_layers"][lmid], dtype=np.float64)
                    zm_m = np.asarray(r["mean_layers"][lmid], dtype=np.float64)
                    lg = (zf31 - alpha * zm31) + beta * (zf_m - zm_m)
                    c_list.append(int(pred_is_correct(lg, g)))
                    m_list.append(candidate_margin(lg, g))
                summary["probe1_counter_flip"].append(
                    eval_method(f"counter_flip_L{lmid}_a{alpha}_b{beta}", c_list, m_list)
                )

    # --- Probe 2: Surgical Sinks ---
    p2_keys = list(records[0]["probe2_logits"].keys())
    for k in p2_keys:
        c_list, m_list = [], []
        for r in records:
            g = r["gold_reordered_idx"]
            lg = np.asarray(r["probe2_logits"][k], dtype=np.float64)
            c_list.append(int(pred_is_correct(lg, g)))
            m_list.append(candidate_margin(lg, g))
        summary["probe2_surgical_sinks"].append(eval_method(k, c_list, m_list))

    # --- Probe 3: u1 Complementary Object Views ---
    u1_methods: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    l_anchor = min(17, num_layers - 2)
    for r in records:
        g = r["gold_reordered_idx"]
        zm31 = np.asarray(r["mean_layers"][-1], dtype=np.float64)
        zp31 = np.asarray(r["u1_pos_layers"][-1], dtype=np.float64)
        zn31 = np.asarray(r["u1_neg_layers"][-1], dtype=np.float64)
        zp_mid = np.asarray(r["u1_pos_layers"][l_anchor], dtype=np.float64)
        zn_mid = np.asarray(r["u1_neg_layers"][l_anchor], dtype=np.float64)
        zf31 = np.asarray(r["full_layers"][-1], dtype=np.float64)

        # Sensitivity weights ||z(X_k) - z(mu)||_2
        wp = float(np.linalg.norm(zp31 - zm31) + 1e-6)
        wn = float(np.linalg.norm(zn31 - zm31) + 1e-6)
        z_sens = (wp * zp31 + wn * zn31) / (wp + wn)

        # Mid-to-late consistency weights (higher if L17 & L31 agree on argmax)
        cp = 2.0 if int(np.argmax(zp_mid)) == int(np.argmax(zp31)) else 0.5
        cn = 2.0 if int(np.argmax(zn_mid)) == int(np.argmax(zn31)) else 0.5
        z_cons = (cp * zp31 + cn * zn31) / (cp + cn)

        # 3-way ensemble: full + u1_pos + u1_neg
        z_3way = (zf31 + zp31 + zn31) / 3.0

        for name, lg in (
            ("u1_pos_only", zp31),
            ("u1_neg_only", zn31),
            ("u1_avg_2way", 0.5 * (zp31 + zn31)),
            ("u1_vis_sensitivity_weighted", z_sens),
            ("u1_mid_late_consistency_weighted", z_cons),
            ("u1_full_3way_avg", z_3way),
        ):
            u1_methods[name][0].append(int(pred_is_correct(lg, g)))
            u1_methods[name][1].append(candidate_margin(lg, g))

        # 2-way oracle upper bound (either u1_pos or u1_neg is correct)
        orc = int(pred_is_correct(zp31, g) or pred_is_correct(zn31, g))
        u1_methods["u1_2way_oracle_upper_bound"][0].append(orc)
        u1_methods["u1_2way_oracle_upper_bound"][1].append(
            max(candidate_margin(zp31, g), candidate_margin(zn31, g))
        )

    for name, (c_list, m_list) in u1_methods.items():
        summary["probe3_u1_ensembling"].append(eval_method(name, c_list, m_list))

    write_json(out_dir / "summary.json", summary)

    # Print readable table
    print(f"\n=== Broad Training-Free Probes Report (N={n}, rollout={summary['rollout_sources']}) ===")
    b = summary["baseline_L31"]
    print(f"Baseline full_L31: {b['acc_pct']:.2f}% (mean margin={b['mean_margin']:+.3f})\n")

    print("--- Probe 1a: Top-5 Single Layers (Logit Lens on unmodified full) ---")
    for row in sorted(summary["probe1_layer_curve"], key=lambda x: -x["acc_pct"])[:5]:
        print(f"  {row['name']:12s}: {row['acc_pct']:6.2f}% ({row['delta_pp']:+6.2f} pp, CI {row['ci95_pp']}, margin={row['mean_margin']:+.3f})")

    print("\n--- Probe 1b: Top-5 Counter-Flip / Visual-Delta Decoding ---")
    for row in sorted(summary["probe1_counter_flip"], key=lambda x: -x["acc_pct"])[:5]:
        print(f"  {row['name']:30s}: {row['acc_pct']:6.2f}% ({row['delta_pp']:+6.2f} pp, CI {row['ci95_pp']}, margin={row['mean_margin']:+.3f})")

    print("\n--- Probe 2: Surgical Visual-Sink Mean Replacement ---")
    for row in summary["probe2_surgical_sinks"]:
        print(f"  {row['name']:24s}: {row['acc_pct']:6.2f}% ({row['delta_pp']:+6.2f} pp, CI {row['ci95_pp']}, margin={row['mean_margin']:+.3f})")

    print("\n--- Probe 3: Zero-Shot `u1` Object Partition Ensembling ---")
    for row in summary["probe3_u1_ensembling"]:
        print(f"  {row['name']:34s}: {row['acc_pct']:6.2f}% ({row['delta_pp']:+6.2f} pp, CI {row['ci95_pp']}, margin={row['mean_margin']:+.3f})")

    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("run", "report"))
    ap.add_argument("--resources", type=Path, default=ROOT, help="Root containing datasets/ and models/.")
    ap.add_argument("--output", type=Path, required=True, help="Output directory for rows and summary.")
    ap.add_argument("--n-samples", type=int, default=300, help="Stratified SpinBench sample count (<=0 for full).")
    ap.add_argument("--limit", type=int, default=None, help="Optional prefix cap for quick smoke tests.")
    ap.add_argument("--seed", type=int, default=42, help="Seed for stratified sampling.")
    args = ap.parse_args()

    out_dir = args.output.resolve()
    if args.mode == "report":
        build_report(out_dir)
        return

    from evaluation import models, protocols

    resources = args.resources.resolve()
    protocols.ROOT = models.ROOT = resources
    rows = protocols.load_rows("spinbench")
    indices = stratified_sample_indices(rows, args.n_samples, seed=args.seed)
    if args.limit is not None:
        indices = indices[: args.limit]

    write_json(
        out_dir / "manifest.json",
        {
            "dataset": "spinbench",
            "n_samples": len(indices),
            "seed": args.seed,
            "row_indices": indices,
            "mid_layers": list(MID_LAYERS),
            "sink_pcts": list(SINK_PCTS),
        },
    )

    assert torch.cuda.is_available(), "CUDA GPU required."
    torch.set_num_threads(3)
    adapter = models.Qwen()
    adapter.model.requires_grad_(False)
    adapter.model.eval()

    t0 = time.time()
    done = 0
    for step, row_idx in enumerate(indices, 1):
        row_path = out_dir / "rows" / f"{row_idx:05d}.json"
        if row_path.exists():
            continue
        res = run_single_sample(adapter, rows[row_idx], row_idx)
        write_json(row_path, res)
        done += 1
        if step % 10 == 0 or step == len(indices):
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-6)
            print(f"[{step}/{len(indices)}] row={row_idx} ({rate:.2f} samples/s, rollout={res['rollout_source']})", flush=True)

    build_report(out_dir)


if __name__ == "__main__":
    main()