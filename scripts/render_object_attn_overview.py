"""Render overview figure for Object-Attention Top-50% Mean-Replacement Experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SUMMARY = REPO / "docs/reports/object-attn-retention-20261208/summary.json"
DEFAULT_OUT = REPO / "docs/reports/object-attn-retention-20261208/object_attn_retention_overview.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    s = json.loads(args.summary.read_text(encoding="utf-8"))
    conf = s["confirmed_subset"]
    all_s = s["all_174"]
    by_kind = s["confirmed_by_kind"]
    diag = s["diagnostics_confirmed"]

    order = [
        ("full", "Full Visual\n(Baseline)", "#64748b"),
        ("vit_rollout_sal_50", "ViT Rollout\nSaliency (no box)", "#94a3b8"),
        ("vit_rollout_obj_50", "ViT Rollout->Obj\n(27L, CV=0.0001)", "#f59e0b"),
        ("vit_rollout_obj_nonlocal_50", "ViT Rollout->Obj\n(Non-local)", "#d97706"),
        ("random_50", "Random 50%\n(Pre-Proj Mean)", "#6366f1"),
        ("vit_last4_obj_50", "ViT Last-4->Obj\n(CV=0.48)", "#0ea5e9"),
        ("obj_seat_50", "Object Seat 50%\n(Spatial Box)", "#10b981"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    x = np.arange(len(order))
    conf_accs = [conf["conditions"][k]["acc"] for k, _, _ in order]
    all_accs = [all_s["conditions"][k]["acc"] for k, _, _ in order]
    colors = [c for _, _, c in order]
    labels = [lbl for _, lbl, _ in order]

    ax1.bar(
        x, conf_accs, width=0.58, color=colors, edgecolor="#1e293b", linewidth=0.8,
        alpha=0.92, zorder=3, label=f"Confirmed-Box Subset (n={conf['n']})"
    )
    ax1.scatter(
        x, all_accs, color="#0f172a", marker="D", s=42, zorder=5,
        label=f"All Stratified SpinBench (n={all_s['n']}, w/ fallback)"
    )

    full_conf = conf["conditions"]["full"]["acc"]
    ax1.axhline(full_conf, color="#64748b", linestyle="--", linewidth=1.2, zorder=2)
    ax1.axhline(72.99, color="#8b5cf6", linestyle=":", linewidth=1.4, zorder=2, label="Prior Stage 4 DS_avg_50 (72.99%, all 174)")
    ax1.axhline(81.48, color="#dc2626", linestyle="-.", linewidth=1.2, zorder=2, label="Oracle Gold Pre-IG 50% (81.48%, n=135)")

    for i, (k, _, _) in enumerate(order):
        st = conf["conditions"][k]
        p_str = "**" if st["mcnemar_p"] < 0.01 else ("*" if st["mcnemar_p"] < 0.05 else "")
        delta_str = f"{st['delta_pp']:+.1f}pp{p_str}" if k != "full" else "ref"
        ax1.text(i, conf_accs[i] + 0.7, f"{conf_accs[i]:.1f}%\n({delta_str})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f172a")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(55, 86)
    ax1.set_ylabel("Official Greedy Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Top-50% Pre-Projector Mean Replacement on Reordered SpinBench", fontsize=11, fontweight="bold", pad=12)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.94)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    kinds = ["reference_images", "candidate_images", "text"]
    kind_titles = [
        f"Ref Images\n(n={by_kind['reference_images']['n']})",
        f"Cand Images\n(n={by_kind['candidate_images']['n']})",
        f"Text Options\n(n={by_kind['text']['n']})",
    ]
    sub_methods = [
        ("full", "Full", "#64748b"),
        ("vit_rollout_obj_50", "Rollout->Obj (27L)", "#f59e0b"),
        ("vit_last4_obj_50", "Last-4->Obj", "#0ea5e9"),
        ("obj_seat_50", "Obj Seat 50%", "#10b981"),
        ("random_50", "Random 50%", "#6366f1"),
    ]

    xk = np.arange(len(kinds))
    w = 0.155
    for m_idx, (mk, mlbl, mcol) in enumerate(sub_methods):
        vals = [by_kind[k]["conditions"][mk]["acc"] for k in kinds]
        offset = (m_idx - (len(sub_methods) - 1) / 2.0) * w
        ax2.bar(xk + offset, vals, width=w * 0.92, color=mcol, edgecolor="#1e293b", linewidth=0.6, label=mlbl, zorder=3)
        for j, v in enumerate(vals):
            ax2.text(xk[j] + offset, v + 0.9, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color="#0f172a")

    ax2.set_xticks(xk)
    ax2.set_xticklabels(kind_titles, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(30, 104)
    ax2.set_ylabel("Accuracy on Confirmed-Box Subset (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Breakdown by Question Kind (Confirmed Subset)", fontsize=11, fontweight="bold", pad=12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.94)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Qwen3.5-9B SpinBench (Option-Reorder P1): Object-Attention vs Spatial-Seat vs Random Top-50% Mean Replacement\n"
        f"Full parity={s['full_parity_vs_stage1_4']} | Mean Obj Area={diag['mean_obj_frac']*100:.1f}% | "
        f"Rollout->Obj CV={diag['rollout_obj_cv']:.4f} vs Last4->Obj CV={diag['last4_obj_cv']:.3f} | "
        f"Overlap(Last4->Obj, Seat)={diag['overlap_l4_vs_seat']*100:.1f}%",
        fontsize=10.3,
        fontweight="bold",
        y=0.99,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=180, bbox_inches="tight")
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
