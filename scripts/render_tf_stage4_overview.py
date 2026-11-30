"""Render Stages 2-4 comprehensive overview chart."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE = Path('/home/jingyue/icml2027/projects/image-token-selector/results/training-free-discovery-20261130')
S2 = json.loads((BASE / 'stage2_summary.json').read_text())
S3 = json.loads((BASE / 'stage3_summary.json').read_text())
S4 = json.loads((BASE / 'stage4_summary.json').read_text())


def get_row(summary, split, method):
    for row in summary[split]['official']['table']:
        if row['method'] == method:
            return row
    raise KeyError((split, method))


def main():
    fig = plt.figure(figsize=(17.2, 10.6), dpi=180, facecolor='white')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.30, 1.0], hspace=0.40, wspace=0.28)

    # ---------------- Panel A: Official Free-Gen Accuracy Across Splits ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    splits = [('spinbench_174', 'SpinBench\n(n=174)'), ('blink_172', 'BLINK\n(n=172)'), ('combined_346', 'Combined\n(n=346)')]
    bars_spec = [
        (S4, 'full', 'Full Baseline', '#64748b'),
        (S3, 'ab1pos_P1', 'AB1_orth_pos (S3)', '#93c5fd'),
        (S4, 'AB_gentle_prot', 'AB_gentle_prot (S4)', '#3b82f6'),
        (S4, 'M_sup_50', 'M_sup_50 (S4, 1-Pass)', '#0ea5e9'),
        (S4, 'DS_avg_sign', 'DS_avg_sign (S4)', '#14b8a6'),
        (S4, 'DS_avg_50', 'DS_avg_50 (S4)', '#10b981'),
        (S3, 'B0_full_swap_gen', 'B0_swap_gen (S3)', '#f59e0b'),
        ('ORACLE', 'ORACLE', 'Gold Pre-IG (Oracle)', '#cbd5e1'),
    ]
    x = np.arange(len(splits))
    w = 0.103
    for i, (src, mkey, mlabel, color) in enumerate(bars_spec):
        vals = []
        for skey, _ in splits:
            if src == 'ORACLE':
                vals.append(S4[skey]['official']['ref']['hist_gold_oracle_pct'])
            else:
                vals.append(get_row(src, skey, mkey)['acc_pct'])
        offset = (i - (len(bars_spec) - 1) / 2.0) * w
        hatch = '//' if src == 'ORACLE' else None
        rects = ax1.bar(
            x + offset, vals, width=w * 0.90, label=mlabel, color=color,
            edgecolor='#1e293b', linewidth=0.5, hatch=hatch,
        )
        for r, v in zip(rects, vals):
            ax1.text(
                r.get_x() + r.get_width() / 2.0, v + 0.35, f'{v:.1f}',
                ha='center', va='bottom', rotation=90, fontsize=7.2, fontweight='bold', color='#0f172a',
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in splits], fontsize=10, fontweight='bold')
    ax1.set_ylabel('Official Free-Gen Accuracy (%)', fontsize=10, fontweight='bold')
    ax1.set_ylim(60.0, 90.0)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.set_title('A. Stage 2-4 官方自由生成准确率总览 (严格换序 + 零标签泄漏)', fontsize=11.5, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', ncol=2, fontsize=7.6, frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # ---------------- Panel B: Dual-Benchmark Balance (SB delta vs BLINK delta) ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    y_lo, y_hi = -5.3, 1.9
    x_lo, x_hi = -4.8, 9.8
    ymin_frac = (0.0 - y_lo) / (y_hi - y_lo)
    ax2.axvspan(0, x_hi, ymin=ymin_frac, ymax=1.0, color='#ecfdf5', alpha=0.8, zorder=0)
    ax2.axhline(0, color='#334155', linewidth=1.0, linestyle='--')
    ax2.axvline(0, color='#334155', linewidth=1.0, linestyle='--')

    pts_spec = [
        (S4, 'DS_superpos_50', 'DS_superpos_50 (-2.87 / +0.00)', '#6366f1', (-2.4, 0.72), 'center'),
        (S4, 'M_sup_50', 'M_sup_50 (+0.57 / +0.00)', '#0284c7', (1.1, 0.68), 'left'),
        (S4, 'AB_gentle_prot', 'AB_gentle_prot (-0.57 / -0.58)', '#3b82f6', (-1.05, -0.58), 'right'),
        (S4, 'M_avg_50', 'M_avg_50 (+1.15 / -1.16)', '#64748b', (0.35, -1.35), 'right'),
        (S4, 'DS_avg_sign', 'DS_avg_sign (+4.60 / -1.74)', '#0d9488', (5.15, -1.18), 'left'),
        (S4, 'DS_blend_50', 'DS_blend_50 (+3.45 / -1.74)', '#06b6d4', (2.65, -2.02), 'right'),
        (S2, 'ab1pos_P1', 'S2 ab1pos (+4.02 / -2.33)', '#fb923c', (4.65, -2.25), 'left'),
        (S3, 'ab1pos_P1', 'S3 ab1pos (+2.30 / -2.91)', '#93c5fd', (1.65, -2.98), 'right'),
        (S3, 'B0_full_swap_gen', 'S3 B0_swap (+7.47 / -3.49)', '#f59e0b', (7.55, -2.92), 'center'),
        (S3, 'ab3pos_P1', 'S3 ab3pos (+2.87 / -4.07)', '#a855f7', (2.25, -4.22), 'right'),
        (S4, 'DS_avg_50', 'DS_avg_50 (+6.90 / -4.07)', '#10b981', (6.90, -4.78), 'center'),
    ]
    for src, mkey, lbl, col, (tx, ty), ha in pts_spec:
        sb_d = get_row(src, 'spinbench_174', mkey)['delta_full_pp']
        bl_d = get_row(src, 'blink_172', mkey)['delta_full_pp']
        cmb_d = get_row(src, 'combined_346', mkey)['delta_full_pp']
        sz = 140 if cmb_d > 0.5 else (95 if cmb_d >= 0 else 65)
        edge = '#0f172a' if cmb_d > 0 else '#475569'
        ax2.scatter([sb_d], [bl_d], s=sz, color=col, edgecolor=edge, linewidth=1.2, zorder=4)
        ax2.annotate(
            lbl, xy=(sb_d, bl_d), xytext=(tx, ty),
            fontsize=7.3, fontweight='bold', ha=ha, va='center', color='#0f172a',
            arrowprops=dict(arrowstyle='-', color='#94a3b8', lw=0.75, shrinkA=2, shrinkB=4),
            zorder=5,
        )

    ax2.text(9.35, 1.45, 'Win-Win Zone', fontsize=8.5, fontweight='bold', color='#047857', ha='right')
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xlabel('SpinBench (n=174) Delta vs Full [pp]', fontsize=9.8, fontweight='bold')
    ax2.set_ylabel('BLINK (n=172) Delta vs Full [pp]', fontsize=9.8, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.set_title('B. 双基准迁移均衡图: Merger 去混叠 vs 细节保留权衡', fontsize=11.5, fontweight='bold', pad=10)

    # ---------------- Panel C: SpinBench Mechanism & Paired Gained/Lost ----------------
    ax3 = fig.add_subplot(gs[1, :])
    sb_rows_spec = [
        (S3, 'B0_full_swap_gen', 'B0_full_swap_gen (S3, Top-2 Swap Control)'),
        (S4, 'DS_avg_50', 'DS_avg_50 (S4, Dual-Stream 50/50, Zero-Swap)'),
        (S4, 'DS_avg_sign', 'DS_avg_sign (S4, Dual-Stream s_diff>0, Zero-Swap)'),
        (S2, 'ab1pos_P1', 'AB1_orth_pos (S2, Single-Stream Orth, Zero-Swap)'),
        (S4, 'DS_blend_50', 'DS_blend_50 (S4, Full+Dual Blend, Zero-Swap)'),
        (S3, 'ab3pos_P1', 'AB3_top2_orth_pos (S3, Single-Stream, Zero-Swap)'),
        (S4, 'M_avg_50', 'M_avg_50 (S4, Merger-Level Avg Control)'),
        (S4, 'M_sup_50', 'M_sup_50 (S4, 1-Pass Post-Merger Superpos)'),
    ]
    y_c = np.arange(len(sb_rows_spec))
    gained = [get_row(src, 'spinbench_174', m)['gained_vs_full'] for src, m, _ in sb_rows_spec]
    lost = [-get_row(src, 'spinbench_174', m)['lost_vs_full'] for src, m, _ in sb_rows_spec]
    deltas = [get_row(src, 'spinbench_174', m)['delta_full_pp'] for src, m, _ in sb_rows_spec]
    pvals = [get_row(src, 'spinbench_174', m)['mcnemar_p'] for src, m, _ in sb_rows_spec]

    ax3.barh(y_c, gained, color='#10b981', height=0.60, edgecolor='#064e3b', linewidth=0.6, label='Gained (Full 错 -> 变对)')
    ax3.barh(y_c, lost, color='#ef4444', height=0.60, edgecolor='#7f1d1d', linewidth=0.6, label='Lost (Full 对 -> 变错)')
    ax3.axvline(0, color='#1e293b', linewidth=1.0)
    for yc, g, l, d, pv in zip(y_c, gained, lost, deltas, pvals):
        sig = f'  p={pv:.3f}*' if pv < 0.05 else f'  (p={pv:.2f})'
        ax3.text(g + 0.45, yc, f'+{g}  (净 {d:+.2f} pp{sig})', va='center', ha='left', fontsize=8.4, fontweight='bold', color='#065f46')
        ax3.text(l - 0.45, yc, f'{l}', va='center', ha='right', fontsize=8.4, fontweight='bold', color='#991b1b')

    ax3.set_yticks(y_c)
    ax3.set_yticklabels([lbl for _, _, lbl in sb_rows_spec], fontsize=9.0, fontweight='bold')
    ax3.invert_yaxis()
    ax3.set_xlim(-14.5, 36.0)
    ax3.set_xlabel('Paired Question Count vs Full (SpinBench n=174)', fontsize=9.8, fontweight='bold')
    ax3.grid(axis='x', linestyle='--', alpha=0.35)
    ax3.set_axisbelow(True)
    ax3.set_title('C. SpinBench (n=174) 机理验证: 零换序双流 DS_avg_50 (+6.90 pp, p=0.023*) 显著超越 Merger 层平均 (+1.15 pp)', fontsize=11.5, fontweight='bold', pad=10)
    ax3.legend(loc='lower right', fontsize=8.5, frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    fig.suptitle('Training-Free Pre-Projector De-Aliasing & Swap Verification: Stages 2-4 Synthesis (Qwen3.5-9B, n=346)', fontsize=13.5, fontweight='bold', y=0.985)
    out_path = BASE / 'stage4_final_overview.png'
    fig.savefig(out_path, dpi=180, bbox_inches='tight', pad_inches=0.25)
    print('SAVED', out_path)


if __name__ == '__main__':
    main()
