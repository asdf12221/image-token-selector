"""Render publication-grade 3-panel overview chart for Training-Free Discovery."""
import glob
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


def compute_stage1_ablation():
    rows = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(BASE / 'rows/*.json')))]
    n = len(rows)

    def get_pred(r, key):
        zf = np.asarray(r['z_full'], dtype=np.float64)
        zm = np.asarray(r['z_mean'], dtype=np.float64)
        zsf = np.asarray(r['z_swap_full'], dtype=np.float64)
        c1, c2 = r['c1'], r['c2']
        if key == 'full':
            return int(np.argmax(zf))
        if key == 'B0_swap_all':
            sv = np.array(zsf, dtype=np.float64)
            sv[c1], sv[c2] = sv[c2], sv[c1]
            return int(np.argmax(0.5 * (zf + sv)))
        if key == 'B1_superpos_50':
            zp1 = np.asarray(r['dual']['50']['pos_P1'], dtype=np.float64)
            zn1 = np.asarray(r['dual']['50']['neg_P1'], dtype=np.float64)
            return int(np.argmax(zp1 + zn1 - zm))
        return int(np.argmax(r['single'][key]))

    target_methods = [
        ('B0_swap_all', 'B0: Top-2 Swap (Full)'),
        ('AB1_orth_top50', 'AB1: Orth Top-50% (Mean Repl.)'),
        ('A2_sym_pos', 'A2: Sym s>0 (Mean Repl.)'),
        ('B1_superpos_50', 'B1: Dual-Stream Superpos'),
        ('A1_sym_top50', 'A1: Sym Top-50% (Mean Repl.)'),
        ('A4b_sym_soft_gate', 'A4b: Continuous Soft Gate'),
        ('AB2_orth_r1_strip', 'AB2: Orth Rank-1 Neg Strip'),
        ('A3_sym_r1_strip', 'A3: Sym Rank-1 Neg Strip'),
    ]
    base_ok = [r['letters'][get_pred(r, 'full')] == r['reordered_gold'] for r in rows]
    base_acc = sum(base_ok) / n * 100.0
    out = []
    for key, label in target_methods:
        if key not in ('B0_swap_all', 'B1_superpos_50') and key not in rows[0]['single']:
            continue
        ok = [r['letters'][get_pred(r, key)] == r['reordered_gold'] for r in rows]
        acc = sum(ok) / n * 100.0
        out.append((label, acc, acc - base_acc))
    return base_acc, out


def get_s2_acc(split, method):
    for row in S2[split]['official']['table']:
        if row['method'] == method:
            return row['acc_pct']
    raise KeyError((split, method))


def get_s2_row(split, method):
    for row in S2[split]['official']['table']:
        if row['method'] == method:
            return row
    raise KeyError((split, method))


def main():
    base_s1, abl = compute_stage1_ablation()

    fig = plt.figure(figsize=(16.5, 9.8), dpi=180, facecolor='white')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.30, 1.0], hspace=0.44, wspace=0.42)

    # ---------------- Panel A: Stage 2 Official Free-Gen Accuracy ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    splits = [('spinbench_174', 'SpinBench\n(n=174)'), ('blink_172', 'BLINK\n(n=172)'), ('combined_346', 'Combined\n(n=346)')]
    bars_spec = [
        ('full_P1', 'Full (P1)', '#64748b'),
        ('a2_P1', 'A2_sym_pos (P1)', '#f59e0b'),
        ('ab1_P1', 'AB1_orth_top50 (P1)', '#38bdf8'),
        ('ab1pos_P1', 'AB1_orth_pos (P1)', '#2563eb'),
        ('B0_full_swap_gen', 'B0_full_swap_gen', '#10b981'),
        ('ORACLE', 'Gold Pre-IG (Oracle)', '#94a3b8'),
    ]
    x = np.arange(len(splits))
    w = 0.13
    for i, (mkey, mlabel, color) in enumerate(bars_spec):
        vals = []
        for skey, _ in splits:
            if mkey == 'ORACLE':
                vals.append(S2[skey]['official']['ref']['hist_gold_oracle_pct'])
            else:
                vals.append(get_s2_acc(skey, mkey))
        offset = (i - (len(bars_spec) - 1) / 2.0) * w
        hatch = '//' if mkey == 'ORACLE' else None
        rects = ax1.bar(x + offset, vals, width=w * 0.92, label=mlabel, color=color, edgecolor='#1e293b', linewidth=0.5, hatch=hatch)
        for r, v in zip(rects, vals):
            ax1.text(r.get_x() + r.get_width() / 2.0, v + 0.55, f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#1e293b')

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in splits], fontsize=10, fontweight='bold')
    ax1.set_ylabel('Official Free-Gen Accuracy (%)', fontsize=10, fontweight='bold')
    ax1.set_ylim(58, 86.5)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.set_title('A. Stage 2 官方自由生成准确率对比 (Option-Reorder 换序协议)', fontsize=11.5, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', ncol=3, fontsize=8, frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # ---------------- Panel B: SpinBench Paired Gained vs Lost ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    sb_methods = [
        ('B0_full_swap_gen', 'B0_full_swap_gen'),
        ('ab1_swap_gen', 'ab1_swap_gen'),
        ('ab1pos_P1', 'ab1pos_P1 (Zero-Swap)'),
        ('a2_P1', 'a2_P1 (Zero-Swap)'),
        ('ab1_P1', 'ab1_P1 (Zero-Swap)'),
    ]
    y_pos = np.arange(len(sb_methods))
    gained = [get_s2_row('spinbench_174', m)['gained_vs_full'] for m, _ in sb_methods]
    lost = [-get_s2_row('spinbench_174', m)['lost_vs_full'] for m, _ in sb_methods]
    deltas = [get_s2_row('spinbench_174', m)['delta_full_pp'] for m, _ in sb_methods]

    ax2.barh(y_pos, gained, color='#10b981', height=0.58, edgecolor='#064e3b', linewidth=0.6, label='Gained (Full错 -> 变对)')
    ax2.barh(y_pos, lost, color='#ef4444', height=0.58, edgecolor='#7f1d1d', linewidth=0.6, label='Lost (Full对 -> 变错)')
    ax2.axvline(0, color='#1e293b', linewidth=1.0)
    for yp, g, l, d in zip(y_pos, gained, lost, deltas):
        ax2.text(g + 0.7, yp, f'+{g}  (净 {d:+.2f} pp)', va='center', ha='left', fontsize=8.5, fontweight='bold', color='#065f46')
        ax2.text(l - 0.7, yp, f'{l}', va='center', ha='right', fontsize=8.5, fontweight='bold', color='#991b1b')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in sb_methods], fontsize=9, fontweight='bold')
    ax2.invert_yaxis()
    ax2.set_ylim(len(sb_methods) - 0.1, -0.85)
    ax2.set_xlim(-24, 42)
    ax2.set_xlabel('Paired Question Count vs Full (P1)', fontsize=9.5, fontweight='bold')
    ax2.grid(axis='x', linestyle='--', alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.set_title('B. SpinBench (n=174) 相对 Full 的配对净胜题数', fontsize=11.5, fontweight='bold', pad=10)
    ax2.legend(loc='upper center', ncol=2, fontsize=8, frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # ---------------- Panel C: Stage 1 Operator Ablation ----------------
    ax3 = fig.add_subplot(gs[1, :])
    labels_c = [a[0] for a in abl]
    deltas_c = [a[2] for a in abl]
    colors_c = ['#10b981' if d > 2.5 else ('#3b82f6' if d >= 0 else '#ef4444') for d in deltas_c]
    y_c = np.arange(len(labels_c))
    ax3.barh(y_c, deltas_c, color=colors_c, height=0.62, edgecolor='#1e293b', linewidth=0.5)
    ax3.axvline(0, color='#1e293b', linewidth=1.0)
    for yc, (_, acc_v, dv) in zip(y_c, abl):
        if dv >= 0:
            ax3.text(dv + 0.25, yc, f'{dv:+.2f} pp  ({acc_v:.2f}%)', va='center', ha='left', fontsize=8.5, fontweight='bold', color='#0f172a')
        else:
            ax3.text(dv - 0.25, yc, f'{dv:+.2f} pp  ({acc_v:.2f}%)', va='center', ha='right', fontsize=8.5, fontweight='bold', color='#991b1b')

    ax3.set_yticks(y_c)
    ax3.set_yticklabels(labels_c, fontsize=9, fontweight='bold')
    ax3.invert_yaxis()
    ax3.set_xlim(-17.8, 7.6)
    ax3.set_xlabel(f'Stage 1 1st-Token Candidate Logit Delta vs Full ({base_s1:.2f}%, Combined n=346) [pp]', fontsize=9.5, fontweight='bold')
    ax3.grid(axis='x', linestyle='--', alpha=0.35)
    ax3.set_axisbelow(True)
    ax3.set_title('C. Stage 1 Pre-Projector 算子空间消融: 离散均值替换(保流形) vs 连续软门控 vs Rank-1 剥离崩溃', fontsize=11.5, fontweight='bold', pad=10)

    fig.suptitle('Training-Free Pre-Projector Denoising & Swap Verification (Qwen3.5-9B, Stratified n=346)', fontsize=13.5, fontweight='bold', y=0.985)
    out_path = BASE / 'tf_discovery_overview.png'
    fig.savefig(out_path, dpi=180, bbox_inches='tight', pad_inches=0.25)
    print('SAVED', out_path, 'base_s1=', round(base_s1, 2), 'abl=', [(x[0], round(x[1], 2), round(x[2], 2)) for x in abl])


if __name__ == '__main__':
    main()
