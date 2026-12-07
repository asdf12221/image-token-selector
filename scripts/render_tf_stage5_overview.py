"""Render Stage 5 Cross-Dataset & 4-Benchmark Synthesis Chart."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_TF = Path('/home/jingyue/icml2027/projects/image-token-selector/results/training-free-discovery-20261130')
BASE_S5 = Path('/home/jingyue/icml2027/projects/image-token-selector/results/training-free-cross-datasets-20261130')

S3 = json.loads((BASE_TF / 'stage3_summary.json').read_text())
S4 = json.loads((BASE_TF / 'stage4_summary.json').read_text())
S5 = json.loads((BASE_S5 / 'stage5_summary.json').read_text())


def get_row(summary, split, metric, method):
    for r in summary[split][metric]['table']:
        if r['method'] == method:
            return r
    raise KeyError((split, metric, method))


def main():
    fig = plt.figure(figsize=(17.0, 9.6), dpi=180, facecolor='white')
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.42)

    # ---------------- Panel A: Stage 5 CV-Bench & EmbSpatial-Bench Official (Echo) Accuracy ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    splits = [('cv_bench_256', 'CV-Bench (n=256)'), ('embspatial_256', 'EmbSpatial-Bench (n=256)'), ('combined_512', 'Combined (n=512)')]
    bars = [
        ('full', 'Full Baseline', '#64748b'),
        ('ab1pos', 'ab1pos (Single Orth)', '#93c5fd'),
        ('DS_avg_50', 'DS_avg_50 (50/50 Split)', '#10b981'),
        ('DS_avg_sign', 'DS_avg_sign (Sign Split)', '#14b8a6'),
        ('DS_block_sign', 'DS_block_sign (Block-Selective)', '#2563eb'),
        ('DS_blend_50', 'DS_blend_50 (Full+Dual)', '#06b6d4'),
        ('M_sup_50', 'M_sup_50 (1-Pass Superpos)', '#0ea5e9'),
        ('B0_full_swap_gen', 'B0_full_swap_gen (Swap)', '#f59e0b'),
    ]
    x = np.arange(len(splits))
    w = 0.102
    for i, (mkey, mlbl, col) in enumerate(bars):
        vals = [get_row(S5, sk, 'echo', mkey)['acc_pct'] for sk, _ in splits]
        off = (i - (len(bars) - 1) / 2.0) * w
        rects = ax1.bar(x + off, vals, width=w * 0.90, label=mlbl, color=col, edgecolor='#1e293b', linewidth=0.5)
        for r, v in zip(rects, vals):
            ax1.text(
                r.get_x() + r.get_width() / 2.0, v + 0.25, f'{v:.1f}',
                ha='center', va='bottom', rotation=90, fontsize=7.6, fontweight='bold', color='#0f172a',
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in splits], fontsize=10.5, fontweight='bold')
    ax1.set_ylabel('Official Echo Accuracy (%)', fontsize=10.5, fontweight='bold')
    ax1.set_ylim(71.5, 92.5)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.set_title('A. Stage 5 跨数据集官方准确率 (CV-Bench & EmbSpatial-Bench, 严格换序, n=512)', fontsize=12, fontweight='bold', pad=10)
    ax1.legend(loc='upper right', ncol=4, fontsize=8.0, frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # ---------------- Panel B: 4-Benchmark Delta Matrix (SpinBench, BLINK, CV-Bench, EmbSpatial) ----------------
    ax2 = fig.add_subplot(gs[1, 0])
    methods_m = [
        ('B0_full_swap_gen', 'B0_full_swap_gen (Top-2 换序)'),
        ('DS_blend_50', 'DS_blend_50 (全图+双流混合)'),
        ('M_sup_50', 'M_sup_50 (单次 Merger 叠加)'),
        ('DS_block_sign', 'DS_block_sign (块内冲突选择拆分)'),
        ('DS_avg_sign', 'DS_avg_sign (全局 s_diff>0 双流)'),
        ('DS_avg_50', 'DS_avg_50 (全局 50/50 双流)'),
        ('ab1pos', 'ab1pos (单流正交裁减)'),
    ]
    benches = [
        ('SpinBench (174)\nflip=38.5%', 'sb'),
        ('BLINK (172)\nflip=40.7%', 'bl'),
        ('CV-Bench (256)\nflip=9.0%', 'cv'),
        ('EmbSpatial (256)\nflip=10.5%', 'emb'),
    ]

    mat = np.full((len(methods_m), len(benches)), np.nan)
    txt_mat = [['—' for _ in benches] for _ in methods_m]

    for r_idx, (mk, _) in enumerate(methods_m):
        for c_idx, (_, bk) in enumerate(benches):
            val = None
            if bk == 'sb':
                if mk == 'B0_full_swap_gen':
                    val = get_row(S3, 'spinbench_174', 'official', 'B0_full_swap_gen')['delta_full_pp']
                elif mk == 'ab1pos':
                    val = get_row(S3, 'spinbench_174', 'official', 'ab1pos_P1')['delta_full_pp']
                elif mk != 'DS_block_sign':
                    val = get_row(S4, 'spinbench_174', 'official', mk)['delta_full_pp']
            elif bk == 'bl':
                if mk == 'B0_full_swap_gen':
                    val = get_row(S3, 'blink_172', 'official', 'B0_full_swap_gen')['delta_full_pp']
                elif mk == 'ab1pos':
                    val = get_row(S3, 'blink_172', 'official', 'ab1pos_P1')['delta_full_pp']
                elif mk != 'DS_block_sign':
                    val = get_row(S4, 'blink_172', 'official', mk)['delta_full_pp']
            elif bk == 'cv':
                val = get_row(S5, 'cv_bench_256', 'echo', mk)['delta_full_pp']
            elif bk == 'emb':
                val = get_row(S5, 'embspatial_256', 'echo', mk)['delta_full_pp']

            if val is not None:
                mat[r_idx, c_idx] = val
                txt_mat[r_idx][c_idx] = f'{val:+.2f} pp'

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad('#f1f5f9')
    ax2.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-5.5, vmax=7.5, aspect='auto')

    for i in range(len(methods_m)):
        for j in range(len(benches)):
            v = mat[i, j]
            col = '#0f172a' if np.isnan(v) or abs(v) < 5.0 else 'white'
            ax2.text(j, i, txt_mat[i][j], ha='center', va='center', fontsize=9.5, fontweight='bold', color=col)

    ax2.set_xticks(np.arange(len(benches)))
    ax2.set_xticklabels([b[0] for b in benches], fontsize=10, fontweight='bold')
    ax2.set_yticks(np.arange(len(methods_m)))
    ax2.set_yticklabels([m[1] for m in methods_m], fontsize=9.5, fontweight='bold')
    ax2.set_xticks(np.arange(-0.5, len(benches), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(methods_m), 1), minor=True)
    ax2.grid(which='minor', color='white', linestyle='-', linewidth=2)
    ax2.tick_params(which='minor', bottom=False, left=False)
    ax2.set_title('B. 四大基准横向迁移矩阵 (相对 Full 官方基线变化 Delta pp; 高选项翻转率任务 vs 低翻转单图空间任务)', fontsize=11.8, fontweight='bold', pad=10)

    fig.suptitle('Training-Free Cross-Dataset Evaluation: CV-Bench & EmbSpatial-Bench + 4-Benchmark Synthesis (Qwen3.5-9B, Total n=858)', fontsize=13.2, fontweight='bold', y=0.985)
    out_p = BASE_S5 / 'stage5_cross_datasets.png'
    fig.savefig(out_p, dpi=180, bbox_inches='tight', pad_inches=0.25)
    print('SAVED', out_p)


if __name__ == '__main__':
    main()
