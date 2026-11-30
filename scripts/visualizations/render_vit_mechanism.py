"""Render ViT Rollout, ERF, Input-Patch IG, and Feature-Space PNGs + interactive HTML."""
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
OUT = REPO / 'results/vit-mechanism-viz-20261129'
FONT_PATH = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'

FONT_PROP = font_manager.FontProperties(fname=FONT_PATH)
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [FONT_PROP.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SIGNED_CMAP = LinearSegmentedColormap.from_list(
    'signed_ig', ['#1d4ed8', '#93c5fd', '#ffffff', '#fca5a5', '#dc2626']
)


def find_image_path(rel_path):
    p1 = RES / 'datasets/SpinBench' / rel_path
    if p1.is_file():
        return p1
    p2 = REPO / 'datasets/SpinBench' / rel_path
    if p2.is_file():
        return p2
    raise FileNotFoundError(f'Image not found: {rel_path}')


def decode_grid(d):
    q = np.frombuffer(base64.b64decode(d['b64']), dtype=np.uint8).reshape(d['shape'])
    if d.get('signed', False):
        return ((q.astype(np.float32) - 128.0) / 127.0) * float(d['scale'])
    return (q.astype(np.float32) / 255.0) * float(d['scale'])


def image_roles(case):
    order = case['image_order']
    kind = case['kind']
    letters = case['letters']
    gold = case['reordered_gold']
    roles = {}
    if kind == 'text':
        if len(order) == 1:
            roles[order[0]] = '输入图像'
        else:
            for slot, j in enumerate(order):
                roles[j] = f'图像 {slot + 1}'
    elif kind == 'reference_images':
        roles[order[0]] = '参考图'
        for slot, j in enumerate(order[1:]):
            ltr = letters[slot]
            star = ' [答案]' if ltr == gold else ''
            roles[j] = f'选项 {ltr}{star}'
    else:
        for slot, j in enumerate(order):
            ltr = letters[slot]
            star = ' [答案]' if ltr == gold else ''
            roles[j] = f'选项 {ltr}{star}'
    return roles


def stretch_nearest(arr, size):
    w, h = size
    gh, gw = arr.shape
    ys = np.clip((np.arange(h) * gh) // h, 0, gh - 1)
    xs = np.clip((np.arange(w) * gw) // w, 0, gw - 1)
    return arr[ys[:, None], xs[None, :]]


def overlay_cmap(img_rgb, grid, cmap, vmin, vmax, alpha=0.62):
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    stretched = stretch_nearest(grid, img_rgb.size)
    if vmax <= vmin:
        normed = np.zeros_like(stretched)
    else:
        normed = np.clip((stretched - vmin) / (vmax - vmin), 0.0, 1.0)
    rgb = cmap(normed)[..., :3]
    return np.clip((1.0 - alpha) * arr + alpha * rgb, 0.0, 1.0)


def render_seat_map(img_rgb, pre_kept_grid):
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    mask = stretch_nearest(pre_kept_grid, img_rgb.size) >= 0.5
    gray_val = np.array([0.55, 0.57, 0.60], dtype=np.float32)
    out = arr.copy()
    out[~mask] = 0.30 * arr[~mask] + 0.70 * gray_val
    h_p, w_p = pre_kept_grid.shape
    w, h = img_rgb.size
    for r in range(1, h_p):
        y = round(r * h / h_p)
        if 0 <= y < h:
            out[y, :, :] = 0.65 * out[y, :, :] + 0.35
    for c in range(1, w_p):
        x = round(c * w / w_p)
        if 0 <= x < w:
            out[:, x, :] = 0.65 * out[:, x, :] + 0.35
    return np.clip(out, 0.0, 1.0)


def draw_marker(ax, yx, patch_hw, img_size, color, marker='+', size=110):
    hp, wp = patch_hw
    w, h = img_size
    cy = (yx[0] + 0.5) * h / hp
    cx = (yx[1] + 0.5) * w / wp
    ax.scatter([cx], [cy], c=color, marker=marker, s=size, linewidths=1.8, zorder=5)


def render_case_figure(case, out_path):
    row_idx = case['row_index']
    k_img = case['key_image_index']
    im_meta = case['images'][k_img]
    roles = image_roles(case)
    pil_img = Image.open(find_image_path(im_meta['rel_path'])).convert('RGB')
    stats = case['summary_stats']

    fig = plt.figure(figsize=(19.2, 13.6), dpi=180, facecolor='white')
    outer = gridspec.GridSpec(
        4, 1, figure=fig,
        height_ratios=[0.78, 2.35, 2.55, 2.65],
        hspace=0.34, top=0.955, bottom=0.055, left=0.045, right=0.965,
    )

    # Header
    ax_h = fig.add_subplot(outer[0])
    ax_h.axis('off')
    hist = case['historical_outcomes']
    def badge(lbl, key):
        c = hist.get(key, {})
        mark = '对' if c.get('correct') else '错'
        pred = c.get('terminal_letter') or '?'
        return f'{lbl}: {pred}({mark})'
    outcomes = '  |  '.join([
        badge('原图', 'reordered_full'),
        badge('Pre-IG均值', 'reordered_pre_ig_mean'),
        badge('Post-IG均值', 'reordered_post_ig_mean'),
        badge('Pre-IG剪枝', 'reordered_pre_ig_prune'),
    ])
    t1 = f'SpinBench 题 #{row_idx} [{case["task"]}]  ·  展示关键图: {roles[k_img]}  ·  换序答案: {case["reordered_gold"]}'
    t2 = (
        f'结果: {outcomes}   ||   '
        f'ViT本地保留率均值 R[i,i]={stats["self_retention_mean"]*100:.1f}% (全局聚合={stats["global_aggregation_mean"]*100:.1f}%)  |  '
        f'正负抵消率={case["cancellation"]["cancellation_ratio"]*100:.1f}%  |  '
        f'2x2混合块={stats["mixed_block_pct"]*100:.1f}%  |  '
        f'Rollout与Patch-IG相关 r={stats["rollout_vs_patch_ig_corr"]:.2f}'
    )
    ax_h.text(0.0, 0.85, t1, fontsize=13.5, fontweight='bold', color='#0f172a', va='top')
    ax_h.text(0.0, 0.35, t2, fontsize=9.8, color='#334155', va='top')

    # Row 1: 5 columns (Whole-image ViT penetration)
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[1], wspace=0.18)
    pre_kept = decode_grid(im_meta['pre_kept_grid'])
    src_diff = decode_grid(im_meta['src_diff_grid'])
    patch_ig = decode_grid(im_meta['patch_ig_grid'])
    self_ret = decode_grid(im_meta['self_ret_grid'])

    sd_abs = max(float(np.abs(src_diff).max()), 1e-8)
    pi_abs = max(float(np.abs(patch_ig).max()), 1e-8)
    sr_max = max(float(self_ret.max()), 1e-4)

    r1_specs = [
        ('1. 原图', np.asarray(pil_img, dtype=np.float32) / 255.0, None, None, None),
        ('2. Pre-IG 座位表 (仅ViT输出槽位)\n(灰=均值替换, 不代表像素遮挡)', render_seat_map(pil_img, pre_kept), None, None, None),
        ('3. ViT Rollout 信息来源差值\n(红=更多流向选中, 蓝=流向替换)', overlay_cmap(pil_img, src_diff, SIGNED_CMAP, -sd_abs, sd_abs, 0.65), SIGNED_CMAP, -sd_abs, sd_abs),
        ('4. 端到端输入层 Patch-IG\n(穿透27层ViT的真实像素归因)', overlay_cmap(pil_img, patch_ig, SIGNED_CMAP, -pi_abs, pi_abs, 0.65), SIGNED_CMAP, -pi_abs, pi_abs),
        ('5. 本地信息保留率 R[i,i]\n(暗=强全局Hub, 亮=偏局部)', overlay_cmap(pil_img, self_ret, plt.get_cmap('viridis'), 0.0, sr_max, 0.68), plt.get_cmap('viridis'), 0.0, sr_max),
    ]
    for ci, (title, img_arr, cmap, vmin, vmax) in enumerate(r1_specs):
        ax = fig.add_subplot(gs1[ci])
        ax.imshow(img_arr)
        ax.set_title(title, fontsize=9.5, fontweight='bold', color='#1e293b', pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        if cmap is not None:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])
            cb = fig.colorbar(sm, ax=ax, fraction=0.044, pad=0.025)
            cb.ax.tick_params(labelsize=7)
            cb.formatter.set_powerlimits((-2, 2))
            cb.update_ticks()
            cb.ax.yaxis.get_offset_text().set_fontsize(7)

    # Row 2: 3 Anchor tokens x (Rollout source + Gradient ERF) = 6 columns
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[2], wspace=0.14)
    for ai, anc in enumerate(case['anchors']):
        rg = decode_grid(anc['rollout_grid'])
        eg = decode_grid(anc['erf_mag_grid'])
        rg_max = max(float(rg.max()), 1e-8)
        eg_max = max(float(eg.max()), 1e-8)

        ax_r = fig.add_subplot(gs2[2 * ai])
        ax_r.imshow(overlay_cmap(pil_img, rg, plt.get_cmap('magma'), 0.0, rg_max, 0.68))
        draw_marker(ax_r, anc['seat_yx'], im_meta['patch_hw'], pil_img.size, '#22d3ee', marker='+', size=140)
        draw_marker(ax_r, anc['rollout_peak_yx'], im_meta['patch_hw'], pil_img.size, '#4ade80', marker='D', size=45)
        ax_r.set_title(
            f'{anc["label_zh"]}\n座位({anc["seat_yx"][0]},{anc["seat_yx"][1]}) R={anc["self_retention"]*100:.1f}% · Rollout来源',
            fontsize=8.8, fontweight='bold', color='#0f172a', pad=5,
        )
        ax_r.set_xticks([])
        ax_r.set_yticks([])

        ax_e = fig.add_subplot(gs2[2 * ai + 1])
        ax_e.imshow(overlay_cmap(pil_img, eg, plt.get_cmap('inferno'), 0.0, eg_max, 0.68))
        draw_marker(ax_e, anc['seat_yx'], im_meta['patch_hw'], pil_img.size, '#22d3ee', marker='+', size=140)
        draw_marker(ax_e, anc['erf_peak_yx'], im_meta['patch_hw'], pil_img.size, '#4ade80', marker='D', size=45)
        ax_e.set_title(
            f'Pre-IG={anc["pre_ig"]:+.2f} | 梯度 ERF\n青十字=座位, 绿菱=ERF峰值({anc["erf_peak_yx"][0]},{anc["erf_peak_yx"][1]})',
            fontsize=8.8, fontweight='bold', color='#334155', pad=5,
        )
        ax_e.set_xticks([])
        ax_e.set_yticks([])

    # Row 3: 4 Feature-Space & Cancellation Charts
    gs3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[3], wspace=0.25)

    # C1: Positive/Negative Cancellation Waterfall
    ax_c1 = fig.add_subplot(gs3[0])
    canc = case['cancellation']
    ax_c1.plot(canc['x_pct'], canc['cumsum'], color='#0f172a', lw=2.0, label='排序累积 IG 和')
    ax_c1.axhline(0.0, ls=':', lw=1.0, color='#64748b')
    ax_c1.axvline(50.0, ls='--', lw=1.3, color='#dc2626', label='Top-50% 截断线')
    peak_y = max(canc['cumsum'])
    ax_c1.text(
        0.04, 0.94,
        f'正和={canc["sum_pos"]:+.1f}\n负和={canc["sum_neg"]:+.1f}\n净和={canc["net_sum"]:+.1f}\n抵消={canc["cancellation_ratio"]*100:.1f}%',
        transform=ax_c1.transAxes, va='top', fontsize=8.2,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1'),
    )
    ax_c1.set_title('1. 正负 IG 抵消瀑布曲线', fontsize=10, fontweight='bold')
    ax_c1.set_xlabel('按 Pre-IG 降序百分比 (%)', fontsize=8.5)
    ax_c1.set_ylabel('累积归因和', fontsize=8.5)
    ax_c1.grid(alpha=0.25)
    ax_c1.legend(fontsize=7.8, loc='lower left')

    # C2: 2D PCA Feature Space
    ax_c2 = fig.add_subplot(gs3[1])
    pts = case['pca_points']
    kept_pts = [p for p in pts if p['kept'] == 1]
    repl_pts = [p for p in pts if p['kept'] == 0]
    ax_c2.scatter([p['pc1'] for p in repl_pts], [p['pc2'] for p in repl_pts], s=14, alpha=0.55, c='#3b82f6', label='被替换 (拉回均值)')
    ax_c2.scatter([p['pc1'] for p in kept_pts], [p['pc2'] for p in kept_pts], s=16, alpha=0.72, c='#ef4444', label='选中保留')
    ax_c2.scatter([0.0], [0.0], c='#0f172a', marker='*', s=170, zorder=6, label='均值 μ (0,0)')
    # Draw sample arrows from replaced points toward mean
    step_arr = max(1, len(repl_pts) // 10)
    for p in repl_pts[::step_arr][:10]:
        ax_c2.annotate('', xy=(0.0, 0.0), xytext=(p['pc1'], p['pc2']),
                       arrowprops=dict(arrowstyle='->', color='#60a5fa', lw=0.8, alpha=0.55))
    ve = case['pca_var_explained']
    ax_c2.set_title(f'2. Pre-Projector 特征空间 PCA\n(PC1={ve[0]*100:.1f}%, PC2={ve[1]*100:.1f}%)', fontsize=9.8, fontweight='bold')
    ax_c2.set_xlabel('PC1', fontsize=8.5)
    ax_c2.set_ylabel('PC2', fontsize=8.5)
    ax_c2.grid(alpha=0.2)
    ax_c2.legend(fontsize=7.5, loc='best')

    # C3: Magnitude vs Directional Alignment cos theta
    ax_c3 = fig.add_subplot(gs3[2])
    ax_c3.scatter([p['delta_norm'] for p in repl_pts], [p['cos'] for p in repl_pts], s=14, alpha=0.55, c='#3b82f6', label=f'替换 (均值={stats["cos_repl_mean"]:+.2f})')
    ax_c3.scatter([p['delta_norm'] for p in kept_pts], [p['cos'] for p in kept_pts], s=16, alpha=0.72, c='#ef4444', label=f'保留 (均值={stats["cos_kept_mean"]:+.2f})')
    ax_c3.axhline(0.0, ls='--', lw=1.1, color='#0f172a')
    ax_c3.set_title('3. 偏移幅度 ||x-μ|| vs 方向对齐 cosθ', fontsize=9.8, fontweight='bold')
    ax_c3.set_xlabel('特征偏移范数 ||x - μ||', fontsize=8.5)
    ax_c3.set_ylabel('与梯度方向余弦 cosθ', fontsize=8.5)
    ax_c3.grid(alpha=0.25)
    ax_c3.legend(fontsize=7.5, loc='best')

    # C4: 2x2 Merger Block Mixing Histogram
    ax_c4 = fig.add_subplot(gs3[3])
    hist_b = stats['block_mixing_hist']
    bx = np.arange(5)
    b_colors = ['#3b82f6', '#f59e0b', '#f59e0b', '#f59e0b', '#ef4444']
    bars = ax_c4.bar(bx, hist_b, color=b_colors, width=0.62)
    for bar, val in zip(bars, hist_b):
        ax_c4.text(bar.get_x() + bar.get_width() / 2, val + max(hist_b) * 0.02, str(val), ha='center', va='bottom', fontsize=8.5)
    ax_c4.set_xticks(bx)
    ax_c4.set_xticklabels(['0/4\n全替换', '1/4\n混合', '2/4\n混合', '3/4\n混合', '4/4\n全保留'], fontsize=8.2)
    ax_c4.set_ylim(0, max(hist_b) * 1.18)
    ax_c4.set_title(f'4. 2x2 Merger 内部混合分布\n(橙色混合块占比={stats["mixed_block_pct"]*100:.1f}%)', fontsize=9.8, fontweight='bold')
    ax_c4.set_ylabel('2x2 块数量', fontsize=8.5)
    ax_c4.grid(axis='y', alpha=0.25)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_overview(cases_list, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8), dpi=180, facecolor='white')
    labels = [f'#{c["row_index"]}\n{"(反例)" if c["row_index"] == 1291 else ""}' for c in cases_list]
    x = np.arange(len(cases_list))

    local_ret = [c['summary_stats']['self_retention_mean'] * 100 for c in cases_list]
    global_agg = [c['summary_stats']['global_aggregation_mean'] * 100 for c in cases_list]
    cancel_pct = [c['cancellation']['cancellation_ratio'] * 100 for c in cases_list]
    mixed_pct = [c['summary_stats']['mixed_block_pct'] * 100 for c in cases_list]
    cos_kept = [c['summary_stats']['cos_kept_mean'] for c in cases_list]
    cos_repl = [c['summary_stats']['cos_repl_mean'] for c in cases_list]

    # 1. Local retention vs Global aggregation
    axes[0].bar(x, local_ret, width=0.55, color='#3b82f6', label='本地保留 R[i,i]')
    axes[0].bar(x, global_agg, bottom=local_ret, width=0.55, color='#a855f7', alpha=0.85, label='全局聚合 1-R[i,i]')
    for xi, ga in zip(x, global_agg):
        axes[0].text(xi, 55, f'全局\n{ga:.1f}%', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    axes[0].set_title('1. ViT 输出信息来源分解 (%)', fontsize=10.5, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=8, loc='lower right')

    # 2. Cancellation ratio
    b2 = axes[1].bar(x, cancel_pct, width=0.55, color='#0f766e')
    for bar, v in zip(b2, cancel_pct):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=8.5)
    axes[1].set_title('2. 正负 Pre-IG 抵消率 (%)', fontsize=10.5, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].grid(axis='y', alpha=0.25)

    # 3. 2x2 Mixed blocks %
    b3 = axes[2].bar(x, mixed_pct, width=0.55, color='#f59e0b')
    for bar, v in zip(b3, mixed_pct):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=8.5)
    axes[2].set_title('3. 2x2 Merger 混合块占比 (%)', fontsize=10.5, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylim(0, 105)
    axes[2].grid(axis='y', alpha=0.25)

    # 4. Direction cosine alignment
    w = 0.35
    axes[3].bar(x - w / 2, cos_kept, w, color='#ef4444', label='选中保留 (正对齐)')
    axes[3].bar(x + w / 2, cos_repl, w, color='#3b82f6', label='均值替换 (负对齐)')
    axes[3].axhline(0.0, ls=':', lw=1.1, color='#0f172a')
    axes[3].set_title('4. 梯度方向余弦均值 cosθ', fontsize=10.5, fontweight='bold')
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, fontsize=8.5)
    axes[3].grid(axis='y', alpha=0.25)
    axes[3].legend(fontsize=8)

    fig.suptitle('ViT 机制总览：全局信息聚合、正负特征抵消与 2x2 混合拆解', fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_thumbnail_b64(rel_path, max_w=320, quality=80):
    img = Image.open(find_image_path(rel_path)).convert('RGB')
    w, h = img.size
    if w > max_w:
        nh = max(1, round(h * max_w / w))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('ascii'), img.size[0], img.size[1]


def build_html(data, out_path):
    bundle = {}
    for rk, case in data.items():
        roles = image_roles(case)
        imgs_b = []
        for im in case['images']:
            b64, tw, th = make_thumbnail_b64(im['rel_path'])
            imgs_b.append({
                'image_index': im['image_index'],
                'role': roles[im['image_index']],
                'thumb_b64': b64,
                'thumb_w': tw,
                'thumb_h': th,
                'patch_hw': im['patch_hw'],
                'group_hw': im['group_hw'],
                'pre_ig_grid': im['pre_ig_grid'],
                'pre_kept_grid': im['pre_kept_grid'],
                'patch_ig_grid': im['patch_ig_grid'],
                'self_ret_grid': im['self_ret_grid'],
                'src_diff_grid': im['src_diff_grid'],
                'rollout_matrix': im['rollout_matrix'],
            })
        bundle[rk] = {
            'row_index': case['row_index'],
            'task': case['task'],
            'reordered_gold': case['reordered_gold'],
            'image_order': case['image_order'],
            'key_image_index': case['key_image_index'],
            'reordered_prompt': case['reordered_prompt'],
            'historical_outcomes': case['historical_outcomes'],
            'summary_stats': case['summary_stats'],
            'cancellation': case['cancellation'],
            'pca_var_explained': case['pca_var_explained'],
            'pca_points': case['pca_points'],
            'anchors': case['anchors'],
            'vocab_probe': case['vocab_probe'],
            'images': imgs_b,
        }

    bundle_json = json.dumps(bundle, ensure_ascii=False)
    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ViT 信息来源追踪与特征空间机制浏览器</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 md:p-6">
<div class="max-w-7xl mx-auto space-y-4">
  <header class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div>
      <h1 class="text-lg font-semibold">穿透 ViT 追溯原图来源 &amp; 特征空间抵消机制浏览器</h1>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">点击左侧任意 token 座位，右侧即时显示该 token 经过 27 层 ViT 聚合的真实原图信息来源</p>
    </div>
    <div id="case-tabs" class="flex flex-wrap gap-1.5"></div>
  </header>

  <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">
    <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
      <div id="prompt-box" class="max-w-4xl leading-relaxed"></div>
      <div id="stats-badge" class="font-mono px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)]"></div>
    </div>
    <div class="flex flex-wrap items-center gap-3 pt-2 border-t border-[var(--border)] text-xs">
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">图像:</span>
        <div id="img-tabs" class="flex flex-wrap gap-1"></div>
      </div>
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">左侧视图:</span>
        <div id="left-modes" class="flex flex-wrap gap-1"></div>
      </div>
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">锚点快跳 (关键图):</span>
        <div id="anchor-btns" class="flex flex-wrap gap-1"></div>
      </div>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">透明度</span>
        <input id="alpha-slider" type="range" min="0" max="100" value="65" class="w-20 accent-[var(--primary)]" />
        <span id="alpha-val" class="font-mono w-8">65%</span>
      </label>
    </div>
  </section>

  <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <div class="flex items-center justify-between text-xs">
        <span class="font-semibold">左图: Token 座位选择器 (点击任意格子)</span>
        <span id="left-info" class="font-mono text-[var(--muted-foreground)]"></span>
      </div>
      <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
        <canvas id="left-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
      </div>
    </section>

    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <div class="flex items-center justify-between text-xs">
        <span id="right-title" class="font-semibold">右图: 选中 Token 的真实 ViT Rollout 信息来源</span>
        <div class="flex items-center gap-2">
          <button id="toggle-erf" class="px-2 py-0.5 rounded border border-[var(--border)] text-xs">切换 Rollout / 锚点ERF</button>
        </div>
      </div>
      <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
        <canvas id="right-canvas" class="max-w-full rounded"></canvas>
      </div>
    </section>
  </div>

  <div id="token-readout" class="text-xs font-mono bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2">
    点击左侧图像任意位置，即可追踪该 token 穿过多层 ViT 的真实信息来源及在 PCA 特征空间中的位置。
  </div>

  <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1.5">
      <h2 class="text-xs font-semibold">Pre-Projector 2D PCA (黄圈=当前选中 token, 黑星=均值μ)</h2>
      <canvas id="pca-canvas" width="380" height="230" class="w-full"></canvas>
    </section>
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1.5">
      <h2 class="text-xs font-semibold">正负 Pre-IG 抵消瀑布曲线 (虚线=50%截断)</h2>
      <canvas id="cancel-canvas" width="380" height="230" class="w-full"></canvas>
    </section>
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <h2 class="text-xs font-semibold">2×2 Merger 混合块分布 &amp; 词表投影对比 (关键图)</h2>
      <canvas id="mix-canvas" width="380" height="145" class="w-full"></canvas>
      <div id="vocab-box" class="text-xs font-mono space-y-1 pt-1 border-t border-[var(--border)]"></div>
    </section>
  </div>
</div>

<script>
const DATA = __BUNDLE_JSON__;
const CASE_IDS = ['1830', '2530', '297', '2419', '1291'];
const LEFT_MODES = [
  ['seat', '座位表'],
  ['pre_ig', 'Pre-IG'],
  ['src_diff', 'Rollout差值'],
  ['patch_ig', '输入层Patch-IG'],
  ['self_ret', '本地保留R[i,i]'],
];

let state = {
  caseId: '1830',
  imgPos: 0,
  leftMode: 'seat',
  alpha: 0.65,
  selYX: [0, 0],
  activeAnchor: null,
  showERF: false,
};

let cache = {};
let loadedImg = null;

function cssVar(name, fb) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fb;
}

function decodeGrid(d) {
  const bin = atob(d.b64);
  const out = new Float32Array(bin.length);
  const s = d.scale;
  if (d.signed) {
    for (let i = 0; i < bin.length; i++) out[i] = ((bin.charCodeAt(i) - 128) / 127.0) * s;
  } else {
    for (let i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) / 255.0) * s;
  }
  return { data: out, h: d.shape[0], w: d.shape[1] };
}

function decodeRollout(rm) {
  const bin = atob(rm.b64);
  const [gh, gw] = rm.grid_hw;
  const n = gh * gw;
  const mat = new Float32Array(n * n);
  for (let r = 0; r < n; r++) {
    const rmax = rm.row_max[r];
    const base = r * n;
    for (let c = 0; c < n; c++) mat[base + c] = (bin.charCodeAt(base + c) / 255.0) * rmax;
  }
  return { mat, h: gh, w: gw, pooled: rm.pooled_2x2 };
}

function getDecoded(im) {
  const key = state.caseId + ':' + im.image_index;
  if (!cache[key]) {
    cache[key] = {
      seat: decodeGrid(im.pre_kept_grid),
      pre_ig: decodeGrid(im.pre_ig_grid),
      patch_ig: decodeGrid(im.patch_ig_grid),
      self_ret: decodeGrid(im.self_ret_grid),
      src_diff: decodeGrid(im.src_diff_grid),
      rollout: decodeRollout(im.rollout_matrix),
    };
  }
  return cache[key];
}

function curCase() { return DATA[state.caseId]; }
function curImgMeta() {
  const c = curCase();
  return c.images[c.image_order[state.imgPos] ?? 0];
}

function magma(t) {
  const stops = [[0,0,4],[59,15,112],[140,41,129],[222,73,104],[254,159,109],[252,253,191]];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
  return [0,1,2].map(k => Math.round(stops[i][k] + f * (stops[i+1][k] - stops[i][k])));
}

function viridis(t) {
  const stops = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
  return [0,1,2].map(k => Math.round(stops[i][k] + f * (stops[i+1][k] - stops[i][k])));
}

function diverging(t) {
  t = Math.max(-1, Math.min(1, t));
  if (t >= 0) return [245, Math.round(245*(1-0.85*t)), Math.round(245*(1-0.85*t))];
  const u = -t;
  return [Math.round(245*(1-0.85*u)), Math.round(245*(1-0.55*u)), 245];
}

function renderControls() {
  const ct = document.getElementById('case-tabs'); ct.innerHTML = '';
  CASE_IDS.forEach(id => {
    const b = document.createElement('button');
    b.className = 'px-2.5 py-1 rounded text-xs font-medium border ' + (id === state.caseId ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--card)] border-[var(--border)]');
    b.textContent = '#' + id + (id === '1291' ? ' (反例)' : '');
    b.onclick = () => {
      state.caseId = id;
      const c = DATA[id];
      state.imgPos = Math.max(0, c.image_order.indexOf(c.key_image_index));
      state.activeAnchor = c.anchors[1]; // start on Global Hub anchor!
      state.selYX = [...state.activeAnchor.seat_yx];
      state.showERF = false;
      loadAll();
    };
    ct.appendChild(b);
  });

  const c = curCase();
  const it = document.getElementById('img-tabs'); it.innerHTML = '';
  c.image_order.forEach((origJ, pos) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (pos === state.imgPos ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = c.images[origJ].role + (origJ === c.key_image_index ? ' *' : '');
    b.onclick = () => { state.imgPos = pos; state.activeAnchor = null; state.selYX = [0, 0]; loadAll(); };
    it.appendChild(b);
  });

  const lm = document.getElementById('left-modes'); lm.innerHTML = '';
  LEFT_MODES.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (k === state.leftMode ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.leftMode = k; renderControls(); drawCanvases(); };
    lm.appendChild(b);
  });

  const ab = document.getElementById('anchor-btns'); ab.innerHTML = '';
  c.anchors.forEach(anc => {
    const b = document.createElement('button');
    const on = state.activeAnchor && state.activeAnchor.key === anc.key;
    b.className = 'px-2 py-1 rounded text-xs border ' + (on ? 'bg-amber-500 text-slate-950 border-transparent font-medium' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = anc.key === 'top_pos' ? '最强正IG' : (anc.key === 'global_kept' ? '最全局Hub' : '最强负IG');
    b.onclick = () => {
      state.imgPos = Math.max(0, c.image_order.indexOf(c.key_image_index));
      state.activeAnchor = anc;
      state.selYX = [...anc.seat_yx];
      loadAll();
    };
    ab.appendChild(b);
  });

  document.getElementById('prompt-box').textContent = '题目: ' + c.reordered_prompt.replace(/\\n/g, ' ');
  document.getElementById('stats-badge').textContent =
    `R[i,i]=${(c.summary_stats.self_retention_mean*100).toFixed(1)}% | 抵消=${(c.cancellation.cancellation_ratio*100).toFixed(1)}% | 2×2混合=${(c.summary_stats.mixed_block_pct*100).toFixed(1)}%`;
}

function drawCrosshair(ctx, yx, hw, W, H) {
  const [hp, wp] = hw;
  const cx = (yx[1] + 0.5) * W / wp, cy = (yx[0] + 0.5) * H / hp;
  ctx.save();
  ctx.strokeStyle = '#22d3ee';
  ctx.lineWidth = 2;
  ctx.strokeRect(yx[1] * W / wp, yx[0] * H / hp, W / wp, H / hp);
  ctx.beginPath();
  ctx.moveTo(cx - 8, cy); ctx.lineTo(cx + 8, cy);
  ctx.moveTo(cx, cy - 8); ctx.lineTo(cx, cy + 8);
  ctx.stroke();
  ctx.restore();
}

function drawCanvases() {
  if (!loadedImg) return;
  const im = curImgMeta();
  const dec = getDecoded(im);
  const scale = Math.min(480 / loadedImg.width, 320 / loadedImg.height);
  const W = Math.max(120, Math.round(loadedImg.width * scale));
  const H = Math.max(120, Math.round(loadedImg.height * scale));
  const a = state.alpha;

  // Left canvas
  const lc = document.getElementById('left-canvas');
  lc.width = W; lc.height = H;
  const lctx = lc.getContext('2d');
  lctx.drawImage(loadedImg, 0, 0, W, H);
  const lImgData = lctx.getImageData(0, 0, W, H);
  const lpx = lImgData.data;

  if (state.leftMode === 'seat') {
    const g = dec.seat;
    for (let y = 0; y < H; y++) {
      const gy = Math.min(g.h - 1, Math.floor(y * g.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(g.w - 1, Math.floor(x * g.w / W));
        if (g.data[gy * g.w + gx] < 0.5) {
          const p = (y * W + x) * 4;
          lpx[p] = Math.round((1-a)*lpx[p] + a*140);
          lpx[p+1] = Math.round((1-a)*lpx[p+1] + a*145);
          lpx[p+2] = Math.round((1-a)*lpx[p+2] + a*152);
        }
      }
    }
    document.getElementById('left-info').textContent = `细网格 ${im.patch_hw[0]}×${im.patch_hw[1]} (灰=替换)`;
  } else {
    const g = dec[state.leftMode];
    const signed = state.leftMode !== 'self_ret';
    let vmax = 1e-8;
    for (let i = 0; i < g.data.length; i++) vmax = Math.max(vmax, signed ? Math.abs(g.data[i]) : g.data[i]);
    for (let y = 0; y < H; y++) {
      const gy = Math.min(g.h - 1, Math.floor(y * g.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(g.w - 1, Math.floor(x * g.w / W));
        const val = g.data[gy * g.w + gx];
        const rgb = signed ? diverging(val / vmax) : viridis(val / vmax);
        const p = (y * W + x) * 4;
        lpx[p] = Math.round((1-a)*lpx[p] + a*rgb[0]);
        lpx[p+1] = Math.round((1-a)*lpx[p+1] + a*rgb[1]);
        lpx[p+2] = Math.round((1-a)*lpx[p+2] + a*rgb[2]);
      }
    }
    document.getElementById('left-info').textContent = (signed ? '±' : 'max=') + vmax.toExponential(2);
  }
  lctx.putImageData(lImgData, 0, 0);
  drawCrosshair(lctx, state.selYX, im.patch_hw, W, H);

  // Right canvas (True ViT Rollout Source OR Anchor ERF)
  const rc = document.getElementById('right-canvas');
  rc.width = W; rc.height = H;
  const rctx = rc.getContext('2d');
  rctx.drawImage(loadedImg, 0, 0, W, H);
  const rImgData = rctx.getImageData(0, 0, W, H);
  const rpx = rImgData.data;

  const useERF = state.showERF && state.activeAnchor && im.image_index === curCase().key_image_index;
  let srcArr, sh, sw, srcLabel;
  if (useERF) {
    const eg = decodeGrid(state.activeAnchor.erf_mag_grid);
    srcArr = eg.data; sh = eg.h; sw = eg.w;
    srcLabel = `右图: 锚点 [${state.activeAnchor.label_zh}] 精确梯度 ERF (穿透27层ViT)`;
  } else {
    const rm = dec.rollout;
    const ry = rm.pooled ? Math.min(rm.h - 1, Math.floor(state.selYX[0] / 2)) : Math.min(rm.h - 1, state.selYX[0]);
    const rx = rm.pooled ? Math.min(rm.w - 1, Math.floor(state.selYX[1] / 2)) : Math.min(rm.w - 1, state.selYX[1]);
    const rIdx = ry * rm.w + rx;
    srcArr = rm.mat.subarray(rIdx * (rm.h * rm.w), (rIdx + 1) * (rm.h * rm.w));
    sh = rm.h; sw = rm.w;
    srcLabel = `右图: 座位(${state.selYX[0]},${state.selYX[1]}) 的真实 ViT Rollout 来源` + (rm.pooled ? ' (2×2组级)' : '');
  }
  document.getElementById('right-title').textContent = srcLabel;

  let rmax = 1e-8;
  for (let i = 0; i < srcArr.length; i++) rmax = Math.max(rmax, srcArr[i]);
  for (let y = 0; y < H; y++) {
    const gy = Math.min(sh - 1, Math.floor(y * sh / H));
    for (let x = 0; x < W; x++) {
      const gx = Math.min(sw - 1, Math.floor(x * sw / W));
      const rgb = magma(srcArr[gy * sw + gx] / rmax);
      const p = (y * W + x) * 4;
      rpx[p] = Math.round((1-a)*rpx[p] + a*rgb[0]);
      rpx[p+1] = Math.round((1-a)*rpx[p+1] + a*rgb[1]);
      rpx[p+2] = Math.round((1-a)*rpx[p+2] + a*rgb[2]);
    }
  }
  rctx.putImageData(rImgData, 0, 0);
  drawCrosshair(rctx, state.selYX, im.patch_hw, W, H);

  // Update readout
  const [hp, wp] = im.patch_hw;
  const idx = state.selYX[0] * wp + state.selYX[1];
  const igVal = dec.pre_ig.data[idx], pigVal = dec.patch_ig.data[idx], srVal = dec.self_ret.data[idx];
  const keptStr = dec.seat.data[idx] >= 0.5 ? '保留(Top50%)' : '被替换(均值)';
  document.getElementById('token-readout').textContent =
    `选中座位 (${state.selYX[0]}, ${state.selYX[1]}) | 状态: ${keptStr} | Pre-IG: ${igVal>=0?'+':''}${igVal.toFixed(3)} | ` +
    `输入层 Patch-IG: ${pigVal>=0?'+':''}${pigVal.toFixed(3)} | 本地保留 R[i,i]: ${(srVal*100).toFixed(1)}% (全图聚合=${((1-srVal)*100).toFixed(1)}%)`;
}

function drawBottomCharts() {
  const c = curCase();
  const muted = cssVar('--muted-foreground', '#94a3b8');
  const border = cssVar('--border', '#334155');
  const fg = cssVar('--foreground', '#e2e8f0');

  // 1. PCA canvas
  const pc = document.getElementById('pca-canvas');
  const pctx = pc.getContext('2d');
  const PW = pc.width, PH = pc.height;
  pctx.clearRect(0, 0, PW, PH);
  const pts = c.pca_points;
  let xMin=0, xMax=0, yMin=0, yMax=0;
  pts.forEach(p => { xMin=Math.min(xMin,p.pc1); xMax=Math.max(xMax,p.pc1); yMin=Math.min(yMin,p.pc2); yMax=Math.max(yMax,p.pc2); });
  const pad = 24;
  const sx = v => pad + (v - xMin) / Math.max(1e-6, xMax - xMin) * (PW - 2*pad);
  const sy = v => PH - pad - (v - yMin) / Math.max(1e-6, yMax - yMin) * (PH - 2*pad);
  pctx.strokeStyle = border; pctx.lineWidth = 1;
  pctx.beginPath(); pctx.moveTo(sx(0), pad); pctx.lineTo(sx(0), PH-pad); pctx.moveTo(pad, sy(0)); pctx.lineTo(PW-pad, sy(0)); pctx.stroke();

  let hl = null;
  pts.forEach(p => {
    pctx.fillStyle = p.kept ? 'rgba(239,68,68,0.72)' : 'rgba(59,130,246,0.58)';
    pctx.beginPath(); pctx.arc(sx(p.pc1), sy(p.pc2), 3, 0, Math.PI*2); pctx.fill();
    if (p.yx[0] === state.selYX[0] && p.yx[1] === state.selYX[1]) hl = p;
  });
  pctx.fillStyle = fg; pctx.font = '14px sans-serif'; pctx.fillText('★', sx(0)-7, sy(0)+5);
  if (hl && curImgMeta().image_index === c.key_image_index) {
    pctx.strokeStyle = '#facc15'; pctx.lineWidth = 2.2;
    pctx.beginPath(); pctx.arc(sx(hl.pc1), sy(hl.pc2), 6.5, 0, Math.PI*2); pctx.stroke();
  }

  // 2. Cancellation canvas
  const cc = document.getElementById('cancel-canvas');
  const cctx = cc.getContext('2d');
  const CW = cc.width, CH = cc.height;
  cctx.clearRect(0, 0, CW, CH);
  const cs = c.cancellation.cumsum, xs = c.cancellation.x_pct;
  let cyMin = Math.min(0, ...cs), cyMax = Math.max(0, ...cs);
  const cpad = {l:40, r:14, t:16, b:24};
  const cxp = pct => cpad.l + pct / 100 * (CW - cpad.l - cpad.r);
  const cyp = v => CH - cpad.b - (v - cyMin) / Math.max(1e-6, cyMax - cyMin) * (CH - cpad.t - cpad.b);
  cctx.strokeStyle = border; cctx.beginPath(); cctx.moveTo(cpad.l, cyp(0)); cctx.lineTo(CW-cpad.r, cyp(0)); cctx.stroke();
  cctx.save(); cctx.setLineDash([4,4]); cctx.strokeStyle = '#ef4444';
  cctx.beginPath(); cctx.moveTo(cxp(50), cpad.t); cctx.lineTo(cxp(50), CH-cpad.b); cctx.stroke(); cctx.restore();
  cctx.strokeStyle = fg; cctx.lineWidth = 2; cctx.beginPath();
  xs.forEach((xv, i) => { if (i===0) cctx.moveTo(cxp(xv), cyp(cs[i])); else cctx.lineTo(cxp(xv), cyp(cs[i])); });
  cctx.stroke();
  cctx.fillStyle = muted; cctx.font = '10px monospace';
  cctx.fillText(`S+=${c.cancellation.sum_pos.toFixed(1)} | 净和=${c.cancellation.net_sum.toFixed(1)} | 抵消=${(c.cancellation.cancellation_ratio*100).toFixed(1)}%`, cpad.l, 12);

  // 3. 2x2 mixing canvas & vocab
  const mc = document.getElementById('mix-canvas');
  const mctx = mc.getContext('2d');
  const MW = mc.width, MH = mc.height;
  mctx.clearRect(0, 0, MW, MH);
  const hist = c.summary_stats.block_mixing_hist;
  const hmax = Math.max(1, ...hist);
  const cols = ['#3b82f6','#f59e0b','#f59e0b','#f59e0b','#ef4444'];
  const lbls = ['0/4','1/4','2/4','3/4','4/4'];
  hist.forEach((v, i) => {
    const bw = (MW - 40) / 5 * 0.65;
    const bx = 25 + i * ((MW - 40) / 5);
    const bh = (v / hmax) * (MH - 38);
    mctx.fillStyle = cols[i];
    mctx.fillRect(bx, MH - 22 - bh, bw, bh);
    mctx.fillStyle = fg; mctx.font = '10px monospace';
    mctx.fillText(String(v), bx + bw/4, MH - 25 - bh);
    mctx.fillStyle = muted;
    mctx.fillText(lbls[i], bx + bw/5, MH - 7);
  });

  const vp = c.vocab_probe;
  const fmt = list => list.map(x => `${x.token}(${x.logit})`).join(', ');
  document.getElementById('vocab-box').innerHTML =
    `<div><span class="text-rose-400">最高IG组</span> L2Δ=${vp.top_ig_group.l2_shift}: 原=[${fmt(vp.top_ig_group.full_top_tokens.slice(0,3))}]</div>` +
    `<div><span class="text-blue-400">最低IG组</span> L2Δ=${vp.bot_ig_group.l2_shift}: 原=[${fmt(vp.bot_ig_group.full_top_tokens.slice(0,3))}] → 换=[${fmt(vp.bot_ig_group.mean_top_tokens.slice(0,3))}]</div>`;
}

function loadAll() {
  renderControls();
  drawBottomCharts();
  const im = curImgMeta();
  const img = new Image();
  img.onload = () => { loadedImg = img; drawCanvases(); };
  img.src = 'data:image/jpeg;base64,' + im.thumb_b64;
}

document.getElementById('left-canvas').onclick = (e) => {
  const rect = e.target.getBoundingClientRect();
  const im = curImgMeta();
  const [hp, wp] = im.patch_hw;
  const gx = Math.min(wp - 1, Math.max(0, Math.floor((e.clientX - rect.left) / rect.width * wp)));
  const gy = Math.min(hp - 1, Math.max(0, Math.floor((e.clientY - rect.top) / rect.height * hp)));
  state.selYX = [gy, gx];
  state.activeAnchor = null;
  state.showERF = false;
  renderControls();
  drawCanvases();
  drawBottomCharts();
};
document.getElementById('alpha-slider').oninput = (e) => {
  state.alpha = parseInt(e.target.value, 10) / 100.0;
  document.getElementById('alpha-val').textContent = e.target.value + '%';
  drawCanvases();
};
document.getElementById('toggle-erf').onclick = () => {
  if (!state.activeAnchor) {
    state.activeAnchor = curCase().anchors[1];
    state.imgPos = Math.max(0, curCase().image_order.indexOf(curCase().key_image_index));
    state.selYX = [...state.activeAnchor.seat_yx];
  }
  state.showERF = !state.showERF;
  loadAll();
};

window.addEventListener('themechange', drawBottomCharts);
state.activeAnchor = curCase().anchors[1];
state.selYX = [...state.activeAnchor.seat_yx];
loadAll();
</script>
</body>
</html>
"""
    out_path.write_text(html_template.replace('__BUNDLE_JSON__', bundle_json), encoding='utf-8')


def main():
    data = json.loads((OUT / 'vit_mechanism_data.json').read_text())
    cases_list = [data[str(k)] for k in [1830, 2530, 297, 2419, 1291]]
    for c in cases_list:
        out_p = OUT / f'vit_case_{c["row_index"]:04d}.png'
        print(f'Rendering {out_p}...', flush=True)
        render_case_figure(c, out_p)
    print('Rendering vit_overview.png...', flush=True)
    render_overview(cases_list, OUT / 'vit_overview.png')
    print('Building vit_mechanism_explorer.html...', flush=True)
    build_html(data, OUT / 'vit_mechanism_explorer.html')
    print('Done!', flush=True)


if __name__ == '__main__':
    main()
