"""Render static PNG figures and interactive HTML explorer from extracted_cases.json."""
import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
OUT = REPO / 'results/interpretability-case-viz-20261129'
FONT_PATH = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'

FONT_PROP = font_manager.FontProperties(fname=FONT_PATH)
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [FONT_PROP.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SIGNED_CMAP = LinearSegmentedColormap.from_list(
    'signed_ig', ['#1d4ed8', '#93c5fd', '#ffffff', '#fca5a5', '#dc2626']
)
DIFF_CMAP = LinearSegmentedColormap.from_list(
    'attn_diff', ['#2563eb', '#bfdbfe', '#f8fafc', '#fecaca', '#dc2626']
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
    """Stretch 2D array to PIL (width, height) using nearest-neighbor."""
    w, h = size
    gh, gw = arr.shape
    ys = np.clip((np.arange(h) * gh) // h, 0, gh - 1)
    xs = np.clip((np.arange(w) * gw) // w, 0, gw - 1)
    return arr[ys[:, None], xs[None, :]]


def overlay_cmap(img_rgb, grid, cmap, vmin, vmax, alpha=0.6):
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    stretched = stretch_nearest(grid, img_rgb.size)
    if vmax <= vmin:
        normed = np.zeros_like(stretched)
    else:
        normed = np.clip((stretched - vmin) / (vmax - vmin), 0.0, 1.0)
    rgba = cmap(normed)
    rgb = rgba[..., :3]
    blended = (1.0 - alpha) * arr + alpha * rgb
    return np.clip(blended, 0.0, 1.0)


def render_selected_tokens(img_rgb, pre_kept_grid):
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    mask = stretch_nearest(pre_kept_grid, img_rgb.size) >= 0.5
    gray_val = np.array([0.55, 0.57, 0.60], dtype=np.float32)
    out = arr.copy()
    out[~mask] = 0.30 * arr[~mask] + 0.70 * gray_val
    # Draw thin patch grid lines
    h_p, w_p = pre_kept_grid.shape
    w, h = img_rgb.size
    for r in range(1, h_p):
        y = round(r * h / h_p)
        if 0 <= y < h:
            out[y, :, :] = 0.65 * out[y, :, :] + 0.35 * np.array([1.0, 1.0, 1.0])
    for c in range(1, w_p):
        x = round(c * w / w_p)
        if 0 <= x < w:
            out[:, x, :] = 0.65 * out[:, x, :] + 0.35 * np.array([1.0, 1.0, 1.0])
    return np.clip(out, 0.0, 1.0)


def key_image_index(case):
    # Image with largest total attention mass across layers under pre_ig_mean
    routing = case['attention_routing']['pre_ig_mean']
    n_imgs = len(case['images'])
    totals = [sum(r['image_mass'][j] for r in routing) for j in range(n_imgs)]
    return int(np.argmax(totals))


def short_text(s, limit=130):
    s = ' '.join(s.replace('<image>', '[图]').split())
    return s if len(s) <= limit else s[:limit - 3] + '...'


def render_case_figure(case, out_path):
    row_idx = case['row_index']
    order = case['image_order']
    n_imgs = len(order)
    roles = image_roles(case)
    layers = case['full_attn_layers']
    k_img = key_image_index(case)

    fig_h = 6.8 + 2.25 * n_imgs
    fig = plt.figure(figsize=(18.2, fig_h), dpi=180, facecolor='white')
    outer = gridspec.GridSpec(
        4, 1, figure=fig,
        height_ratios=[0.78, 2.25 * n_imgs, 2.55, 2.45],
        hspace=0.30, top=0.96, bottom=0.07, left=0.052, right=0.945,
    )

    # Header
    ax_hdr = fig.add_subplot(outer[0])
    ax_hdr.axis('off')
    hist = case['historical_outcomes']
    def badge(name, key):
        c = hist[key]
        mark = '对' if c['correct'] else '错'
        pred = c['terminal_letter'] or '?'
        return f'{name}: {pred}({mark})'
    score_line = '   |   '.join([
        badge('原图推理', 'reordered_full'),
        badge('Pre-IG 均值替换', 'reordered_pre_ig_mean'),
        badge('Post-IG 均值替换', 'reordered_post_ig_mean'),
        badge('Pre-IG 真剪枝', 'reordered_pre_ig_prune'),
    ])
    title_str = f'SpinBench 题 #{row_idx}  [{case["task"]}]    换序正确答案: {case["reordered_gold"]} (原序答案: {case["gold_original"]})'
    ax_hdr.text(0.0, 0.85, title_str, fontsize=13.5, fontweight='bold', color='#0f172a', va='top')
    ax_hdr.text(0.0, 0.44, f'换序题目: {short_text(case["reordered_prompt"], 145)}', fontsize=9.5, color='#334155', va='top')
    ax_hdr.text(0.0, 0.08, score_line, fontsize=10.5, fontweight='bold', color='#1e293b', va='top')

    # Section A: One row per image x 6 columns
    gs_a = gridspec.GridSpecFromSubplotSpec(n_imgs, 6, subplot_spec=outer[1], wspace=0.10, hspace=0.22)
    col_titles = [
        '1. 原图',
        '2. Pre-IG 重要性 (红+ / 蓝-)',
        '3. 选中的 token\n(灰色=被均值替换, 特征层面示意)',
        '4. 原图推理注意力 (L3-31均值)',
        '5. 替换后推理注意力 (同色标)',
        '6. 注意力变化 (替换后-原图)\n(绿框=保留比例≥50%)',
    ]

    for r_i, orig_j in enumerate(order):
        im_meta = case['images'][orig_j]
        pil_img = Image.open(find_image_path(im_meta['rel_path'])).convert('RGB')
        w_img, h_img = pil_img.size

        pre_ig = decode_grid(im_meta['pre_ig_grid'])
        pre_kept = decode_grid(im_meta['pre_kept_grid'])
        kf_grid = decode_grid(im_meta['kept_frac_grid'])
        att_full = decode_grid(im_meta['attn_full_grid'])
        att_mean = decode_grid(im_meta['attn_mean_grid'])
        att_diff = att_mean - att_full

        ig_abs = max(float(np.abs(pre_ig).max()), 1e-8)
        att_vmax = max(float(att_full.max()), float(att_mean.max()), 1e-8)
        diff_abs = max(float(np.abs(att_diff).max()), 1e-8)

        panels = [
            (np.asarray(pil_img, dtype=np.float32) / 255.0, None, None, None),
            (overlay_cmap(pil_img, pre_ig, SIGNED_CMAP, -ig_abs, ig_abs, alpha=0.55), SIGNED_CMAP, -ig_abs, ig_abs),
            (render_selected_tokens(pil_img, pre_kept), None, None, None),
            (overlay_cmap(pil_img, att_full, plt.get_cmap('magma'), 0.0, att_vmax, alpha=0.62), plt.get_cmap('magma'), 0.0, att_vmax),
            (overlay_cmap(pil_img, att_mean, plt.get_cmap('magma'), 0.0, att_vmax, alpha=0.62), plt.get_cmap('magma'), 0.0, att_vmax),
            (overlay_cmap(pil_img, att_diff, DIFF_CMAP, -diff_abs, diff_abs, alpha=0.65), DIFF_CMAP, -diff_abs, diff_abs),
        ]

        for c_i, (img_arr, cmap, vmin, vmax) in enumerate(panels):
            ax = fig.add_subplot(gs_a[r_i, c_i])
            ax.imshow(img_arr)
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i == 5:
                gh, gw = kf_grid.shape
                xs = (np.arange(gw) + 0.5) * (w_img / gw)
                ys = (np.arange(gh) + 0.5) * (h_img / gh)
                ax.contour(xs, ys, kf_grid, levels=[0.49], colors=['#10b981'], linewidths=1.2)
            if c_i == 0:
                ax.set_ylabel(roles[orig_j], fontsize=10, fontweight='bold', color='#0f172a', rotation=90, labelpad=6)
            if r_i == 0:
                ax.set_title(col_titles[c_i], fontsize=9.5, fontweight='bold', color='#1e293b', pad=6)
            if cmap is not None and r_i == n_imgs - 1:
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
                sm.set_array([])
                cbar = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.025)
                cbar.ax.tick_params(labelsize=7)
                cbar.formatter.set_powerlimits((-2, 2))
                cbar.update_ticks()
                cbar.ax.yaxis.get_offset_text().set_fontsize(7)

    # Section B: Per-layer strip for key image
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 8, subplot_spec=outer[2], wspace=0.06, hspace=0.14)
    k_meta = case['images'][k_img]
    k_pil = Image.open(find_image_path(k_meta['rel_path'])).convert('RGB')
    for l_pos, l_idx in enumerate(layers):
        g_full = decode_grid(k_meta['attn_full_layers'][l_pos])
        g_mean = decode_grid(k_meta['attn_mean_layers'][l_pos])
        vmax_l = max(float(g_full.max()), float(g_mean.max()), 1e-8)
        for row_t, (g_arr, row_label) in enumerate([(g_full, '原图推理'), (g_mean, '替换后推理')]):
            ax = fig.add_subplot(gs_b[row_t, l_pos])
            ax.imshow(overlay_cmap(k_pil, g_arr, plt.get_cmap('magma'), 0.0, vmax_l, alpha=0.65))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_t == 0:
                title_prefix = f'关键图 ({roles[k_img]}) · ' if l_pos == 0 else ''
                ax.set_title(f'{title_prefix}Layer {l_idx}', fontsize=9, fontweight='bold', color='#1e293b', pad=4)
            if l_pos == 0:
                ax.set_ylabel(row_label, fontsize=9.5, fontweight='bold', color='#0f172a')

    # Section C: Three bottom charts
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[3], wspace=0.25)
    r_full = case['attention_routing']['full']
    r_mean = case['attention_routing']['pre_ig_mean']
    x_layers = [r['layer'] for r in r_full]

    # C1: kept_share vs layer
    ax1 = fig.add_subplot(gs_c[0])
    ax1.plot(x_layers, [r['kept_share'] * 100 for r in r_full], marker='o', lw=2, color='#2563eb', label='原图推理')
    ax1.plot(x_layers, [r['kept_share'] * 100 for r in r_mean], marker='s', lw=2, color='#dc2626', label='替换后推理')
    ax1.axhline(case['chance_share'] * 100, ls='--', lw=1.2, color='#64748b', label=f'随机基线 ({case["chance_share"]*100:.1f}%)')
    ax1.set_title('选中 token 所占视觉注意力比例 (%)', fontsize=10, fontweight='bold')
    ax1.set_xlabel('Full-Attention 层号', fontsize=9)
    ax1.set_ylabel('kept_share (%)', fontsize=9)
    ax1.set_xticks(x_layers)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc='best')

    # C2: visual_mass vs layer
    ax2 = fig.add_subplot(gs_c[1])
    ax2.plot(x_layers, [r['visual_mass'] * 100 for r in r_full], marker='o', lw=2, color='#2563eb', label='原图推理')
    ax2.plot(x_layers, [r['visual_mass'] * 100 for r in r_mean], marker='s', lw=2, color='#dc2626', label='替换后推理')
    ax2.set_title('末位查询对全部视觉 token 的总注意力 (%)', fontsize=10, fontweight='bold')
    ax2.set_xlabel('Full-Attention 层号', fontsize=9)
    ax2.set_ylabel('visual_mass (%)', fontsize=9)
    ax2.set_xticks(x_layers)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc='best')

    # C3: 32-layer Logit Lens margin
    ax3 = fig.add_subplot(gs_c[2])
    lens = case['logit_lens']
    ls_layers = [r['layer'] for r in lens['reordered_full']]
    styles = [
        ('reordered_full', '原图', '#2563eb', '-', 1.8),
        ('reordered_pre_ig_mean', 'Pre-IG 均值', '#dc2626', '-', 2.3),
        ('reordered_post_ig_mean', 'Post-IG 均值', '#f59e0b', '--', 1.6),
        ('reordered_pre_ig_prune', 'Pre-IG 真剪枝', '#10b981', '-.', 1.6),
    ]
    for key, label, col, ls, lw in styles:
        ax3.plot(ls_layers, [r['margin'] for r in lens[key]], color=col, ls=ls, lw=lw, label=label)
    ax3.axhline(0.0, ls=':', lw=1.2, color='#0f172a')
    for fl in x_layers:
        ax3.axvline(fl, ls=':', lw=0.7, color='#cbd5e1')
    ax3.set_title('32层 Logit Lens 决策 Margin (gold - foil)', fontsize=10, fontweight='bold')
    ax3.set_xlabel('Decoder 层号 (0..31)', fontsize=9)
    ax3.set_ylabel('Δ logit', fontsize=9)
    ax3.grid(alpha=0.2)
    ax3.legend(fontsize=8, loc='best')

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_overview(cases_list, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180, facecolor='white')
    labels = [
        f'#{c["row_index"]}\n{"(反例)" if c["row_index"] == 1291 else ""}'
        for c in cases_list
    ]
    x = np.arange(len(cases_list))
    w = 0.35

    kept_full = [np.mean([r['kept_share'] for r in c['attention_routing']['full']]) * 100 for c in cases_list]
    kept_mean = [np.mean([r['kept_share'] for r in c['attention_routing']['pre_ig_mean']]) * 100 for c in cases_list]
    vis_full = [np.mean([r['visual_mass'] for r in c['attention_routing']['full']]) * 100 for c in cases_list]
    vis_mean = [np.mean([r['visual_mass'] for r in c['attention_routing']['pre_ig_mean']]) * 100 for c in cases_list]
    m_full = [c['logit_lens']['reordered_full'][-1]['margin'] for c in cases_list]
    m_mean = [c['logit_lens']['reordered_pre_ig_mean'][-1]['margin'] for c in cases_list]

    # 1. kept_share
    axes[0].bar(x - w/2, kept_full, w, label='原图推理', color='#3b82f6')
    axes[0].bar(x + w/2, kept_mean, w, label='Pre-IG 替换后', color='#ef4444')
    axes[0].axhline(50.0, ls='--', color='#64748b', lw=1.2, label='~50% 随机基线')
    axes[0].set_title('1. 选中 token 所占视觉注意力均值 (%)', fontsize=11, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel('kept_share (%)')
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # 2. visual_mass
    axes[1].bar(x - w/2, vis_full, w, label='原图推理', color='#3b82f6')
    axes[1].bar(x + w/2, vis_mean, w, label='Pre-IG 替换后', color='#ef4444')
    axes[1].set_title('2. 末位查询的视觉总注意力均值 (%)', fontsize=11, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel('visual_mass (%)')
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(fontsize=8.5)

    # 3. final margin
    axes[2].bar(x - w/2, m_full, w, label='原图推理', color='#3b82f6')
    axes[2].bar(x + w/2, m_mean, w, label='Pre-IG 替换后', color='#ef4444')
    axes[2].axhline(0.0, ls=':', color='#0f172a', lw=1.2)
    axes[2].set_title('3. 末层 (L31) 决策 Margin 对比', fontsize=11, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=9)
    axes[2].set_ylabel('Δ logit (gold - best foil)')
    axes[2].grid(axis='y', alpha=0.25)
    axes[2].legend(fontsize=8.5)

    fig.suptitle('5 个 SpinBench 样本机制总览：选中 token 注意力路由与决策 Margin 变化', fontsize=13, fontweight='bold', y=0.98)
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


def build_html(extracted, out_path):
    bundle = {}
    for row_key, case in extracted.items():
        roles = image_roles(case)
        imgs_out = []
        for im in case['images']:
            b64, tw, th = make_thumbnail_b64(im['rel_path'], max_w=320, quality=80)
            imgs_out.append({
                'image_index': im['image_index'],
                'role': roles[im['image_index']],
                'thumb_b64': b64,
                'thumb_w': tw,
                'thumb_h': th,
                'patch_hw': im['patch_hw'],
                'group_hw': im['group_hw'],
                'pre_ig_grid': im['pre_ig_grid'],
                'pre_kept_grid': im['pre_kept_grid'],
                'kept_frac_grid': im['kept_frac_grid'],
                'attn_full_grid': im['attn_full_grid'],
                'attn_mean_grid': im['attn_mean_grid'],
                'attn_full_layers': im['attn_full_layers'],
                'attn_mean_layers': im['attn_mean_layers'],
            })
        bundle[row_key] = {
            'row_index': case['row_index'],
            'task': case['task'],
            'kind': case['kind'],
            'gold_original': case['gold_original'],
            'reordered_gold': case['reordered_gold'],
            'letters': case['letters'],
            'image_order': case['image_order'],
            'chance_share': case['chance_share'],
            'full_attn_layers': case['full_attn_layers'],
            'reordered_prompt': case['reordered_prompt'],
            'historical_outcomes': case['historical_outcomes'],
            'attention_routing': case['attention_routing'],
            'logit_lens': case['logit_lens'],
            'images': imgs_out,
        }

    bundle_json = json.dumps(bundle, ensure_ascii=False)
    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Image Token Selector · 注意力与重要性交互浏览器</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 md:p-6">
<div class="max-w-7xl mx-auto space-y-4">
  <header class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div>
      <h1 class="text-lg font-semibold">一步 Pre-IG Token 选择 · 重要性与注意力分布交互浏览器</h1>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">Qwen3.5-9B 换序评测 · 末位生成查询 (answer token) 在 8 个 Full-Attention 层的注意力路由</p>
    </div>
    <div id="case-tabs" class="flex flex-wrap gap-1.5"></div>
  </header>

  <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div id="prompt-box" class="text-xs text-[var(--foreground)] leading-relaxed max-w-4xl"></div>
      <div id="gold-badge" class="text-xs font-mono px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)]"></div>
    </div>
    <div class="flex flex-wrap items-center gap-3 pt-2 border-t border-[var(--border)] text-xs">
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">图像:</span>
        <div id="img-tabs" class="flex flex-wrap gap-1"></div>
      </div>
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">层:</span>
        <select id="layer-sel" class="bg-[var(--background)] border border-[var(--border)] rounded px-2 py-1 text-xs"></select>
      </div>
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">叠加层:</span>
        <div id="mode-tabs" class="flex flex-wrap gap-1"></div>
      </div>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">透明度</span>
        <input id="alpha-slider" type="range" min="0" max="100" value="60" class="w-20 accent-[var(--primary)]" />
        <span id="alpha-val" class="font-mono tabular-nums w-8">60%</span>
      </label>
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input id="sync-scale" type="checkbox" checked class="accent-[var(--primary)]" />
        <span>同色标 (原图/替换后)</span>
      </label>
    </div>
  </section>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
    <section class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">
      <div class="flex items-center justify-between text-xs">
        <span id="canvas-title" class="font-medium"></span>
        <span id="scale-info" class="font-mono text-[var(--muted-foreground)]"></span>
      </div>
      <div class="relative flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
        <canvas id="main-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
      </div>
      <div id="hover-readout" class="text-xs font-mono bg-[var(--background)] border border-[var(--border)] rounded px-3 py-2 text-[var(--foreground)]">
        将鼠标悬停在图像上查看每个 2×2 token 单元的 Pre-IG 均值、保留比例与注意力变化…
      </div>
      <p class="text-xs text-[var(--muted-foreground)]">注：“选中 token”视图中灰色遮罩仅用于示意特征层面被同图均值替换的区域（实际干预在 projector 前隐状态完成，不删减序列）。</p>
    </section>

    <aside class="lg:col-span-5 space-y-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
        <h2 class="text-xs font-semibold">历史生成结果与 L31 Margin 对照</h2>
        <div id="scorecard" class="grid grid-cols-2 gap-2 text-xs"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1.5">
        <h2 class="text-xs font-semibold">选中 token 所占视觉注意力比例 (kept_share)</h2>
        <canvas id="chart-kept" width="440" height="170" class="w-full"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1.5">
        <h2 class="text-xs font-semibold">末位查询对全部视觉 token 的总注意力 (visual_mass)</h2>
        <canvas id="chart-vis" width="440" height="170" class="w-full"></canvas>
      </div>
    </aside>
  </div>
</div>

<script>
const DATA = __BUNDLE_JSON__;
const CASE_IDS = ['1830', '2530', '297', '2419', '1291'];
const MODES = [
  ['ig', '重要性'],
  ['kept', '选中token'],
  ['attn_full', '原图注意力'],
  ['attn_mean', '替换后注意力'],
  ['attn_diff', '差值 (Δ)'],
];

let state = {
  caseId: '1830',
  imgPos: 0,
  layerIdx: -1, // -1 = average
  mode: 'attn_mean',
  alpha: 0.60,
  syncScale: true,
};

let decodedCache = {};
let loadedImg = null;

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function decodeGrid(d) {
  const bin = atob(d.b64);
  const n = bin.length;
  const out = new Float32Array(n);
  const scale = d.scale;
  if (d.signed) {
    for (let i = 0; i < n; i++) out[i] = ((bin.charCodeAt(i) - 128) / 127.0) * scale;
  } else {
    for (let i = 0; i < n; i++) out[i] = (bin.charCodeAt(i) / 255.0) * scale;
  }
  return { data: out, h: d.shape[0], w: d.shape[1] };
}

function getDecoded(im) {
  const key = state.caseId + ':' + im.image_index;
  if (!decodedCache[key]) {
    decodedCache[key] = {
      ig: decodeGrid(im.pre_ig_grid),
      kept: decodeGrid(im.pre_kept_grid),
      kf: decodeGrid(im.kept_frac_grid),
      fullAvg: decodeGrid(im.attn_full_grid),
      meanAvg: decodeGrid(im.attn_mean_grid),
      fullLayers: im.attn_full_layers.map(decodeGrid),
      meanLayers: im.attn_mean_layers.map(decodeGrid),
    };
  }
  return decodedCache[key];
}

function magmaColor(t) {
  const stops = [
    [0, 0, 4], [59, 15, 112], [140, 41, 129],
    [222, 73, 104], [254, 159, 109], [252, 253, 191]
  ];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(Math.floor(t), stops.length - 2);
  const f = t - i;
  return [
    Math.round(stops[i][0] + f * (stops[i+1][0] - stops[i][0])),
    Math.round(stops[i][1] + f * (stops[i+1][1] - stops[i][1])),
    Math.round(stops[i][2] + f * (stops[i+1][2] - stops[i][2])),
  ];
}

function divergingColor(t) {
  // t in [-1, 1] -> blue (-1), white (0), red (+1)
  t = Math.max(-1, Math.min(1, t));
  if (t >= 0) {
    return [245, Math.round(245 * (1 - 0.85 * t)), Math.round(245 * (1 - 0.85 * t))];
  } else {
    const u = -t;
    return [Math.round(245 * (1 - 0.85 * u)), Math.round(245 * (1 - 0.55 * u)), 245];
  }
}

function currentCase() { return DATA[state.caseId]; }
function currentImageMeta() {
  const c = currentCase();
  const origIdx = c.image_order[state.imgPos] ?? 0;
  return c.images[origIdx];
}

function renderTabs() {
  const ct = document.getElementById('case-tabs');
  ct.innerHTML = '';
  CASE_IDS.forEach(id => {
    const btn = document.createElement('button');
    const active = id === state.caseId;
    btn.className = 'px-2.5 py-1 rounded text-xs font-medium border ' +
      (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent'
              : 'bg-[var(--card)] text-[var(--foreground)] border-[var(--border)]');
    btn.textContent = '#' + id + (id === '1291' ? ' (反例)' : '');
    btn.onclick = () => { state.caseId = id; state.imgPos = 0; loadAndDrawAll(); };
    ct.appendChild(btn);
  });

  const c = currentCase();
  const it = document.getElementById('img-tabs');
  it.innerHTML = '';
  c.image_order.forEach((origJ, pos) => {
    const btn = document.createElement('button');
    const active = pos === state.imgPos;
    btn.className = 'px-2 py-1 rounded text-xs border ' +
      (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent'
              : 'bg-[var(--background)] text-[var(--foreground)] border-[var(--border)]');
    btn.textContent = c.images[origJ].role;
    btn.onclick = () => { state.imgPos = pos; loadAndDrawAll(); };
    it.appendChild(btn);
  });

  const mt = document.getElementById('mode-tabs');
  mt.innerHTML = '';
  MODES.forEach(([k, lbl]) => {
    const btn = document.createElement('button');
    const active = k === state.mode;
    btn.className = 'px-2 py-1 rounded text-xs border ' +
      (active ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent'
              : 'bg-[var(--background)] text-[var(--foreground)] border-[var(--border)]');
    btn.textContent = lbl;
    btn.onclick = () => { state.mode = k; renderTabs(); drawMainCanvas(); };
    mt.appendChild(btn);
  });
}

function renderLayerSelect() {
  const sel = document.getElementById('layer-sel');
  const c = currentCase();
  sel.innerHTML = '<option value="-1">平均 (L3..L31)</option>';
  c.full_attn_layers.forEach((l, idx) => {
    const opt = document.createElement('option');
    opt.value = String(idx);
    opt.textContent = 'Layer ' + l;
    sel.appendChild(opt);
  });
  sel.value = String(state.layerIdx);
}

function renderScorecard() {
  const c = currentCase();
  document.getElementById('prompt-box').textContent = '题目: ' + c.reordered_prompt.replace(/\\n/g, ' ');
  document.getElementById('gold-badge').textContent = '换序答案: ' + c.reordered_gold + ' (原: ' + c.gold_original + ')';

  const items = [
    ['原图推理', 'reordered_full'],
    ['Pre-IG 均值替换', 'reordered_pre_ig_mean'],
    ['Post-IG 均值替换', 'reordered_post_ig_mean'],
    ['Pre-IG 真剪枝', 'reordered_pre_ig_prune'],
  ];
  const sc = document.getElementById('scorecard');
  sc.innerHTML = '';
  items.forEach(([label, key]) => {
    const h = c.historical_outcomes[key];
    const lensLast = c.logit_lens[key][c.logit_lens[key].length - 1];
    const ok = h.correct;
    const div = document.createElement('div');
    div.className = 'p-2 rounded border border-[var(--border)] bg-[var(--background)] flex items-center justify-between';
    div.innerHTML = '<div><div class="font-medium">' + label + '</div>' +
      '<div class="text-[var(--muted-foreground)] font-mono">L31 margin: ' +
      (lensLast.margin >= 0 ? '+' : '') + lensLast.margin.toFixed(2) + '</div></div>' +
      '<span class="font-mono font-semibold ' + (ok ? 'text-emerald-500' : 'text-rose-500') + '">' +
      (h.terminal_letter || '?') + (ok ? ' ✓' : ' ✗') + '</span>';
    sc.appendChild(div);
  });
}

function getActiveAttnPair(dec) {
  if (state.layerIdx < 0) return [dec.fullAvg, dec.meanAvg];
  return [dec.fullLayers[state.layerIdx], dec.meanLayers[state.layerIdx]];
}

function drawMainCanvas() {
  if (!loadedImg) return;
  const im = currentImageMeta();
  const dec = getDecoded(im);
  const canvas = document.getElementById('main-canvas');
  const scale = Math.min(540 / loadedImg.width, 360 / loadedImg.height);
  const W = Math.max(120, Math.round(loadedImg.width * scale));
  const H = Math.max(120, Math.round(loadedImg.height * scale));
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(loadedImg, 0, 0, W, H);

  const [gFull, gMean] = getActiveAttnPair(dec);
  const imgData = ctx.getImageData(0, 0, W, H);
  const px = imgData.data;
  const a = state.alpha;

  let scaleText = '';
  if (state.mode === 'ig') {
    const g = dec.ig;
    let absmax = 1e-8;
    for (let i = 0; i < g.data.length; i++) absmax = Math.max(absmax, Math.abs(g.data[i]));
    scaleText = '±' + absmax.toExponential(2);
    for (let y = 0; y < H; y++) {
      const gy = Math.min(g.h - 1, Math.floor(y * g.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(g.w - 1, Math.floor(x * g.w / W));
        const rgb = divergingColor(g.data[gy * g.w + gx] / absmax);
        const p = (y * W + x) * 4;
        px[p] = Math.round((1 - a) * px[p] + a * rgb[0]);
        px[p+1] = Math.round((1 - a) * px[p+1] + a * rgb[1]);
        px[p+2] = Math.round((1 - a) * px[p+2] + a * rgb[2]);
      }
    }
    ctx.putImageData(imgData, 0, 0);
  } else if (state.mode === 'kept') {
    const g = dec.kept;
    scaleText = '灰色=被均值替换 (50%)';
    for (let y = 0; y < H; y++) {
      const gy = Math.min(g.h - 1, Math.floor(y * g.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(g.w - 1, Math.floor(x * g.w / W));
        if (g.data[gy * g.w + gx] < 0.5) {
          const p = (y * W + x) * 4;
          const ga = Math.max(0.3, Math.min(0.9, a + 0.1));
          px[p] = Math.round((1 - ga) * px[p] + ga * 140);
          px[p+1] = Math.round((1 - ga) * px[p+1] + ga * 145);
          px[p+2] = Math.round((1 - ga) * px[p+2] + ga * 152);
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  } else if (state.mode === 'attn_full' || state.mode === 'attn_mean') {
    const g = state.mode === 'attn_full' ? gFull : gMean;
    let vmax = 1e-8;
    if (state.syncScale) {
      for (let i = 0; i < gFull.data.length; i++) vmax = Math.max(vmax, gFull.data[i], gMean.data[i]);
    } else {
      for (let i = 0; i < g.data.length; i++) vmax = Math.max(vmax, g.data[i]);
    }
    scaleText = 'max=' + vmax.toExponential(2) + (state.syncScale ? ' (同色标)' : '');
    for (let y = 0; y < H; y++) {
      const gy = Math.min(g.h - 1, Math.floor(y * g.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(g.w - 1, Math.floor(x * g.w / W));
        const rgb = magmaColor(g.data[gy * g.w + gx] / vmax);
        const p = (y * W + x) * 4;
        px[p] = Math.round((1 - a) * px[p] + a * rgb[0]);
        px[p+1] = Math.round((1 - a) * px[p+1] + a * rgb[1]);
        px[p+2] = Math.round((1 - a) * px[p+2] + a * rgb[2]);
      }
    }
    ctx.putImageData(imgData, 0, 0);
  } else if (state.mode === 'attn_diff') {
    let absmax = 1e-8;
    for (let i = 0; i < gFull.data.length; i++) absmax = Math.max(absmax, Math.abs(gMean.data[i] - gFull.data[i]));
    scaleText = '±' + absmax.toExponential(2) + ' (绿框: kept≥0.5)';
    for (let y = 0; y < H; y++) {
      const gy = Math.min(gFull.h - 1, Math.floor(y * gFull.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(gFull.w - 1, Math.floor(x * gFull.w / W));
        const dval = gMean.data[gy * gFull.w + gx] - gFull.data[gy * gFull.w + gx];
        const rgb = divergingColor(dval / absmax);
        const p = (y * W + x) * 4;
        px[p] = Math.round((1 - a) * px[p] + a * rgb[0]);
        px[p+1] = Math.round((1 - a) * px[p+1] + a * rgb[1]);
        px[p+2] = Math.round((1 - a) * px[p+2] + a * rgb[2]);
      }
    }
    ctx.putImageData(imgData, 0, 0);
    // Draw kept_frac >= 0.5 borders
    const kf = dec.kf;
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 1.5;
    for (let gy = 0; gy < kf.h; gy++) {
      for (let gx = 0; gx < kf.w; gx++) {
        if (kf.data[gy * kf.w + gx] >= 0.49) {
          const x0 = gx * W / kf.w, x1 = (gx + 1) * W / kf.w;
          const y0 = gy * H / kf.h, y1 = (gy + 1) * H / kf.h;
          if (gy === 0 || kf.data[(gy - 1) * kf.w + gx] < 0.49) { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y0); ctx.stroke(); }
          if (gy === kf.h - 1 || kf.data[(gy + 1) * kf.w + gx] < 0.49) { ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke(); }
          if (gx === 0 || kf.data[gy * kf.w + gx - 1] < 0.49) { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.stroke(); }
          if (gx === kf.w - 1 || kf.data[gy * kf.w + gx + 1] < 0.49) { ctx.beginPath(); ctx.moveTo(x1, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
        }
      }
    }
  }

  document.getElementById('canvas-title').textContent = im.role + ' · 网格 ' + im.group_hw[0] + '×' + im.group_hw[1] + ' (细网格 ' + im.patch_hw[0] + '×' + im.patch_hw[1] + ')';
  document.getElementById('scale-info').textContent = scaleText;
}

function drawLineChart(canvasId, seriesList, ySuffix, chanceVal) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const fg = cssVar('--foreground', '#e2e8f0');
  const muted = cssVar('--muted-foreground', '#94a3b8');
  const border = cssVar('--border', '#334155');
  const c1 = cssVar('--chart-1', '#3b82f6');
  const c2 = cssVar('--chart-2', '#ef4444');
  const colors = [c1, c2];

  const pad = { l: 42, r: 16, t: 18, b: 26 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  let allY = [];
  seriesList.forEach(s => s.ys.forEach(v => allY.push(v)));
  if (chanceVal !== null) allY.push(chanceVal);
  let yMin = Math.min(...allY), yMax = Math.max(...allY);
  const span = Math.max(yMax - yMin, 1e-4);
  yMin = Math.max(0, yMin - 0.12 * span);
  yMax = yMax + 0.12 * span;

  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.font = '10px monospace';
  ctx.fillStyle = muted;
  for (let k = 0; k <= 3; k++) {
    const val = yMin + (yMax - yMin) * k / 3;
    const py = pad.t + ph - (val - yMin) / (yMax - yMin) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(W - pad.r, py); ctx.stroke();
    ctx.fillText(val.toFixed(1) + ySuffix, 4, py + 3);
  }

  if (chanceVal !== null) {
    const cy = pad.t + ph - (chanceVal - yMin) / (yMax - yMin) * ph;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = muted;
    ctx.beginPath(); ctx.moveTo(pad.l, cy); ctx.lineTo(W - pad.r, cy); ctx.stroke();
    ctx.restore();
  }

  const xs = seriesList[0].xs;
  xs.forEach((lv, i) => {
    const px = pad.l + (i / Math.max(1, xs.length - 1)) * pw;
    ctx.fillStyle = muted;
    ctx.fillText('L' + lv, px - 8, H - 8);
  });

  seriesList.forEach((s, si) => {
    ctx.strokeStyle = colors[si];
    ctx.fillStyle = colors[si];
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.ys.forEach((v, i) => {
      const px = pad.l + (i / Math.max(1, xs.length - 1)) * pw;
      const py = pad.t + ph - (v - yMin) / (yMax - yMin) * ph;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    s.ys.forEach((v, i) => {
      const px = pad.l + (i / Math.max(1, xs.length - 1)) * pw;
      const py = pad.t + ph - (v - yMin) / (yMax - yMin) * ph;
      ctx.beginPath(); ctx.arc(px, py, 3, 0, Math.PI * 2); ctx.fill();
    });
    ctx.fillText(s.label, pad.l + si * 90, 12);
  });
}

function drawSideCharts() {
  const c = currentCase();
  const rf = c.attention_routing.full;
  const rm = c.attention_routing.pre_ig_mean;
  const xs = rf.map(r => r.layer);
  drawLineChart('chart-kept', [
    { label: '● 原图推理', xs, ys: rf.map(r => r.kept_share * 100) },
    { label: '● Pre-IG 替换后', xs, ys: rm.map(r => r.kept_share * 100) },
  ], '%', c.chance_share * 100);
  drawLineChart('chart-vis', [
    { label: '● 原图推理', xs, ys: rf.map(r => r.visual_mass * 100) },
    { label: '● Pre-IG 替换后', xs, ys: rm.map(r => r.visual_mass * 100) },
  ], '%', null);
}

function loadAndDrawAll() {
  renderTabs();
  renderLayerSelect();
  renderScorecard();
  drawSideCharts();
  const im = currentImageMeta();
  const img = new Image();
  img.onload = () => { loadedImg = img; drawMainCanvas(); };
  img.src = 'data:image/jpeg;base64,' + im.thumb_b64;
}

document.getElementById('layer-sel').onchange = (e) => {
  state.layerIdx = parseInt(e.target.value, 10);
  drawMainCanvas();
};
document.getElementById('alpha-slider').oninput = (e) => {
  state.alpha = parseInt(e.target.value, 10) / 100.0;
  document.getElementById('alpha-val').textContent = e.target.value + '%';
  drawMainCanvas();
};
document.getElementById('sync-scale').onchange = (e) => {
  state.syncScale = e.target.checked;
  drawMainCanvas();
};
document.getElementById('main-canvas').onmousemove = (e) => {
  const canvas = e.target;
  const rect = canvas.getBoundingClientRect();
  const im = currentImageMeta();
  const dec = getDecoded(im);
  const [gh, gw] = im.group_hw;
  const gx = Math.min(gw - 1, Math.max(0, Math.floor((e.clientX - rect.left) / rect.width * gw)));
  const gy = Math.min(gh - 1, Math.max(0, Math.floor((e.clientY - rect.top) / rect.height * gh)));
  const gIdx = gy * gw + gx;

  // Mean Pre-IG over 4 fine patches corresponding to group (gy, gx)
  const ig = dec.ig;
  let igSum = 0;
  for (let dy = 0; dy < 2; dy++) {
    for (let dx = 0; dx < 2; dx++) {
      igSum += ig.data[(2 * gy + dy) * ig.w + (2 * gx + dx)];
    }
  }
  const igMean = igSum / 4.0;
  const kf = dec.kf.data[gIdx];
  const [gFull, gMean] = getActiveAttnPair(dec);
  const af = gFull.data[gIdx], am = gMean.data[gIdx], ad = am - af;
  document.getElementById('hover-readout').textContent =
    `Token (${gy}, ${gx}) | Pre-IG 4-patch均值: ${igMean >= 0 ? '+' : ''}${igMean.toExponential(2)} | ` +
    `kept_frac: ${kf.toFixed(2)} | 原图注意力: ${af.toExponential(2)} | 替换后: ${am.toExponential(2)} | Δ: ${ad >= 0 ? '+' : ''}${ad.toExponential(2)}`;
};

window.addEventListener('themechange', () => { drawSideCharts(); });
loadAndDrawAll();
</script>
</body>
</html>
"""
    html = html_template.replace('__BUNDLE_JSON__', bundle_json)
    out_path.write_text(html, encoding='utf-8')


def main():
    extracted = json.loads((OUT / 'extracted_cases.json').read_text())
    cases_list = [extracted[str(k)] for k in [1830, 2530, 297, 2419, 1291]]
    for c in cases_list:
        out_png = OUT / f'case_{c["row_index"]:04d}.png'
        print(f'Rendering {out_png}...', flush=True)
        render_case_figure(c, out_png)
    print('Rendering overview.png...', flush=True)
    render_overview(cases_list, OUT / 'overview.png')
    print('Building attention_explorer.html...', flush=True)
    build_html(extracted, OUT / 'attention_explorer.html')
    print('All renders complete!', flush=True)


if __name__ == '__main__':
    main()
