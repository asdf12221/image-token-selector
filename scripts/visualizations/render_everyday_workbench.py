"""Render everyday vision PNGs and unified 4-tab HTML workbench from everyday_vision_data.json."""
import base64
import json
import textwrap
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
OUT = REPO / 'results/everyday-vision-viz-20261129'
FONT_PATH = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'

FONT_PROP = font_manager.FontProperties(fname=FONT_PATH)
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [FONT_PROP.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SIGNED_CMAP = LinearSegmentedColormap.from_list(
    'signed_ig', ['#1d4ed8', '#93c5fd', '#ffffff', '#fca5a5', '#dc2626']
)
CASE_IDS = ['blink178', 'blink937', 'blink251', 'mmvp090', 'mmvp100']


def decode_grid(d):
    q = np.frombuffer(base64.b64decode(d['b64']), dtype=np.uint8).reshape(d['shape'])
    if d.get('signed', False):
        return ((q.astype(np.float32) - 128.0) / 127.0) * float(d['scale'])
    return (q.astype(np.float32) / 255.0) * float(d['scale'])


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


def draw_marker(ax, yx, patch_hw, img_size, color, marker='+', size=120):
    hp, wp = patch_hw
    w, h = img_size
    ax.scatter([(yx[1] + 0.5) * w / wp], [(yx[0] + 0.5) * h / hp], c=color, marker=marker, s=size, linewidths=1.8, zorder=5)


def short_text(s, limit=140):
    s = ' '.join(s.replace('<image>', '[图]').split())
    return s if len(s) <= limit else s[:limit - 3] + '...'


def render_case_figure(case, out_path):
    meta = case['meta']
    k_img = meta['key_image_index']
    thumb = case['thumbnails'][k_img]
    pil_img = Image.open(thumb['saved_path']).convert('RGB')
    aim = case['attn']['images'][k_img]
    vim = case['vit']['images'][k_img]
    stats = case['vit']['summary_stats']
    m3 = meta['margins_3way']
    rf = case['attn']['attention_routing']['full']
    rm = case['attn']['attention_routing']['pre_ig_mean']
    ks_f = np.mean([r['kept_share'] for r in rf]) * 100
    ks_m = np.mean([r['kept_share'] for r in rm]) * 100

    fig = plt.figure(figsize=(19.2, 13.5), dpi=180, facecolor='white')
    outer = gridspec.GridSpec(
        4, 1, figure=fig,
        height_ratios=[0.80, 2.55, 2.65, 2.35],
        hspace=0.33, top=0.955, bottom=0.045, left=0.045, right=0.96,
    )

    # Header
    ax_h = fig.add_subplot(outer[0])
    ax_h.axis('off')
    def fmt_m(lbl, key):
        c = m3[key]
        mark = '对' if c['correct'] else '错'
        return f'{lbl}: {c["pred_letter"]}({mark}, {c["margin"]:+.2f})'
    line1 = f'{meta["short_label"]} [{meta["task"]}]  ·  展示关键图: {thumb["role"]}  ·  换序答案: {meta["reordered_gold"]}'
    line2 = f'题目: {short_text(meta["reordered_prompt"], 145)}'
    line3 = (
        f'{fmt_m("原图Full", "full")}  |  {fmt_m("选中50%+均值Kept", "kept")}  |  {fmt_m("反事实仅替换50%Inv", "inv")}   ||   '
        f'kept_share: {ks_f:.1f}%->{ks_m:.1f}%  |  全局聚合: {stats["global_aggregation_mean"]*100:.1f}%  |  '
        f'正负抵消: {case["vit"]["cancellation"]["cancellation_ratio"]*100:.1f}%  |  2x2混合: {stats["mixed_block_pct"]*100:.1f}%'
    )
    ax_h.text(0.0, 0.92, line1, fontsize=13.5, fontweight='bold', color='#0f172a', va='top')
    ax_h.text(0.0, 0.50, line2, fontsize=9.4, color='#334155', va='top')
    ax_h.text(0.0, 0.12, line3, fontsize=9.8, fontweight='bold', color='#1e293b', va='top')

    # Row 1: 5 columns
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[1], wspace=0.18)
    pre_kept = decode_grid(aim['pre_kept_grid'])
    patch_ig = decode_grid(vim['patch_ig_grid'])
    att_full = decode_grid(aim['attn_full_grid'])
    att_mean = decode_grid(aim['attn_mean_grid'])
    pi_abs = max(float(np.abs(patch_ig).max()), 1e-8)
    att_vmax = max(float(att_full.max()), float(att_mean.max()), 1e-8)

    r1_specs = [
        (f'1. 原图 ({thumb["role"]})', np.asarray(pil_img, dtype=np.float32) / 255.0, None, None, None),
        ('2. Pre-IG 座位表 (50%)\n(灰=均值替换, 非像素遮挡)', render_seat_map(pil_img, pre_kept), None, None, None),
        ('3. 端到端输入层 Patch-IG\n(穿透27层ViT真实像素归因)', overlay_cmap(pil_img, patch_ig, SIGNED_CMAP, -pi_abs, pi_abs, 0.65), SIGNED_CMAP, -pi_abs, pi_abs),
        ('4. 原图推理注意力 (L3-31均值)', overlay_cmap(pil_img, att_full, plt.get_cmap('magma'), 0.0, att_vmax, 0.65), plt.get_cmap('magma'), 0.0, att_vmax),
        ('5. 替换后推理注意力 (同色标)', overlay_cmap(pil_img, att_mean, plt.get_cmap('magma'), 0.0, att_vmax, 0.65), plt.get_cmap('magma'), 0.0, att_vmax),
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

    # Row 2: 4 columns (2 Anchor ERFs + 32-Layer Logit Lens + Cancellation Waterfall)
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[2], wspace=0.24)
    for ai in range(2):
        anc = case['vit']['anchors'][ai]
        eg = decode_grid(anc['erf_mag_grid'])
        eg_max = max(float(eg.max()), 1e-8)
        ax_e = fig.add_subplot(gs2[ai])
        ax_e.imshow(overlay_cmap(pil_img, eg, plt.get_cmap('inferno'), 0.0, eg_max, 0.68))
        draw_marker(ax_e, anc['seat_yx'], thumb['patch_hw'], pil_img.size, '#22d3ee', marker='+', size=140)
        draw_marker(ax_e, anc['erf_peak_yx'], thumb['patch_hw'], pil_img.size, '#4ade80', marker='D', size=45)
        ax_e.set_title(
            f'{anc["label_zh"]} 梯度ERF\n青十字=座位({anc["seat_yx"][0]},{anc["seat_yx"][1]}) 绿菱=峰值({anc["erf_peak_yx"][0]},{anc["erf_peak_yx"][1]})',
            fontsize=9.2, fontweight='bold', color='#0f172a', pad=6,
        )
        ax_e.set_xticks([])
        ax_e.set_yticks([])

    ax_lens = fig.add_subplot(gs2[2])
    lens = case['attn']['logit_lens']
    ls_layers = [r['layer'] for r in lens['reordered_full']]
    for key, lbl, col, ls, lw in [
        ('reordered_full', '原图 Full', '#2563eb', '-', 1.8),
        ('reordered_pre_ig_mean', 'Pre-IG 均值', '#dc2626', '-', 2.3),
        ('reordered_post_ig_mean', 'Post-IG 均值', '#f59e0b', '--', 1.6),
        ('reordered_pre_ig_prune', 'Pre-IG 真剪枝', '#10b981', '-.', 1.6),
    ]:
        ax_lens.plot(ls_layers, [r['margin'] for r in lens[key]], color=col, ls=ls, lw=lw, label=lbl)
    ax_lens.axhline(0.0, ls=':', lw=1.2, color='#0f172a')
    ax_lens.set_title('32层 Logit Lens Margin (gold - foil)', fontsize=9.8, fontweight='bold')
    ax_lens.set_xlabel('Decoder 层号 (0..31)', fontsize=8.5)
    ax_lens.set_ylabel('Δ logit', fontsize=8.5)
    ax_lens.grid(alpha=0.22)
    ax_lens.legend(fontsize=7.6, loc='best')

    ax_canc = fig.add_subplot(gs2[3])
    canc = case['vit']['cancellation']
    ax_canc.plot(canc['x_pct'], canc['cumsum'], color='#0f172a', lw=2.0, label='排序累积 IG 和')
    ax_canc.axhline(0.0, ls=':', lw=1.0, color='#64748b')
    ax_canc.axvline(50.0, ls='--', lw=1.3, color='#dc2626', label='Top-50% 截断')
    ax_canc.text(
        0.05, 0.92,
        f'正和={canc["sum_pos"]:+.1f}\n负和={canc["sum_neg"]:+.1f}\n抵消={canc["cancellation_ratio"]*100:.1f}%\n2x2混合={stats["mixed_block_pct"]*100:.1f}%',
        transform=ax_canc.transAxes, va='top', fontsize=8.2,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1'),
    )
    ax_canc.set_title('正负 Pre-IG 抵消瀑布曲线', fontsize=9.8, fontweight='bold')
    ax_canc.set_xlabel('Pre-IG 降序百分比 (%)', fontsize=8.5)
    ax_canc.grid(alpha=0.22)
    ax_canc.legend(fontsize=7.6, loc='lower left')

    # Row 3: 3-Way Open-Ended Caption Cards
    gs3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[3], wspace=0.14)
    caps = case['sem']['captions']
    jac = case['sem']['caption_jaccard_vs_full']
    for ci, (ckey, title, border_c, bg_c) in enumerate([
        ('full', f'A. 原图 (Full) 开放描述  [L31={m3["full"]["margin"]:+.2f}]', '#1d4ed8', '#eff6ff'),
        ('kept', f'B. 主线: 选中50%+均值 (Kept)  [L31={m3["kept"]["margin"]:+.2f}, Jaccard={jac["kept"]:.2f}]', '#b91c1c', '#fef2f2'),
        ('inv', f'C. 反事实: 仅留替换50% (Inv)  [L31={m3["inv"]["margin"]:+.2f}, Jaccard={jac["inv"]:.2f}]', '#6d28d9', '#f5f3ff'),
    ]):
        ax = fig.add_subplot(gs3[ci])
        ax.axis('off')
        wrapped = '\n'.join(textwrap.wrap(caps[ckey], width=62)[:10])
        ax.text(0.0, 0.98, title, fontsize=9.6, fontweight='bold', color=border_c, va='top', transform=ax.transAxes)
        ax.text(
            0.0, 0.85, wrapped, fontsize=8.6, color='#1e293b', va='top', ha='left',
            linespacing=1.34, transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.45', facecolor=bg_c, edgecolor=border_c, linewidth=1.3),
        )

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_overview(cases_list, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.8), dpi=180, facecolor='white')
    labels = [c['meta']['short_label'].replace(' ', '\n') for c in cases_list]
    x = np.arange(len(cases_list))
    w = 0.25

    m_f = [c['meta']['margins_3way']['full']['margin'] for c in cases_list]
    m_k = [c['meta']['margins_3way']['kept']['margin'] for c in cases_list]
    m_i = [c['meta']['margins_3way']['inv']['margin'] for c in cases_list]
    axes[0].bar(x - w, m_f, w, color='#3b82f6', label='原图 Full')
    axes[0].bar(x, m_k, w, color='#ef4444', label='选中50%+均值 Kept')
    axes[0].bar(x + w, m_i, w, color='#8b5cf6', label='反事实仅替换50% Inv')
    axes[0].axhline(0.0, ls=':', lw=1.2, color='#0f172a')
    axes[0].set_title('1. 三路换序 L31 决策 Margin', fontsize=10.5, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel('Δ logit')
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(fontsize=7.6)

    w2 = 0.34
    ks_f = [np.mean([r['kept_share'] for r in c['attn']['attention_routing']['full']]) * 100 for c in cases_list]
    ks_m = [np.mean([r['kept_share'] for r in c['attn']['attention_routing']['pre_ig_mean']]) * 100 for c in cases_list]
    axes[1].bar(x - w2 / 2, ks_f, w2, color='#3b82f6', label='原图推理')
    axes[1].bar(x + w2 / 2, ks_m, w2, color='#ef4444', label='Pre-IG 替换后')
    axes[1].axhline(50.0, ls='--', lw=1.1, color='#64748b', label='50% 基线')
    axes[1].set_title('2. 选中 token 注意力比例 (%)', fontsize=10.5, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(fontsize=7.6)

    ga = [c['vit']['summary_stats']['global_aggregation_mean'] * 100 for c in cases_list]
    cr = [c['vit']['cancellation']['cancellation_ratio'] * 100 for c in cases_list]
    mx = [c['vit']['summary_stats']['mixed_block_pct'] * 100 for c in cases_list]
    axes[2].bar(x - w, ga, w, color='#a855f7', label='ViT全局聚合')
    axes[2].bar(x, cr, w, color='#0f766e', label='正负抵消率')
    axes[2].bar(x + w, mx, w, color='#f59e0b', label='2x2混合块')
    axes[2].set_title('3. ViT 聚合 / 抵消 / 混合比例 (%)', fontsize=10.5, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.5)
    axes[2].set_ylim(0, 115)
    axes[2].grid(axis='y', alpha=0.25)
    axes[2].legend(fontsize=7.6)

    jk = [c['sem']['caption_jaccard_vs_full']['kept'] * 100 for c in cases_list]
    ji = [c['sem']['caption_jaccard_vs_full']['inv'] * 100 for c in cases_list]
    axes[3].bar(x - w2 / 2, jk, w2, color='#ef4444', label='Kept vs Full')
    axes[3].bar(x + w2 / 2, ji, w2, color='#8b5cf6', label='Inv vs Full')
    axes[3].set_title('4. 开放描述词汇重合度 (%)', fontsize=10.5, fontweight='bold')
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, fontsize=8.5)
    axes[3].set_ylim(0, 100)
    axes[3].grid(axis='y', alpha=0.25)
    axes[3].legend(fontsize=7.6)

    fig.suptitle('5 类日常视觉任务机制总览：计数 / 定位框 / AI鉴伪 / OCR / 动作识别', fontsize=13, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def build_workbench(data, out_html):
    # Reuse the clean 4-tab template from build_unified_workbench.py with dynamic CASE_IDS & labels
    src_builder = REPO / 'results/unified-workbench-20261129/build_unified_workbench.py'
    src_text = src_builder.read_text(encoding='utf-8')
    start_marker = '    html_template = """<!DOCTYPE html>'
    end_marker = '    out_html = OUT_DIR'
    i0 = src_text.index(start_marker) + len('    html_template = """')
    i1 = src_text.index(end_marker)
    html_template = src_text[i0:i1].rstrip().removesuffix('"""')

    # Patch title, CASE_IDS, and readable tab button labels cleanly
    html_template = html_template.replace(
        'Image Token Selector · 完整可解释性工作台 (Qwen3.5-9B / SpinBench)',
        'Image Token Selector · 日常视觉任务可解释性工作台 (BLINK + MMVP)',
    )
    html_template = html_template.replace(
        "const CASE_IDS = ['1830', '2530', '297', '2419', '1291'];",
        "const CASE_IDS = ['blink178', 'blink937', 'blink251', 'mmvp090', 'mmvp100'];",
    )
    html_template = html_template.replace(
        "b.textContent = '#' + id + (id==='1291' ? ' (反例)' : '');",
        "b.textContent = DATA[id].meta.short_label;",
    )
    html_template = html_template.replace(
        "ctx.fillText('#' + CASE_IDS[gi], gx0 + 2, H - 7);",
        "ctx.fillText(DATA[CASE_IDS[gi]].meta.short_label.split(' ')[0], gx0 + 2, H - 7);",
    )
    html_template = html_template.replace(
        "#${id}${id==='1291'?' (反例)':''}",
        "${c.meta.short_label}",
    )
    html_template = html_template.replace(
        "switchCase('1830');",
        "switchCase('blink178');",
    )

    bundle_json = json.dumps(data, ensure_ascii=False)
    out_html.write_text(html_template.replace('__UNIFIED_JSON__', bundle_json), encoding='utf-8')
    print(f'Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB)', flush=True)


def main():
    data = json.loads((OUT / 'everyday_vision_data.json').read_text())
    cases_list = [data[cid] for cid in CASE_IDS]
    for c in cases_list:
        out_p = OUT / f'ev_case_{c["meta"]["cid"]}.png'
        print(f'Rendering {out_p}...', flush=True)
        render_case_figure(c, out_p)
    print('Rendering ev_overview.png...', flush=True)
    render_overview(cases_list, OUT / 'ev_overview.png')
    print('Building everyday_vision_workbench.html...', flush=True)
    build_workbench(data, OUT / 'everyday_vision_workbench.html')
    print('Done!', flush=True)


if __name__ == '__main__':
    main()
