"""Render static PNGs and interactive HTML explorer for Carried-Information Visualization."""
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
OUT = REPO / 'results/carried-info-viz-20261130'
CASE_IDS = ['blink178', 'blink937', 'blink251', 'mmvp090', 'mmvp100']


def decode_grid(d):
    raw = base64.b64decode(d['b64'])
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
    h, w = d['shape']
    s = float(d['scale'])
    if d.get('signed', False):
        val = ((arr - 128.0) / 127.0) * s
    else:
        val = (arr / 255.0) * s
    return val.reshape(h, w)


def draw_highlight_boxes(ax, cross_mask, img_w, img_h):
    gh, gw = cross_mask.shape
    cw, ch = img_w / gw, img_h / gh
    ys, xs = np.where(cross_mask)
    for y, x in zip(ys, xs):
        ax.add_patch(Rectangle((x * cw, y * ch), cw, ch, fill=False, edgecolor='#06b6d4', linewidth=1.1, alpha=0.85))


def render_case_figure(c, out_path):
    k_img = c['meta']['key_image_index']
    im_info = c['thumbnails'][k_img]
    im_data = c['images'][k_img]
    pil_img = Image.open(im_info['saved_path']).convert('RGB')
    w_img, h_img = pil_img.size

    seat = decode_grid(im_data['seat_grid'])
    ig_kept = decode_grid(im_data['ig_kept_grid'])
    ig_inv = decode_grid(im_data['ig_inv_grid'])
    net_diff = decode_grid(im_data['net_diff_grid'])
    ret_vit = decode_grid(im_data['ret_vit_grid']) * 100.0
    occ_share = decode_grid(im_data['occ_share_grid']) * 100.0
    stats = im_data['img_stats']

    # Cross-seat carry: seat is replaced (0) yet ret_vit >= 40%
    cross_mask = (seat < 0.5) & (ret_vit >= 40.0)

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.3), dpi=180)
    ext = [0, w_img, h_img, 0]

    # (0,0) Traditional seat mask
    ax = axes[0, 0]
    ax.imshow(pil_img)
    gray_overlay = np.zeros((*seat.shape, 4), dtype=np.float32)
    gray_overlay[seat < 0.5] = [0.42, 0.45, 0.50, 0.68]
    ax.imshow(gray_overlay, extent=ext, interpolation='nearest')
    draw_highlight_boxes(ax, cross_mask, w_img, h_img)
    ax.set_title('1. 对照：传统座位表 (灰=替换位, 青框=跨位搬运)', fontsize=10.5, fontweight='bold')
    ax.axis('off')

    # Shared symmetric scale for Kept vs Replaced channel IG
    v_ch = max(float(np.abs(ig_kept).max()), float(np.abs(ig_inv).max()), 1e-6)

    # (0,1) Kept channel 1-step Input IG
    ax = axes[0, 1]
    ax.imshow(pil_img)
    im1 = ax.imshow(ig_kept, cmap='RdBu_r', vmin=-v_ch, vmax=v_ch, alpha=0.68, extent=ext, interpolation='nearest')
    ax.set_title(
        f'2. Kept-50% 通道带走的原图信息 (正{c["summary"]["ig_kept_pos_sum"]:+.1f} / 负{c["summary"]["ig_kept_neg_sum"]:+.1f})',
        fontsize=10.0,
        fontweight='bold',
    )
    ax.axis('off')
    cb1 = plt.colorbar(im1, ax=ax, fraction=0.042, pad=0.02)
    cb1.ax.tick_params(labelsize=8)

    # (0,2) Replaced channel 1-step Input IG
    ax = axes[0, 2]
    ax.imshow(pil_img)
    im2 = ax.imshow(ig_inv, cmap='RdBu_r', vmin=-v_ch, vmax=v_ch, alpha=0.68, extent=ext, interpolation='nearest')
    ax.set_title(
        f'3. Replaced-50% 剥离的原图信息 (正{c["summary"]["ig_inv_pos_sum"]:+.1f} / 负{c["summary"]["ig_inv_neg_sum"]:+.1f})',
        fontsize=10.0,
        fontweight='bold',
    )
    ax.axis('off')
    cb2 = plt.colorbar(im2, ax=ax, fraction=0.042, pad=0.02)
    cb2.ax.tick_params(labelsize=8)

    # (1,0) Net difference (Kept - Replaced)
    ax = axes[1, 0]
    v_net = max(float(np.abs(net_diff).max()), 1e-6)
    ax.imshow(pil_img)
    im3 = ax.imshow(net_diff, cmap='RdBu_r', vmin=-v_net, vmax=v_net, alpha=0.68, extent=ext, interpolation='nearest')
    ax.set_title('4. 净保留信息差 (Kept通道 - Replaced通道)', fontsize=10.5, fontweight='bold')
    ax.axis('off')
    cb3 = plt.colorbar(im3, ax=ax, fraction=0.042, pad=0.02)
    cb3.ax.tick_params(labelsize=8)

    # (1,1) Task-agnostic ViT Jacobian Retention (%)
    ax = axes[1, 1]
    ax.imshow(pil_img)
    im4 = ax.imshow(ret_vit, cmap='viridis', vmin=0.0, vmax=100.0, alpha=0.68, extent=ext, interpolation='nearest')
    draw_highlight_boxes(ax, cross_mask, w_img, h_img)
    ax.set_title(
        f'5. 原图信息保留率 ViT Jacobian (保留位{stats["kept_seat_ret_vit"]*100:.1f}% | 替换位{stats["repl_seat_ret_vit"]*100:.1f}%)',
        fontsize=10.0,
        fontweight='bold',
    )
    ax.axis('off')
    cb4 = plt.colorbar(im4, ax=ax, fraction=0.042, pad=0.02)
    cb4.ax.tick_params(labelsize=8)

    # (1,2) 2x2 Input-Block Finite Occlusion Share (%)
    ax = axes[1, 2]
    ax.imshow(pil_img)
    im5 = ax.imshow(occ_share, cmap='viridis', vmin=0.0, vmax=100.0, alpha=0.68, extent=ext, interpolation='nearest')
    ax.set_title(
        f'6. 2x2块遮挡验证 (与Jacobian相关性 r={stats["r_post_occ"]:.2f}, Kept/Full={stats["occ_vs_full_mean"]*100:.1f}%)',
        fontsize=9.8,
        fontweight='bold',
    )
    ax.axis('off')
    cb5 = plt.colorbar(im5, ax=ax, fraction=0.042, pad=0.02)
    cb5.ax.tick_params(labelsize=8)

    ev = c['meta']['cond_eval']
    tag_f = '对' if ev['full']['correct'] else '错'
    tag_k = '对' if ev['kept']['correct'] else '错'
    tag_i = '对' if ev['inv']['correct'] else '错'
    prompt_snip = c['meta']['reordered_prompt'].replace('\n', ' ')[:95]
    sub_img_note = f' | 关键图: {im_info["role"]}' if len(c['thumbnails']) > 1 else ''
    fig.suptitle(
        f'{c["meta"]["short_label"]} ({c["meta"]["task"]}){sub_img_note}\n'
        f'题干: {prompt_snip}... | Margin: Full={ev["full"]["margin"]:+.2f}({tag_f}) -> Kept={ev["kept"]["margin"]:+.2f}({tag_k}) | Inv={ev["inv"]["margin"]:+.2f}({tag_i})',
        fontsize=11.5,
        fontweight='bold',
        y=0.985,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_overview(cases_list, out_path):
    labels = [c['meta']['short_label'] for c in cases_list]
    x = np.arange(len(cases_list))
    w = 0.25

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.7), dpi=180)

    # 1. Decision Margin
    mf = [c['meta']['cond_eval']['full']['margin'] for c in cases_list]
    mk = [c['meta']['cond_eval']['kept']['margin'] for c in cases_list]
    mi = [c['meta']['cond_eval']['inv']['margin'] for c in cases_list]
    axes[0].bar(x - w, mf, w, color='#3b82f6', label='原图 Full')
    axes[0].bar(x, mk, w, color='#ef4444', label='主线 Kept-50%')
    axes[0].bar(x + w, mi, w, color='#8b5cf6', label='反事实 Inv-50%')
    axes[0].axhline(0.0, ls='--', lw=1.0, color='#64748b')
    axes[0].set_title('1. 决策边界 Margin (Gold - RunnerUp)', fontsize=10.5, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.3, rotation=12)
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(fontsize=7.5)

    # 2. Kept-seat vs Replaced-seat info retention (non-local proof)
    kv = [c['summary']['kept_seat_ret_vit_mean'] * 100 for c in cases_list]
    rv = [c['summary']['repl_seat_ret_vit_mean'] * 100 for c in cases_list]
    kp = [c['summary']['kept_seat_ret_post_mean'] * 100 for c in cases_list]
    rp = [c['summary']['repl_seat_ret_post_mean'] * 100 for c in cases_list]
    w4 = 0.19
    axes[1].bar(x - 1.5 * w4, kv, w4, color='#2563eb', label='ViT 保留位')
    axes[1].bar(x - 0.5 * w4, rv, w4, color='#06b6d4', label='ViT 替换位')
    axes[1].bar(x + 0.5 * w4, kp, w4, color='#d97706', label='Merger后 保留位')
    axes[1].bar(x + 1.5 * w4, rp, w4, color='#fbbf24', label='Merger后 替换位')
    axes[1].axhline(50.0, ls='--', lw=1.0, color='#64748b', label='50% 均值线')
    axes[1].set_title('2. 原图信息保留率: 保留位 vs 替换位 (%)', fontsize=10.2, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.3, rotation=12)
    axes[1].set_ylim(0, 100)
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(fontsize=7.2, ncol=2)

    # 3. 1-step Channel IG Absolute Intensity & Pos/Neg Split
    k_abs = [c['summary']['ig_kept_pos_sum'] - c['summary']['ig_kept_neg_sum'] for c in cases_list]
    i_abs = [c['summary']['ig_inv_pos_sum'] - c['summary']['ig_inv_neg_sum'] for c in cases_list]
    k_pos = [c['summary']['ig_kept_pos_sum'] for c in cases_list]
    i_neg = [-c['summary']['ig_inv_neg_sum'] for c in cases_list]
    axes[2].bar(x - 1.5 * w4, k_abs, w4, color='#ef4444', label='Kept 通道总强度')
    axes[2].bar(x - 0.5 * w4, i_abs, w4, color='#8b5cf6', label='Replaced 通道总强度')
    axes[2].bar(x + 0.5 * w4, k_pos, w4, color='#10b981', label='Kept 正贡献(+)')
    axes[2].bar(x + 1.5 * w4, i_neg, w4, color='#3b82f6', label='Replaced 负干扰(|-|)')
    axes[2].set_title('3. 1-step 通道输入归因绝对强度', fontsize=10.2, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.3, rotation=12)
    axes[2].grid(axis='y', alpha=0.25)
    axes[2].legend(fontsize=7.0, ncol=2)

    # 4. Jacobian vs Occlusion Pearson r & Kept/Full response ratio
    r_po = [c['summary']['r_post_occ_key'] for c in cases_list]
    r_vo = [c['summary']['r_vit_occ_key'] for c in cases_list]
    ovf = [c['summary']['occ_vs_full_mean'] for c in cases_list]
    axes[3].bar(x - w, r_po, w, color='#10b981', label='r(Merger Jacobian, 遮挡)')
    axes[3].bar(x, r_vo, w, color='#0ea5e9', label='r(ViT Jacobian, 遮挡)')
    axes[3].bar(x + w, ovf, w, color='#f59e0b', label='Kept/Full 遮挡响应比')
    axes[3].set_title('4. Jacobian 与 2x2 块遮挡验证一致性', fontsize=10.2, fontweight='bold')
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, fontsize=8.3, rotation=12)
    axes[3].set_ylim(0, 1.08)
    axes[3].grid(axis='y', alpha=0.25)
    axes[3].legend(fontsize=7.3)

    fig.suptitle('选中 Token 真正携带的原图信息总览（穿透 27 层 ViT：任务相关通道归因 + 无关信息保留率）', fontsize=12.5, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0.01, 0.02, 0.99, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Carried Information Explorer · 选中 Token 真正携带的原图信息</title>
  <script src="https://www.gstatic.com/aistudio/ui/tailwind-3.4.17.js"></script>
  <style>
    body {
      background-color: var(--background);
      color: var(--foreground);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    }
    canvas { image-rendering: pixelated; }
    .scroll-thin::-webkit-scrollbar { width: 6px; height: 6px; }
    .scroll-thin::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
  </style>
</head>
<body class="min-h-screen antialiased">
<div class="max-w-7xl mx-auto px-4 py-4 space-y-4">

  <!-- Header -->
  <header class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-3">
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div>
        <h1 class="text-base font-bold tracking-tight">选中 Token 真正携带的原图信息浏览器 (Carried Information)</h1>
        <p class="text-xs text-[var(--muted-foreground)]">穿透 27 层 ViT 与位置编码解耦：左侧对比传统工位图，右侧看原图内容经保留/替换通道携带的任务信息与全图信息保留率</p>
      </div>
      <button id="theme-toggle" class="hidden px-2.5 py-1 rounded text-xs border border-[var(--border)] bg-[var(--background)] hover:opacity-80">切换明暗</button>
    </div>

    <!-- Case Switcher -->
    <div class="flex flex-wrap items-center gap-2">
      <span class="text-xs font-medium text-[var(--muted-foreground)]">样例：</span>
      <div id="case-btns" class="flex flex-wrap gap-1.5"></div>
      <div class="flex items-center gap-1.5 ml-auto text-xs" id="img-tabs"></div>
    </div>

    <!-- Prompt & KPI Pills -->
    <div id="case-meta" class="grid grid-cols-1 lg:grid-cols-12 gap-2.5 text-xs">
      <div class="lg:col-span-5 bg-[var(--background)] border border-[var(--border)] rounded p-2.5 space-y-1">
        <div class="font-semibold" id="meta-title"></div>
        <div class="text-[var(--muted-foreground)] line-clamp-2" id="meta-prompt"></div>
      </div>
      <div class="lg:col-span-7 grid grid-cols-2 sm:grid-cols-4 gap-2" id="kpi-pills"></div>
    </div>
  </header>

  <!-- Main Synced Dual-Canvas Comparison -->
  <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-3">
    <!-- Controls Toolbar -->
    <div class="flex flex-wrap items-center gap-3 text-xs border-b border-[var(--border)] pb-2.5">
      <div class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">透明度:</span>
        <input id="alpha-slider" type="range" min="15" max="90" value="65" class="w-20 accent-[var(--primary)]" />
        <span id="alpha-val" class="w-8 font-mono">65%</span>
      </div>
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input id="sync-scale" type="checkbox" checked class="accent-[var(--primary)]" />
        <span>同步通道 IG 色标 (Kept vs Replaced 可比)</span>
      </label>
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input id="hl-cross" type="checkbox" checked class="accent-cyan-500" />
        <span class="text-cyan-600 dark:text-cyan-400 font-medium">高亮“座位被删但信息保留”(青框)</span>
      </label>
      <span class="ml-auto text-[var(--muted-foreground)]">点击或悬停任意格子可同步诊断该处原图内容</span>
    </div>

    <!-- Dual Canvases + Inspector -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
      <!-- Left Canvas -->
      <div class="lg:col-span-4 space-y-2">
        <div class="flex flex-wrap gap-1" id="left-modes"></div>
        <div class="bg-[var(--background)] border border-[var(--border)] rounded p-2 flex flex-col items-center">
          <canvas id="left-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
          <div id="left-caption" class="mt-1.5 text-[11px] text-[var(--muted-foreground)] text-center"></div>
        </div>
      </div>

      <!-- Right Canvas -->
      <div class="lg:col-span-4 space-y-2">
        <div class="flex flex-wrap gap-1" id="right-modes"></div>
        <div class="bg-[var(--background)] border border-[var(--border)] rounded p-2 flex flex-col items-center">
          <canvas id="right-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
          <div id="right-caption" class="mt-1.5 text-[11px] text-[var(--muted-foreground)] text-center"></div>
        </div>
      </div>

      <!-- Patch Diagnostics Card -->
      <div class="lg:col-span-4 bg-[var(--background)] border border-[var(--border)] rounded-lg p-3 space-y-2.5 text-xs">
        <div class="flex items-center justify-between border-b border-[var(--border)] pb-1.5">
          <span class="font-bold">Patch 信息体检卡</span>
          <span id="insp-coord" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <div id="insp-badge" class="px-2 py-1.5 rounded font-medium text-[11px]"></div>
        <div id="insp-metrics" class="grid grid-cols-2 gap-1.5 font-mono text-[11px]"></div>
        <div class="border-t border-[var(--border)] pt-2 space-y-1">
          <div class="font-semibold text-[11px] text-[var(--muted-foreground)]">跨位信息搬运榜 (座位被删但信息保留最高)</div>
          <div id="cross-jump-btns" class="flex flex-wrap gap-1"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- 5-Case Summary Charts & Table -->
  <section class="grid grid-cols-1 lg:grid-cols-2 gap-4">
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
      <h2 class="text-xs font-semibold">保留位 vs 替换位 原图信息保留率 (%) —— 证明信息跨位置搬运</h2>
      <canvas id="chart-ret" width="520" height="220" class="w-full"></canvas>
    </div>
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
      <h2 class="text-xs font-semibold">1-step 通道输入归因绝对强度 (Kept正/总 vs Replaced负/总)</h2>
      <canvas id="chart-ig" width="520" height="220" class="w-full"></canvas>
    </div>
  </section>

  <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 overflow-x-auto">
    <h2 class="text-xs font-semibold">5 例携带信息与验证总表 (点击行切换样例)</h2>
    <table class="w-full text-xs text-left border-collapse">
      <thead>
        <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
          <th class="py-1.5 px-2">样例</th>
          <th class="py-1.5 px-2">Margin (Full -> Kept / Inv)</th>
          <th class="py-1.5 px-2">ViT 保留率 (保留位 / 替换位)</th>
          <th class="py-1.5 px-2">Merger后 保留率 (保留位 / 替换位)</th>
          <th class="py-1.5 px-2">Kept正 / Repl负 (经Kept占比)</th>
          <th class="py-1.5 px-2">Jacobian↔遮挡 r (Post / ViT)</th>
          <th class="py-1.5 px-2">跨位保留 Patch数</th>
        </tr>
      </thead>
      <tbody id="summary-tbody"></tbody>
    </table>
  </section>
</div>

<script>
const DATA = __CARRIED_JSON__;
const CASE_IDS = ['blink178', 'blink937', 'blink251', 'mmvp090', 'mmvp100'];

let standaloneLight = true;
function applyStandaloneTheme(isLight) {
  const vars = isLight ? {
    '--background': '#f8fafc', '--card': '#ffffff', '--border': '#e2e8f0',
    '--foreground': '#0f172a', '--muted-foreground': '#64748b',
    '--primary': '#2563eb', '--primary-foreground': '#ffffff',
  } : {
    '--background': '#0b1120', '--card': '#111827', '--border': '#1f2937',
    '--foreground': '#f1f5f9', '--muted-foreground': '#94a3b8',
    '--primary': '#3b82f6', '--primary-foreground': '#ffffff',
  };
  Object.entries(vars).forEach(([k, v]) => document.documentElement.style.setProperty(k, v));
}
if (!getComputedStyle(document.documentElement).getPropertyValue('--background').trim()) {
  applyStandaloneTheme(true);
  const btn = document.getElementById('theme-toggle');
  btn.classList.remove('hidden');
  btn.onclick = () => { standaloneLight = !standaloneLight; applyStandaloneTheme(standaloneLight); renderAll(); };
}

const LEFT_MODES = [
  ['seat', '座位表 (工位掩码)'],
  ['pre_ig', 'Pre-IG (输出工位分)'],
  ['ig_full', 'Full 端到端输入IG'],
];
const RIGHT_MODES = [
  ['ig_kept', 'Kept通道答题信息'],
  ['ig_inv', 'Replaced通道干扰信息'],
  ['net_diff', '净保留差 (Kept-Inv)'],
  ['full_via_kept', 'Full拆解: 经Kept'],
  ['full_via_repl', 'Full拆解: 经Replaced'],
  ['ret_vit', 'ViT信息保留率(%)'],
  ['ret_post', 'Merger后保留率(%)'],
  ['occ_share', '2×2块遮挡验证(%)'],
];

let state = {
  caseId: 'blink178',
  imgPos: 0,
  leftMode: 'seat',
  rightMode: 'ig_kept',
  alpha: 0.65,
  syncScale: true,
  hlCross: true,
  selYX: [0, 0],
};

let decCache = {};
let imgCache = {};

function cssVar(name, fb) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fb;
}

function decodeGrid(d) {
  const bin = atob(d.b64), out = new Float32Array(bin.length), s = d.scale;
  if (d.signed) { for (let i = 0; i < bin.length; i++) out[i] = ((bin.charCodeAt(i) - 128) / 127.0) * s; }
  else { for (let i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) / 255.0) * s; }
  return { data: out, h: d.shape[0], w: d.shape[1], signed: !!d.signed, scale: s };
}

function getDec(cid, j) {
  const k = cid + ':' + j;
  if (!decCache[k]) {
    const im = DATA[cid].images[j];
    const obj = {};
    for (const key of ['seat_grid', 'pre_ig_grid', 'ig_full_grid', 'ig_kept_grid', 'ig_inv_grid', 'net_diff_grid', 'full_via_kept_grid', 'full_via_repl_grid', 'ret_vit_grid', 'ret_post_grid', 'occ_share_grid', 'occ_vs_full_grid']) {
      obj[key.replace('_grid', '')] = decodeGrid(im[key]);
    }
    decCache[k] = obj;
  }
  return decCache[k];
}

function getImg(cid, j, cb) {
  const k = cid + ':' + j;
  if (imgCache[k]) { cb(imgCache[k]); return; }
  const im = new Image();
  im.onload = () => { imgCache[k] = im; cb(im); };
  im.src = 'data:image/jpeg;base64,' + DATA[cid].thumbnails[j].b64;
}

function diverging(v) {
  v = Math.max(-1, Math.min(1, v));
  if (v >= 0) return [Math.round(248 - 28 * v), Math.round(248 - 190 * v), Math.round(248 - 200 * v)];
  const t = -v;
  return [Math.round(248 - 200 * t), Math.round(248 - 150 * t), Math.round(248 - 20 * t)];
}
function viridis(t) {
  t = Math.max(0, Math.min(1, t));
  const stops = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  const p = t * 4, i = Math.min(3, Math.floor(p)), f = p - i;
  return [0,1,2].map(c => Math.round(stops[i][c]*(1-f) + stops[i+1][c]*f));
}

function drawGridCanvas(canvas, img, grid, dec, mode, alpha, syncMax, hlCross, selYX) {
  const sc = Math.min(430 / img.width, 320 / img.height);
  const W = Math.round(img.width * sc), H = Math.round(img.height * sc);
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0, W, H);
  const idata = ctx.getImageData(0, 0, W, H), px = idata.data;

  if (mode === 'seat') {
    for (let y = 0; y < H; y++) {
      const gy = Math.min(grid.h - 1, Math.floor(y * grid.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(grid.w - 1, Math.floor(x * grid.w / W));
        if (grid.data[gy * grid.w + gx] < 0.5) {
          const p = (y * W + x) * 4;
          px[p] = (1 - alpha) * px[p] + alpha * 120;
          px[p+1] = (1 - alpha) * px[p+1] + alpha * 128;
          px[p+2] = (1 - alpha) * px[p+2] + alpha * 140;
        }
      }
    }
  } else {
    const isPct = (mode === 'ret_vit' || mode === 'ret_post' || mode === 'occ_share');
    let vmax = syncMax;
    if (!vmax) {
      vmax = isPct ? 1.0 : 1e-8;
      if (!isPct) for (let i = 0; i < grid.data.length; i++) vmax = Math.max(vmax, grid.signed ? Math.abs(grid.data[i]) : grid.data[i]);
    }
    for (let y = 0; y < H; y++) {
      const gy = Math.min(grid.h - 1, Math.floor(y * grid.h / H));
      for (let x = 0; x < W; x++) {
        const gx = Math.min(grid.w - 1, Math.floor(x * grid.w / W));
        const val = grid.data[gy * grid.w + gx];
        const rgb = grid.signed ? diverging(val / vmax) : viridis(val / vmax);
        const p = (y * W + x) * 4;
        px[p] = (1 - alpha) * px[p] + alpha * rgb[0];
        px[p+1] = (1 - alpha) * px[p+1] + alpha * rgb[1];
        px[p+2] = (1 - alpha) * px[p+2] + alpha * rgb[2];
      }
    }
  }
  ctx.putImageData(idata, 0, 0);

  if (hlCross) {
    const seat = dec.seat, rv = dec.ret_vit;
    ctx.save(); ctx.strokeStyle = '#06b6d4'; ctx.lineWidth = 1.4;
    for (let y = 0; y < seat.h; y++) {
      for (let x = 0; x < seat.w; x++) {
        if (seat.data[y * seat.w + x] < 0.5 && rv.data[y * rv.w + x] >= 0.40) {
          ctx.strokeRect(x * W / seat.w, y * H / seat.h, W / seat.w, H / seat.h);
        }
      }
    }
    ctx.restore();
  }

  // Selected fine-patch crosshair
  const [hp, wp] = [dec.seat.h, dec.seat.w];
  const [sy, sx] = selYX;
  const cx = (sx + 0.5) * W / wp, cy = (sy + 0.5) * H / hp;
  ctx.save(); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2;
  ctx.strokeRect(sx * W / wp, sy * H / hp, W / wp, H / hp);
  ctx.beginPath(); ctx.moveTo(cx - 7, cy); ctx.lineTo(cx + 7, cy); ctx.moveTo(cx, cy - 7); ctx.lineTo(cx, cy + 7); ctx.stroke();
  ctx.restore();
}

function updateInspector() {
  const c = DATA[state.caseId];
  const j = state.imgPos;
  const dec = getDec(state.caseId, j);
  const [hp, wp] = c.thumbnails[j].patch_hw;
  const sy = Math.max(0, Math.min(hp - 1, state.selYX[0]));
  const sx = Math.max(0, Math.min(wp - 1, state.selYX[1]));
  const idx = sy * wp + sx;
  const by = Math.floor(sy / 2), bx = Math.floor(sx / 2);
  const bidx = by * dec.occ_share.w + bx;

  const isKept = dec.seat.data[idx] >= 0.5;
  const rv = dec.ret_vit.data[idx], rp = dec.ret_post.data[idx], occ = dec.occ_share.data[bidx];
  const igk = dec.ig_kept.data[idx], igi = dec.ig_inv.data[idx], igf = dec.ig_full.data[idx];
  const fvk = dec.full_via_kept.data[idx], fvr = dec.full_via_repl.data[idx];

  document.getElementById('insp-coord').textContent = `Patch (y=${sy}, x=${sx}) · 2×2块 (${by},${bx})`;
  const badge = document.getElementById('insp-badge');
  if (!isKept && rv >= 0.40) {
    badge.className = 'px-2 py-1.5 rounded font-medium text-[11px] bg-cyan-500/15 text-cyan-600 dark:text-cyan-300 border border-cyan-500/30';
    badge.textContent = `跨位搬运型：此处座位被替换，但 ${(rv*100).toFixed(1)}% 的 ViT 信息被其他保留位带走！`;
  } else if (isKept && rv >= 0.50) {
    badge.className = 'px-2 py-1.5 rounded font-medium text-[11px] bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border border-emerald-500/30';
    badge.textContent = `核心直留型：座位保留，且 ${(rv*100).toFixed(1)}% 自身信息主流入保留通道`;
  } else if (!isKept && rv < 0.35) {
    badge.className = 'px-2 py-1.5 rounded font-medium text-[11px] bg-slate-500/15 text-[var(--muted-foreground)] border border-[var(--border)]';
    badge.textContent = `有效隔离型：座位被替换，且大部分信号留在被替换通道`;
  } else {
    badge.className = 'px-2 py-1.5 rounded font-medium text-[11px] bg-amber-500/15 text-amber-600 dark:text-amber-300 border border-amber-500/30';
    badge.textContent = `混合分流型：保留/替换通道各自带走约半数信号`;
  }

  const rows = [
    ['当前位置座位', isKept ? '保留 (Top-50%)' : '被均值替换'],
    ['ViT 信息保留率', `${(rv * 100).toFixed(1)}%`],
    ['Merger 后保留率', `${(rp * 100).toFixed(1)}%`],
    ['2×2 块遮挡占比', `${(occ * 100).toFixed(1)}%`],
    ['Kept 通道 1-step IG', `${igk >= 0 ? '+' : ''}${igk.toFixed(4)}`],
    ['Replaced 通道 1-step IG', `${igi >= 0 ? '+' : ''}${igi.toFixed(4)}`],
    ['Full 通道 1-step IG', `${igf >= 0 ? '+' : ''}${igf.toFixed(4)}`],
    ['Full 线性拆解 (Kept/Repl)', `${fvk >= 0 ? '+' : ''}${fvk.toFixed(3)} / ${fvr >= 0 ? '+' : ''}${fvr.toFixed(3)}`],
  ];
  document.getElementById('insp-metrics').innerHTML = rows.map(([k, v]) =>
    `<div class="bg-[var(--card)] border border-[var(--border)] rounded px-2 py-1"><div class="text-[10px] text-[var(--muted-foreground)]">${k}</div><div class="font-semibold">${v}</div></div>`
  ).join('');

  // Cross-seat quick jump buttons (only on key image)
  const jb = document.getElementById('cross-jump-btns'); jb.innerHTML = '';
  if (j === c.meta.key_image_index && c.summary.top_cross_key.length > 0) {
    c.summary.top_cross_key.slice(0, 6).forEach((tc, i) => {
      const b = document.createElement('button');
      b.className = 'px-1.5 py-0.5 rounded border border-[var(--border)] bg-[var(--card)] hover:border-cyan-500 text-[10px] font-mono';
      b.textContent = `(${tc.yx[0]},${tc.yx[1]}) ${(tc.ret_vit*100).toFixed(0)}%`;
      b.onclick = () => { state.selYX = [...tc.yx]; renderDualCanvases(); };
      jb.appendChild(b);
    });
  } else {
    jb.innerHTML = '<span class="text-[10px] text-[var(--muted-foreground)]">切到关键图可一键跳转高保留替换位</span>';
  }
}

function renderDualCanvases() {
  const c = DATA[state.caseId], j = state.imgPos;
  const dec = getDec(state.caseId, j);
  getImg(state.caseId, j, img => {
    let syncL = null, syncR = null;
    if (state.syncScale) {
      if (state.rightMode === 'ig_kept' || state.rightMode === 'ig_inv') {
        syncR = Math.max(dec.ig_kept.scale, dec.ig_inv.scale, 1e-6);
      } else if (state.rightMode === 'full_via_kept' || state.rightMode === 'full_via_repl') {
        syncR = Math.max(dec.full_via_kept.scale, dec.full_via_repl.scale, 1e-6);
      }
    }
    const lc = document.getElementById('left-canvas'), rc = document.getElementById('right-canvas');
    drawGridCanvas(lc, img, dec[state.leftMode], dec, state.leftMode, state.alpha, syncL, state.hlCross, state.selYX);
    drawGridCanvas(rc, img, dec[state.rightMode], dec, state.rightMode, state.alpha, syncR, state.hlCross, state.selYX);

    document.getElementById('left-caption').textContent = `${c.thumbnails[j].role} · ${LEFT_MODES.find(x=>x[0]===state.leftMode)[1]}`;
    document.getElementById('right-caption').textContent = `${c.thumbnails[j].role} · ${RIGHT_MODES.find(x=>x[0]===state.rightMode)[1]}`;

    const bindClick = (cvs) => {
      cvs.onclick = (e) => {
        const rect = cvs.getBoundingClientRect();
        const [hp, wp] = c.thumbnails[j].patch_hw;
        const gx = Math.min(wp - 1, Math.max(0, Math.floor((e.clientX - rect.left) / rect.width * wp)));
        const gy = Math.min(hp - 1, Math.max(0, Math.floor((e.clientY - rect.top) / rect.height * hp)));
        state.selYX = [gy, gx];
        renderDualCanvases();
      };
    };
    bindClick(lc); bindClick(rc);
    updateInspector();
  });
}

function drawGroupedBar(canvasId, groups, refLine) {
  const cvs = document.getElementById(canvasId), ctx = cvs.getContext('2d');
  const W = cvs.width, H = cvs.height;
  ctx.clearRect(0, 0, W, H);
  const pad = { l: 42, r: 12, t: 22, b: 36 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  let ymin = Infinity, ymax = -Infinity;
  groups.forEach(g => g.vals.forEach(v => { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); }));
  if (refLine !== null) { ymin = Math.min(ymin, refLine); ymax = Math.max(ymax, refLine); }
  if (ymin > 0) ymin = 0;
  const span = Math.max(ymax - ymin, 1e-6);
  ymin -= span * 0.08; ymax += span * 0.14;
  const toY = v => pad.t + ph * (1 - (v - ymin) / (ymax - ymin));

  ctx.strokeStyle = cssVar('--border', '#cbd5e1'); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, H - pad.b); ctx.lineTo(W - pad.r, H - pad.b); ctx.stroke();
  if (refLine !== null) {
    ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = cssVar('--muted-foreground', '#94a3b8');
    ctx.beginPath(); ctx.moveTo(pad.l, toY(refLine)); ctx.lineTo(W - pad.r, toY(refLine)); ctx.stroke(); ctx.restore();
  }
  const y0 = toY(0);
  const gw = pw / groups.length, nB = groups[0].vals.length, bw = Math.min(20, (gw * 0.72) / nB);
  const colors = ['#2563eb', '#06b6d4', '#ef4444', '#8b5cf6'];
  groups.forEach((g, gi) => {
    const x0 = pad.l + gi * gw + (gw - nB * bw) / 2;
    g.vals.forEach((v, bi) => {
      const yv = toY(v);
      ctx.fillStyle = colors[bi % colors.length];
      ctx.fillRect(x0 + bi * bw, Math.min(yv, y0), bw - 2, Math.max(1, Math.abs(yv - y0)));
    });
    ctx.fillStyle = cssVar('--foreground', '#0f172a'); ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(g.label, pad.l + (gi + 0.5) * gw, H - 18);
  });
  ctx.fillStyle = cssVar('--muted-foreground', '#64748b'); ctx.font = '10px sans-serif'; ctx.textAlign = 'right';
  ctx.fillText(ymax.toFixed(1), pad.l - 4, pad.t + 6);
  ctx.fillText(ymin.toFixed(1), pad.l - 4, H - pad.b);
}

function renderAll() {
  const c = DATA[state.caseId];

  // Case buttons
  const cb = document.getElementById('case-btns'); cb.innerHTML = '';
  CASE_IDS.forEach(id => {
    const b = document.createElement('button');
    b.className = 'px-2.5 py-1 rounded text-xs border ' + (id === state.caseId ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent font-medium' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = DATA[id].meta.short_label;
    b.onclick = () => { state.caseId = id; state.imgPos = DATA[id].meta.key_image_index; state.selYX = [0, 0]; renderAll(); };
    cb.appendChild(b);
  });

  // Image tabs
  const it = document.getElementById('img-tabs'); it.innerHTML = '';
  c.thumbnails.forEach((th, j) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (j === state.imgPos ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = th.role + (j === c.meta.key_image_index ? ' *' : '');
    b.onclick = () => { state.imgPos = j; state.selYX = [0, 0]; renderAll(); };
    it.appendChild(b);
  });

  document.getElementById('meta-title').textContent = `${c.meta.short_label} · ${c.meta.task} (Gold=${c.meta.reordered_gold}, 竞品=${c.meta.runner_up})`;
  document.getElementById('meta-prompt').textContent = c.meta.reordered_prompt;

  const ev = c.meta.cond_eval, sm = c.summary;
  const kpis = [
    ['Margin Full->Kept', `${ev.full.margin.toFixed(2)} -> ${ev.kept.margin.toFixed(2)}`, `Inv=${ev.inv.margin.toFixed(2)}`],
    ['ViT 信息保留率', `留 ${(sm.kept_seat_ret_vit_mean*100).toFixed(1)}% / 替 ${(sm.repl_seat_ret_vit_mean*100).toFixed(1)}%`, '替换位仍保留高占比'],
    ['Jacobian↔遮挡 r', `Post=${sm.r_post_occ_key.toFixed(2)}`, `ViT=${sm.r_vit_occ_key.toFixed(2)}`],
    ['跨位信息保留块', `${sm.cross_seat_patches} 个`, '座位被删但>=40%信息保留'],
  ];
  document.getElementById('kpi-pills').innerHTML = kpis.map(([t, v, s]) =>
    `<div class="bg-[var(--background)] border border-[var(--border)] rounded p-2"><div class="text-[10px] text-[var(--muted-foreground)]">${t}</div><div class="font-bold text-xs">${v}</div><div class="text-[10px] text-[var(--muted-foreground)]">${s}</div></div>`
  ).join('');

  // Mode buttons
  const lm = document.getElementById('left-modes'); lm.innerHTML = '';
  LEFT_MODES.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-[11px] border ' + (k === state.leftMode ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.leftMode = k; renderAll(); };
    lm.appendChild(b);
  });
  const rm = document.getElementById('right-modes'); rm.innerHTML = '';
  RIGHT_MODES.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-[11px] border ' + (k === state.rightMode ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.rightMode = k; renderAll(); };
    rm.appendChild(b);
  });

  renderDualCanvases();

  drawGroupedBar('chart-ret', CASE_IDS.map(id => ({
    label: DATA[id].meta.short_label.split(' ')[0],
    vals: [
      DATA[id].summary.kept_seat_ret_vit_mean * 100,
      DATA[id].summary.repl_seat_ret_vit_mean * 100,
      DATA[id].summary.kept_seat_ret_post_mean * 100,
      DATA[id].summary.repl_seat_ret_post_mean * 100,
    ]
  })), 50);

  drawGroupedBar('chart-ig', CASE_IDS.map(id => {
    const s = DATA[id].summary;
    return {
      label: DATA[id].meta.short_label.split(' ')[0],
      vals: [s.ig_kept_pos_sum - s.ig_kept_neg_sum, s.ig_inv_pos_sum - s.ig_inv_neg_sum, s.ig_kept_pos_sum, -s.ig_inv_neg_sum]
    };
  }), 0);

  const tb = document.getElementById('summary-tbody'); tb.innerHTML = '';
  CASE_IDS.forEach(id => {
    const d = DATA[id], e = d.meta.cond_eval, s = d.summary;
    const tr = document.createElement('tr');
    tr.className = 'border-b border-[var(--border)] cursor-pointer hover:bg-[var(--background)] ' + (id === state.caseId ? 'bg-[var(--primary)]/10 font-medium' : '');
    tr.innerHTML = `
      <td class="py-1.5 px-2">${d.meta.short_label}</td>
      <td class="py-1.5 px-2 font-mono">${e.full.margin.toFixed(2)} -> ${e.kept.margin.toFixed(2)} / ${e.inv.margin.toFixed(2)}</td>
      <td class="py-1.5 px-2 font-mono">${(s.kept_seat_ret_vit_mean*100).toFixed(1)}% / ${(s.repl_seat_ret_vit_mean*100).toFixed(1)}%</td>
      <td class="py-1.5 px-2 font-mono">${(s.kept_seat_ret_post_mean*100).toFixed(1)}% / ${(s.repl_seat_ret_post_mean*100).toFixed(1)}%</td>
      <td class="py-1.5 px-2 font-mono">+${s.ig_kept_pos_sum.toFixed(1)} / ${s.ig_inv_neg_sum.toFixed(1)} (${((s.via_kept_energy_share||0)*100).toFixed(0)}%)</td>
      <td class="py-1.5 px-2 font-mono">${s.r_post_occ_key.toFixed(2)} / ${s.r_vit_occ_key.toFixed(2)}</td>
      <td class="py-1.5 px-2 font-mono">${s.cross_seat_patches}</td>
    `;
    tr.onclick = () => { state.caseId = id; state.imgPos = d.meta.key_image_index; state.selYX = [0, 0]; renderAll(); };
    tb.appendChild(tr);
  });
}

document.getElementById('alpha-slider').oninput = (e) => {
  state.alpha = Number(e.target.value) / 100.0;
  document.getElementById('alpha-val').textContent = e.target.value + '%';
  renderDualCanvases();
};
document.getElementById('sync-scale').onchange = (e) => { state.syncScale = e.target.checked; renderDualCanvases(); };
document.getElementById('hl-cross').onchange = (e) => { state.hlCross = e.target.checked; renderDualCanvases(); };

state.imgPos = DATA[state.caseId].meta.key_image_index;
renderAll();
</script>
</body>
</html>
"""


def main():
    data = json.loads((OUT / 'carried_info_data.json').read_text())
    cases_list = [data[cid] for cid in CASE_IDS]
    for c in cases_list:
        out_p = OUT / f'ci_case_{c["meta"]["cid"]}.png'
        print(f'Rendering {out_p}...', flush=True)
        render_case_figure(c, out_p)
    print('Rendering ci_overview.png...', flush=True)
    render_overview(cases_list, OUT / 'ci_overview.png')
    out_html = OUT / 'carried_info_explorer.html'
    out_html.write_text(HTML_TEMPLATE.replace('__CARRIED_JSON__', json.dumps(data, ensure_ascii=False)), encoding='utf-8')
    print(f'Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB)', flush=True)


if __name__ == '__main__':
    main()
