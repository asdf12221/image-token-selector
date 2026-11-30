"""Render multi-layer visual vocab lens & 3-way open-ended caption PNGs + HTML."""
import base64
import io
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
OUT = REPO / 'results/semantic-decoding-20261129'
FONT_PATH = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'

FONT_PROP = font_manager.FontProperties(fname=FONT_PATH)
font_manager.fontManager.addfont(FONT_PATH)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [FONT_PROP.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

LAYERS = ['0', '15', '23', '27', '31']
LAYER_LABELS = ['L0(Proj)', 'L15', 'L23', 'L27', 'L31']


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


def pick_plot_keywords(case):
    """Pick 2-3 highest-contrast keywords across layers for clean line plotting."""
    kws = case['keywords']
    v_full = case['vocab_lens']['full']['27']
    v_kept = case['vocab_lens']['kept']['27']
    # Score keywords by difference between high-kept and low-kept or kept vs full
    diffs = []
    for i, kw in enumerate(kws):
        score = abs(v_full['kw_high_mean'][i] - v_full['kw_low_mean'][i]) + abs(v_kept['kw_low_mean'][i] - v_full['kw_low_mean'][i])
        diffs.append((score, i, kw))
    diffs.sort(reverse=True)
    return [(i, kw) for _, i, kw in diffs[:3]]


def render_case_figure(case, out_path):
    row_idx = case['row_index']
    gh, gw = case['key_group_hw']
    pil_img = Image.open(find_image_path(case['key_image_rel_path'])).convert('RGB')
    w_img, h_img = pil_img.size
    m3 = case['margins_3way']

    fig = plt.figure(figsize=(19.2, 13.0), dpi=180, facecolor='white')
    outer = gridspec.GridSpec(
        3, 1, figure=fig,
        height_ratios=[0.70, 3.25, 2.55],
        hspace=0.28, top=0.955, bottom=0.045, left=0.04, right=0.975,
    )

    # Header
    ax_h = fig.add_subplot(outer[0])
    ax_h.axis('off')
    def fmt_m(name, key):
        c = m3[key]
        mark = '对' if c['correct'] else '错'
        return f'{name}: {c["pred_letter"]}({mark}, margin={c["margin"]:+.2f})'
    m_line = '   |   '.join([
        fmt_m('原图 Full', 'full'),
        fmt_m('选中50%+均值 Kept', 'kept'),
        fmt_m('反事实仅留替换50% Inv', 'inv'),
    ])
    ax_h.text(
        0.0, 0.85,
        f'SpinBench 题 #{row_idx} [{case["task"]}]  ·  语义解码: 词表投影 (Visual Logit Lens) + 3路开放描述对照  ·  换序答案: {case["reordered_gold"]}',
        fontsize=13.5, fontweight='bold', color='#0f172a', va='top',
    )
    ax_h.text(0.0, 0.30, f'3路末层判别对比 ->  {m_line}', fontsize=10.5, fontweight='bold', color='#334155', va='top')

    # Row 1: 3 columns (Spatial Vocab Overlay, Keyword Trajectory, Top Pos vs Top Neg Vocab Table)
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.15, 1.05, 1.35], wspace=0.20)

    # Col 1: Key image with Top-4 Pos (red) & Top-4 Neg (blue) L27 Top-1 vocab pills
    ax1 = fig.add_subplot(gs1[0])
    dim_arr = 0.72 * (np.asarray(pil_img, dtype=np.float32) / 255.0) + 0.28 * 1.0
    ax1.imshow(dim_arr)
    v27_full = case['vocab_lens']['full']['27']['per_token_top6']
    v27_kept = case['vocab_lens']['kept']['27']['per_token_top6']
    v27_inv = case['vocab_lens']['inv']['27']['per_token_top6']

    def draw_group_box(gidx, edge_col, tag_prefix):
        gy, gx = divmod(gidx, gw)
        x0, x1 = gx * w_img / gw, (gx + 1) * w_img / gw
        y0, y1 = gy * h_img / gh, (gy + 1) * h_img / gh
        rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=edge_col, linewidth=2.2)
        ax1.add_patch(rect)
        w_top = v27_full[gidx][0][0] if v27_full[gidx] else '?'
        ax1.text(
            (x0 + x1) / 2, (y0 + y1) / 2, f'{tag_prefix}:{w_top[:10]}',
            ha='center', va='center', fontsize=7.5, fontweight='bold', color='white',
            bbox=dict(boxstyle='round,pad=0.18', facecolor=edge_col, edgecolor='none', alpha=0.88),
        )

    for rank, gidx in enumerate(case['top_pos_groups'][:4]):
        draw_group_box(gidx, '#dc2626', f'+{rank+1}')
    for rank, gidx in enumerate(case['top_neg_groups'][:4]):
        draw_group_box(gidx, '#2563eb', f'-{rank+1}')
    ax1.set_title(f'1. 关键图 L27 词表 Top-1 投影\n(红=+IG保留组, 蓝=-IG被替换组, {gh}×{gw})', fontsize=10, fontweight='bold', pad=6)
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Col 2: Task Keyword Logit Trajectory across L0..L31
    ax2 = fig.add_subplot(gs1[1])
    picked = pick_plot_keywords(case)
    x_pos = np.arange(len(LAYERS))
    palette = ['#dc2626', '#2563eb', '#059669']
    for ci, (ki, kw) in enumerate(picked):
        col = palette[ci % len(palette)]
        ys_full_hi = [case['vocab_lens']['full'][l]['kw_high_mean'][ki] for l in LAYERS]
        ys_full_lo = [case['vocab_lens']['full'][l]['kw_low_mean'][ki] for l in LAYERS]
        ys_kept_lo = [case['vocab_lens']['kept'][l]['kw_low_mean'][ki] for l in LAYERS]
        ax2.plot(x_pos, ys_full_hi, color=col, ls='-', marker='o', lw=2.0, label=f'"{kw}" 保留组(原)')
        ax2.plot(x_pos, ys_full_lo, color=col, ls='--', marker='x', lw=1.5, alpha=0.8, label=f'"{kw}" 替换组(原)')
        ax2.plot(x_pos, ys_kept_lo, color=col, ls=':', marker='s', lw=1.6, alpha=0.85, label=f'"{kw}" 替换组(均值后)')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(LAYER_LABELS, fontsize=8.5)
    ax2.set_title('2. 关键词在视觉 token 中的跨层 Logit 变化', fontsize=10, fontweight='bold', pad=6)
    ax2.set_ylabel('平均 Vocab Logit', fontsize=9)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.2, ncol=2, loc='best')

    # Col 3: Top Pos vs Top Neg Vocab Table + Entropy stats at L27 & L31
    ax3 = fig.add_subplot(gs1[2])
    ax3.axis('off')
    ax3.set_title('3. 词表投影对照 (L27) & 词表熵', fontsize=10, fontweight='bold', pad=6)
    lines = []
    ent_f = case['vocab_lens']['full']['31']
    ent_k = case['vocab_lens']['kept']['31']
    lines.append(
        f'L31 词表熵: 保留组 {ent_f["entropy_high_mean"]:.2f} -> {ent_k["entropy_high_mean"]:.2f} | '
        f'替换组 {ent_f["entropy_low_mean"]:.2f} -> {ent_k["entropy_low_mean"]:.2f}'
    )
    lines.append('--- [正IG 保留组 Top-4] (Full -> Kept后) ---')
    for rank, gidx in enumerate(case['top_pos_groups'][:4]):
        gy, gx = divmod(gidx, gw)
        wf = ', '.join(x[0] for x in v27_full[gidx][:3])
        wk = ', '.join(x[0] for x in v27_kept[gidx][:3])
        lines.append(f'  +{rank+1} ({gy},{gx}): [{wf}] -> [{wk}]')
    lines.append('--- [负IG 被替换组 Top-4] (Full -> 均值后 | Inv反事实) ---')
    for rank, gidx in enumerate(case['top_neg_groups'][:4]):
        gy, gx = divmod(gidx, gw)
        wf = ', '.join(x[0] for x in v27_full[gidx][:3])
        wk = ', '.join(x[0] for x in v27_kept[gidx][:3])
        wi = ', '.join(x[0] for x in v27_inv[gidx][:3])
        lines.append(f'  -{rank+1} ({gy},{gx}): [{wf}] -> [{wk}] | Inv:[{wi}]')
    lines.append('--- L31 高频词汇总 (Full 保留组 vs 替换组) ---')
    hi_top = ', '.join(f'{w}({c})' for w, c in case['vocab_lens']['full']['31']['top1_freq_high'][:5])
    lo_top = ', '.join(f'{w}({c})' for w, c in case['vocab_lens']['full']['31']['top1_freq_low'][:5])
    lines.append(f'  保留组: {hi_top}')
    lines.append(f'  替换组: {lo_top}')
    ax3.text(
        0.01, 0.96, '\n'.join(lines),
        va='top', ha='left', fontsize=8.3, color='#0f172a',
        bbox=dict(boxstyle='round,pad=0.45', facecolor='#f8fafc', edgecolor='#cbd5e1'),
        transform=ax3.transAxes,
    )

    # Row 2: 3-Way Open-Ended Caption Cards
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.14)
    caps = case['captions']
    jac = case['caption_jaccard_vs_full']
    card_specs = [
        ('full', f'A. 原图 (Full) 开放描述  [L31 margin={m3["full"]["margin"]:+.2f}]', '#1d4ed8', '#eff6ff'),
        ('kept', f'B. 主线: 选中50%+均值 (Kept)  [L31={m3["kept"]["margin"]:+.2f}, Jaccard={jac["kept"]:.2f}]', '#b91c1c', '#fef2f2'),
        ('inv', f'C. 反事实: 仅留替换50% (Inv)  [L31={m3["inv"]["margin"]:+.2f}, Jaccard={jac["inv"]:.2f}]', '#6d28d9', '#f5f3ff'),
    ]
    for ci, (ckey, title, border_c, bg_c) in enumerate(card_specs):
        ax = fig.add_subplot(gs2[ci])
        ax.axis('off')
        wrapped = '\n'.join(textwrap.wrap(caps[ckey], width=62)[:13])
        ax.text(
            0.0, 0.98, title, fontsize=9.8, fontweight='bold', color=border_c, va='top', transform=ax.transAxes,
        )
        ax.text(
            0.0, 0.87, wrapped, fontsize=8.8, color='#1e293b', va='top', ha='left',
            linespacing=1.35, transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.5', facecolor=bg_c, edgecolor=border_c, linewidth=1.3),
        )

    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_overview(cases_list, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180, facecolor='white')
    labels = [f'#{c["row_index"]}\n{"(反例)" if c["row_index"] == 1291 else ""}' for c in cases_list]
    x = np.arange(len(cases_list))
    w = 0.25

    m_full = [c['margins_3way']['full']['margin'] for c in cases_list]
    m_kept = [c['margins_3way']['kept']['margin'] for c in cases_list]
    m_inv = [c['margins_3way']['inv']['margin'] for c in cases_list]

    axes[0].bar(x - w, m_full, w, color='#3b82f6', label='原图 Full')
    axes[0].bar(x, m_kept, w, color='#ef4444', label='选中50%+均值 Kept')
    axes[0].bar(x + w, m_inv, w, color='#8b5cf6', label='反事实仅留替换50% Inv')
    axes[0].axhline(0.0, ls=':', lw=1.2, color='#0f172a')
    axes[0].set_title('1. 三路换序 L31 决策 Margin 对比', fontsize=10.8, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel('Δ logit (gold - best foil)')
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(fontsize=8)

    ent_full_lo = [c['vocab_lens']['full']['31']['entropy_low_mean'] for c in cases_list]
    ent_kept_lo = [c['vocab_lens']['kept']['31']['entropy_low_mean'] for c in cases_list]
    ent_kept_hi = [c['vocab_lens']['kept']['31']['entropy_high_mean'] for c in cases_list]
    axes[1].bar(x - w, ent_full_lo, w, color='#64748b', label='替换组 (替换前)')
    axes[1].bar(x, ent_kept_lo, w, color='#f59e0b', label='替换组 (均值替换后)')
    axes[1].bar(x + w, ent_kept_hi, w, color='#10b981', label='保留组 (均值替换后)')
    axes[1].set_title('2. L31 视觉 token 词表投影熵对比', fontsize=10.8, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel('Vocab Softmax Entropy')
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(fontsize=8)

    jac_kept = [c['caption_jaccard_vs_full']['kept'] * 100 for c in cases_list]
    jac_inv = [c['caption_jaccard_vs_full']['inv'] * 100 for c in cases_list]
    w2 = 0.34
    axes[2].bar(x - w2 / 2, jac_kept, w2, color='#ef4444', label='Kept-50% vs Full')
    axes[2].bar(x + w2 / 2, jac_inv, w2, color='#8b5cf6', label='Replaced-50% Inv vs Full')
    for xi, (jk, ji) in enumerate(zip(jac_kept, jac_inv)):
        axes[2].text(xi - w2 / 2, jk + 1.2, f'{jk:.0f}%', ha='center', fontsize=8)
        axes[2].text(xi + w2 / 2, ji + 1.2, f'{ji:.0f}%', ha='center', fontsize=8)
    axes[2].set_title('3. 开放式描述与原图的词汇重合度 (%)', fontsize=10.8, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=9)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel('Word Jaccard (%)')
    axes[2].grid(axis='y', alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.suptitle('语义解码总览：三路判别 Margin、词表投影熵与开放描述保真度', fontsize=13, fontweight='bold', y=0.98)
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
    return base64.b64encode(buf.getvalue()).decode('ascii')


def build_html(data, out_path):
    bundle = {}
    for rk, c in data.items():
        bundle[rk] = {**c, 'thumb_b64': make_thumbnail_b64(c['key_image_rel_path'])}
    bundle_json = json.dumps(bundle, ensure_ascii=False)

    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>语义解码交互浏览器 · 词表投影 &amp; Patch-to-Text</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 md:p-6">
<div class="max-w-7xl mx-auto space-y-4">
  <header class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div>
      <h1 class="text-lg font-semibold">语义解码浏览器：Visual Vocab Lens + 三路 Patch-to-Text 描述对比</h1>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">悬停/点击关键图上的任意 2×2 视觉 token，对比原图 (Full)、选中50%+均值 (Kept) 与反事实仅留替换50% (Inv) 的词表概念与生成描述</p>
    </div>
    <div id="case-tabs" class="flex flex-wrap gap-1.5"></div>
  </header>

  <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
    <div class="flex items-center gap-1.5">
      <span class="text-[var(--muted-foreground)]">Decoder层:</span>
      <div id="layer-tabs" class="flex flex-wrap gap-1"></div>
    </div>
    <div class="flex items-center gap-1.5">
      <span class="text-[var(--muted-foreground)]">条件:</span>
      <div id="cond-tabs" class="flex flex-wrap gap-1"></div>
    </div>
    <div class="flex items-center gap-1.5">
      <span class="text-[var(--muted-foreground)]">热图叠加:</span>
      <select id="overlay-sel" class="bg-[var(--background)] border border-[var(--border)] rounded px-2 py-1 text-xs"></select>
    </div>
    <span id="margin-pill" class="ml-auto font-mono px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)]"></span>
  </section>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
    <section class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
      <div class="flex items-center justify-between text-xs">
        <span class="font-semibold">关键图词表空间叠加 (点击/悬停 2×2 单元)</span>
        <span id="grid-info" class="font-mono text-[var(--muted-foreground)]"></span>
      </div>
      <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
        <canvas id="img-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
      </div>
      <div id="token-vocab-box" class="text-xs font-mono bg-[var(--background)] border border-[var(--border)] rounded p-2.5 space-y-1"></div>
    </section>

    <section class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-3">
      <div>
        <h2 class="text-xs font-semibold mb-1">关键词在 Visual Logit Lens 中的跨层轨迹 (选择上方热图关键词即可切换)</h2>
        <canvas id="kw-chart" width="600" height="200" class="w-full"></canvas>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs pt-2 border-t border-[var(--border)]">
        <div class="bg-[var(--background)] border border-[var(--border)] rounded p-2">
          <div class="font-semibold text-rose-400 mb-1">High-Kept 组 Top-1 高频词</div>
          <div id="freq-high" class="font-mono text-[var(--muted-foreground)]"></div>
        </div>
        <div class="bg-[var(--background)] border border-[var(--border)] rounded p-2">
          <div class="font-semibold text-blue-400 mb-1">Low-Kept (被替换) 组 Top-1 高频词</div>
          <div id="freq-low" class="font-mono text-[var(--muted-foreground)]"></div>
        </div>
      </div>
    </section>
  </div>

  <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">
    <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
      <span class="font-semibold">三路开放式 Patch-to-Text 生成描述对照 (无选项提示词)</span>
      <span id="open-prompt-lbl" class="text-[var(--muted-foreground)]"></span>
    </div>
    <div id="caption-cards" class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs"></div>
  </section>
</div>

<script>
const DATA = __BUNDLE_JSON__;
const CASE_IDS = ['1830', '2530', '297', '2419', '1291'];
const LAYERS = ['0', '15', '23', '27', '31'];
const CONDS = [['full', '原图 Full'], ['kept', '选中50%+均值 Kept'], ['inv', '反事实仅留替换50% Inv']];

let state = { caseId: '1830', layer: '27', cond: 'full', overlay: 'kept_frac', selG: 0 };
let loadedImg = null;

function cssVar(name, fb) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fb;
}
function curCase() { return DATA[state.caseId]; }
function decodeSigned(d) {
  const bin = atob(d.b64), out = new Float32Array(bin.length), s = d.scale;
  for (let i = 0; i < bin.length; i++) out[i] = ((bin.charCodeAt(i) - 128) / 127.0) * s;
  return out;
}
function diverging(t) {
  t = Math.max(-1, Math.min(1, t));
  if (t >= 0) return [245, Math.round(245*(1-0.85*t)), Math.round(245*(1-0.85*t))];
  const u = -t; return [Math.round(245*(1-0.85*u)), Math.round(245*(1-0.55*u)), 245];
}
function magma(t) {
  const stops = [[0,0,4],[59,15,112],[140,41,129],[222,73,104],[254,159,109],[252,253,191]];
  t = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(Math.floor(t), stops.length - 2), f = t - i;
  return [0,1,2].map(k => Math.round(stops[i][k] + f * (stops[i+1][k] - stops[i][k])));
}

function renderTabs() {
  const ct = document.getElementById('case-tabs'); ct.innerHTML = '';
  CASE_IDS.forEach(id => {
    const b = document.createElement('button');
    b.className = 'px-2.5 py-1 rounded text-xs font-medium border ' + (id===state.caseId ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--card)] border-[var(--border)]');
    b.textContent = '#' + id + (id==='1291' ? ' (反例)' : '');
    b.onclick = () => { state.caseId = id; state.overlay = 'kept_frac'; state.selG = DATA[id].top_pos_groups[0] || 0; loadAll(); };
    ct.appendChild(b);
  });

  const lt = document.getElementById('layer-tabs'); lt.innerHTML = '';
  LAYERS.forEach(l => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (l===state.layer ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = l === '0' ? 'L0(Proj)' : 'L' + l;
    b.onclick = () => { state.layer = l; renderTabs(); drawAll(); };
    lt.appendChild(b);
  });

  const condt = document.getElementById('cond-tabs'); condt.innerHTML = '';
  CONDS.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (k===state.cond ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.cond = k; renderTabs(); drawAll(); };
    condt.appendChild(b);
  });

  const c = curCase();
  const sel = document.getElementById('overlay-sel'); sel.innerHTML = '';
  const opts = [['kept_frac', '保留比例 (kept_frac)'], ['pre_ig', '组 Pre-IG 分数']];
  c.keywords.forEach(kw => opts.push(['kw:' + kw, '词表 Logit: "' + kw + '"']));
  opts.forEach(([val, txt]) => {
    const o = document.createElement('option'); o.value = val; o.textContent = txt; sel.appendChild(o);
  });
  sel.value = state.overlay;

  const m3 = c.margins_3way;
  document.getElementById('margin-pill').textContent =
    `L31 Margin -> Full:${m3.full.margin>=0?'+':''}${m3.full.margin.toFixed(2)} | Kept:${m3.kept.margin>=0?'+':''}${m3.kept.margin.toFixed(2)} | Inv:${m3.inv.margin>=0?'+':''}${m3.inv.margin.toFixed(2)}`;
}

function drawCanvas() {
  if (!loadedImg) return;
  const c = curCase();
  const [gh, gw] = c.key_group_hw;
  const canvas = document.getElementById('img-canvas');
  const scale = Math.min(440 / loadedImg.width, 300 / loadedImg.height);
  const W = Math.max(120, Math.round(loadedImg.width * scale));
  const H = Math.max(120, Math.round(loadedImg.height * scale));
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(loadedImg, 0, 0, W, H);

  let arr = new Float32Array(gh * gw);
  let isSigned = true;
  if (state.overlay === 'kept_frac') {
    isSigned = false;
    c.kept_frac_grid.flat().forEach((v, i) => arr[i] = v);
  } else if (state.overlay === 'pre_ig') {
    c.group_pre_ig_grid.flat().forEach((v, i) => arr[i] = v);
  } else {
    const kw = state.overlay.slice(3);
    arr = decodeSigned(c.vocab_lens[state.cond][state.layer].kw_grids[kw]);
  }
  let vmax = 1e-8;
  for (let i = 0; i < arr.length; i++) vmax = Math.max(vmax, isSigned ? Math.abs(arr[i]) : arr[i]);
  const imgData = ctx.getImageData(0, 0, W, H), px = imgData.data, a = 0.58;
  for (let y = 0; y < H; y++) {
    const gy = Math.min(gh - 1, Math.floor(y * gh / H));
    for (let x = 0; x < W; x++) {
      const gx = Math.min(gw - 1, Math.floor(x * gw / W));
      const v = arr[gy * gw + gx];
      const rgb = isSigned ? diverging(v / vmax) : magma(v / vmax);
      const p = (y * W + x) * 4;
      px[p] = Math.round((1-a)*px[p] + a*rgb[0]);
      px[p+1] = Math.round((1-a)*px[p+1] + a*rgb[1]);
      px[p+2] = Math.round((1-a)*px[p+2] + a*rgb[2]);
    }
  }
  ctx.putImageData(imgData, 0, 0);

  const gy = Math.floor(state.selG / gw), gx = state.selG % gw;
  ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5;
  ctx.strokeRect(gx * W / gw, gy * H / gh, W / gw, H / gh);
  document.getElementById('grid-info').textContent = `2×2 组网格 ${gh}×${gw}`;
  updateTokenBox();
}

function updateTokenBox() {
  const c = curCase();
  const [gh, gw] = c.key_group_hw;
  const g = state.selG, gy = Math.floor(g / gw), gx = g % gw;
  const kf = c.kept_frac_grid[gy][gx];
  const ig = c.group_pre_ig_grid[gy][gx];
  const fmt = cond => (c.vocab_lens[cond][state.layer].per_token_top6[g] || []).map(([w, l]) => `${w}(${l})`).join(' · ');
  document.getElementById('token-vocab-box').innerHTML =
    `<div class="font-semibold mb-1">组 (${gy}, ${gx}) | kept_frac=${kf.toFixed(2)} | 组Pre-IG=${ig>=0?'+':''}${ig.toFixed(3)} | Layer ${state.layer}</div>` +
    `<div><span class="text-blue-400">原图 Full:</span> ${fmt('full')}</div>` +
    `<div><span class="text-rose-400">均值 Kept:</span> ${fmt('kept')}</div>` +
    `<div><span class="text-purple-400">仅替换 Inv:</span> ${fmt('inv')}</div>`;
}

function drawKwChart() {
  const c = curCase();
  const canvas = document.getElementById('kw-chart');
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const fg = cssVar('--foreground', '#e2e8f0'), muted = cssVar('--muted-foreground', '#94a3b8'), border = cssVar('--border', '#334155');
  const kw = state.overlay.startsWith('kw:') ? state.overlay.slice(3) : c.keywords[0];
  const ki = c.keywords.indexOf(kw);
  const s1 = LAYERS.map(l => c.vocab_lens.full[l].kw_high_mean[ki]);
  const s2 = LAYERS.map(l => c.vocab_lens.full[l].kw_low_mean[ki]);
  const s3 = LAYERS.map(l => c.vocab_lens.kept[l].kw_low_mean[ki]);
  const s4 = LAYERS.map(l => c.vocab_lens.inv[l].kw_high_mean[ki]);
  const all = [...s1, ...s2, ...s3, ...s4];
  let yMin = Math.min(...all), yMax = Math.max(...all);
  const span = Math.max(yMax - yMin, 0.5); yMin -= 0.12*span; yMax += 0.12*span;
  const pad = {l:44, r:18, t:22, b:24};
  const px = i => pad.l + i / (LAYERS.length - 1) * (W - pad.l - pad.r);
  const py = v => H - pad.b - (v - yMin) / (yMax - yMin) * (H - pad.t - pad.b);

  ctx.strokeStyle = border; ctx.font = '10px monospace'; ctx.fillStyle = muted;
  for (let k = 0; k <= 3; k++) {
    const v = yMin + (yMax - yMin) * k / 3;
    ctx.beginPath(); ctx.moveTo(pad.l, py(v)); ctx.lineTo(W-pad.r, py(v)); ctx.stroke();
    ctx.fillText(v.toFixed(1), 6, py(v)+3);
  }
  LAYERS.forEach((l, i) => ctx.fillText(l==='0'?'L0':'L'+l, px(i)-8, H-7));

  const series = [
    [s1, '#ef4444', [], '保留组(Full)'],
    [s2, '#3b82f6', [5,4], '替换组(Full)'],
    [s3, '#f59e0b', [2,3], '替换组(Kept均值后)'],
    [s4, '#a855f7', [6,2], '保留组(Inv均值后)'],
  ];
  series.forEach(([ys, col, dash, lbl], idx) => {
    ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = col; ctx.lineWidth = 2;
    ctx.beginPath(); ys.forEach((v, i) => i===0 ? ctx.moveTo(px(i), py(v)) : ctx.lineTo(px(i), py(v)));
    ctx.stroke(); ctx.restore();
    ctx.fillStyle = col; ctx.fillText(`● "${kw}" ${lbl}`, pad.l + idx*132, 13);
  });

  const ldata = c.vocab_lens[state.cond][state.layer];
  document.getElementById('freq-high').textContent = ldata.top1_freq_high.map(([w,n]) => `${w}(${n})`).join(', ');
  document.getElementById('freq-low').textContent = ldata.top1_freq_low.map(([w,n]) => `${w}(${n})`).join(', ');
}

function renderCaptions() {
  const c = curCase();
  document.getElementById('open-prompt-lbl').textContent = '开放提示词: ' + c.open_prompt.replace(/<image>/g, '[图]').replace(/\\n/g, ' ');
  const cc = document.getElementById('caption-cards'); cc.innerHTML = '';
  const kws = c.keywords;
  const hiText = txt => {
    let out = txt.replace(/</g, '&lt;').replace(/>/g, '&gt;');
    kws.forEach(kw => {
      out = out.replace(new RegExp(`\\\\b(${kw}[a-z]*)\\\\b`, 'gi'), '<mark class="bg-amber-500/25 text-[var(--foreground)] px-0.5 rounded font-medium">$1</mark>');
    });
    return out;
  };
  const specs = [
    ['full', '原图 (Full)', 'border-blue-500/50'],
    ['kept', `主线: 选中50%+均值 (Kept, Jaccard=${c.caption_jaccard_vs_full.kept.toFixed(2)})`, 'border-rose-500/50'],
    ['inv', `反事实: 仅留替换50% (Inv, Jaccard=${c.caption_jaccard_vs_full.inv.toFixed(2)})`, 'border-purple-500/50'],
  ];
  specs.forEach(([k, title, bcls]) => {
    const div = document.createElement('div');
    div.className = `bg-[var(--background)] border ${bcls} rounded p-2.5 space-y-1.5`;
    div.innerHTML = `<div class="font-semibold">${title}</div><div class="leading-relaxed">${hiText(c.captions[k])}</div>`;
    cc.appendChild(div);
  });
}

function drawAll() {
  drawCanvas();
  drawKwChart();
  renderCaptions();
}

function loadAll() {
  renderTabs();
  const img = new Image();
  img.onload = () => { loadedImg = img; drawAll(); };
  img.src = 'data:image/jpeg;base64,' + curCase().thumb_b64;
}

document.getElementById('overlay-sel').onchange = e => { state.overlay = e.target.value; drawAll(); };
document.getElementById('img-canvas').onclick = e => {
  const rect = e.target.getBoundingClientRect(), [gh, gw] = curCase().key_group_hw;
  const gx = Math.min(gw-1, Math.max(0, Math.floor((e.clientX-rect.left)/rect.width*gw)));
  const gy = Math.min(gh-1, Math.max(0, Math.floor((e.clientY-rect.top)/rect.height*gh)));
  state.selG = gy * gw + gx;
  drawCanvas();
};
document.getElementById('img-canvas').onmousemove = e => {
  const rect = e.target.getBoundingClientRect(), [gh, gw] = curCase().key_group_hw;
  const gx = Math.min(gw-1, Math.max(0, Math.floor((e.clientX-rect.left)/rect.width*gw)));
  const gy = Math.min(gh-1, Math.max(0, Math.floor((e.clientY-rect.top)/rect.height*gh)));
  const g = gy * gw + gx;
  if (g !== state.selG) { state.selG = g; drawCanvas(); }
};
window.addEventListener('themechange', drawKwChart);
state.selG = curCase().top_pos_groups[0] || 0;
loadAll();
</script>
</body>
</html>
"""
    out_path.write_text(html_template.replace('__BUNDLE_JSON__', bundle_json), encoding='utf-8')


def main():
    data = json.loads((OUT / 'semantic_decoding_data.json').read_text())
    cases_list = [data[str(k)] for k in [1830, 2530, 297, 2419, 1291]]
    for c in cases_list:
        out_p = OUT / f'sem_case_{c["row_index"]:04d}.png'
        print(f'Rendering {out_p}...', flush=True)
        render_case_figure(c, out_p)
    print('Rendering sem_overview.png...', flush=True)
    render_overview(cases_list, OUT / 'sem_overview.png')
    print('Building semantic_decoding_explorer.html...', flush=True)
    build_html(data, OUT / 'semantic_decoding_explorer.html')
    print('Done!', flush=True)


if __name__ == '__main__':
    main()
