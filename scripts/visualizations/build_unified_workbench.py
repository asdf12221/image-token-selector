"""Merge attention, ViT mechanism, and semantic decoding data into one unified HTML workbench."""
import base64
import io
import json
from pathlib import Path
from PIL import Image

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
ATTN_JSON = REPO / 'results/interpretability-case-viz-20261129/extracted_cases.json'
VIT_JSON = REPO / 'results/vit-mechanism-viz-20261129/vit_mechanism_data.json'
SEM_JSON = REPO / 'results/semantic-decoding-20261129/semantic_decoding_data.json'
OUT_DIR = REPO / 'results/unified-workbench-20261129'

CASE_IDS = ['1830', '2530', '297', '2419', '1291']


def find_image_path(rel_path):
    p1 = RES / 'datasets/SpinBench' / rel_path
    if p1.is_file():
        return p1
    p2 = REPO / 'datasets/SpinBench' / rel_path
    if p2.is_file():
        return p2
    raise FileNotFoundError(f'Image not found: {rel_path}')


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


def make_thumbnail_b64(rel_path, max_w=320, quality=80):
    img = Image.open(find_image_path(rel_path)).convert('RGB')
    w, h = img.size
    if w > max_w:
        nh = max(1, round(h * max_w / w))
        img = img.resize((max_w, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('ascii'), img.size[0], img.size[1]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    attn_all = json.loads(ATTN_JSON.read_text())
    vit_all = json.loads(VIT_JSON.read_text())
    sem_all = json.loads(SEM_JSON.read_text())

    unified = {}
    for cid in CASE_IDS:
        ac = attn_all[cid]
        vc = vit_all[cid]
        sc = sem_all[cid]
        roles = image_roles(ac)

        thumbnails = []
        attn_imgs = []
        vit_imgs = []
        for j, (aim, vim) in enumerate(zip(ac['images'], vc['images'])):
            b64, tw, th = make_thumbnail_b64(aim['rel_path'], max_w=320, quality=80)
            thumbnails.append({
                'image_index': j,
                'role': roles[j],
                'b64': b64,
                'w': tw,
                'h': th,
                'patch_hw': aim['patch_hw'],
                'group_hw': aim['group_hw'],
            })
            attn_imgs.append({
                'pre_ig_grid': aim['pre_ig_grid'],
                'pre_kept_grid': aim['pre_kept_grid'],
                'kept_frac_grid': aim['kept_frac_grid'],
                'attn_full_grid': aim['attn_full_grid'],
                'attn_mean_grid': aim['attn_mean_grid'],
                'attn_full_layers': aim['attn_full_layers'],
                'attn_mean_layers': aim['attn_mean_layers'],
            })
            vit_imgs.append({
                'patch_ig_grid': vim['patch_ig_grid'],
                'self_ret_grid': vim['self_ret_grid'],
                'src_diff_grid': vim['src_diff_grid'],
                'rollout_matrix': vim['rollout_matrix'],
            })

        unified[cid] = {
            'meta': {
                'row_index': ac['row_index'],
                'task': ac['task'],
                'kind': ac['kind'],
                'gold_original': ac['gold_original'],
                'reordered_gold': ac['reordered_gold'],
                'letters': ac['letters'],
                'image_order': ac['image_order'],
                'key_image_index': vc['key_image_index'],
                'reordered_prompt': ac['reordered_prompt'],
                'historical_outcomes': ac['historical_outcomes'],
                'margins_3way': sc['margins_3way'],
                'chance_share': ac['chance_share'],
                'full_attn_layers': ac['full_attn_layers'],
            },
            'thumbnails': thumbnails,
            'attn': {
                'attention_routing': ac['attention_routing'],
                'logit_lens': ac['logit_lens'],
                'images': attn_imgs,
            },
            'vit': {
                'summary_stats': vc['summary_stats'],
                'cancellation': vc['cancellation'],
                'pca_var_explained': vc['pca_var_explained'],
                'pca_points': vc['pca_points'],
                'anchors': vc['anchors'],
                'vocab_probe': vc['vocab_probe'],
                'images': vit_imgs,
            },
            'sem': {
                'key_group_hw': sc['key_group_hw'],
                'kept_frac_grid': sc['kept_frac_grid'],
                'group_pre_ig_grid': sc['group_pre_ig_grid'],
                'top_pos_groups': sc['top_pos_groups'],
                'top_neg_groups': sc['top_neg_groups'],
                'keywords': sc['keywords'],
                'vocab_lens': sc['vocab_lens'],
                'open_prompt': sc['open_prompt'],
                'captions': sc['captions'],
                'caption_jaccard_vs_full': sc['caption_jaccard_vs_full'],
            },
        }

    bundle_json = json.dumps(unified, ensure_ascii=False)

    html_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Image Token Selector · 完整可解释性工作台</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased p-4 md:p-6">
<div class="max-w-7xl mx-auto space-y-4">

  <!-- Top Bar -->
  <header class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border)]">
    <div>
      <h1 class="text-lg font-semibold">Image Token Selector · 完整可解释性工作台 (Qwen3.5-9B / SpinBench)</h1>
      <p class="text-xs text-[var(--muted-foreground)] mt-0.5">融合「注意力路由与 Logit Lens」「穿透 27 层 ViT 溯源与特征抵消」「多层级词表解码与三路生成」及「跨样本总览」</p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      <div id="case-tabs" class="flex flex-wrap gap-1.5"></div>
      <button id="theme-toggle" class="hidden px-2.5 py-1 rounded text-xs border border-[var(--border)] bg-[var(--card)]">切换明/暗</button>
    </div>
  </header>

  <!-- Primary View Tabs -->
  <nav id="main-tabs" class="flex flex-wrap gap-2 border-b border-[var(--border)] pb-2.5"></nav>

  <!-- Shared Case Context & 5-Condition Scorecard (shown on Tabs 1..3) -->
  <section id="case-header-bar" class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">
    <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
      <div id="prompt-box" class="leading-relaxed max-w-4xl"></div>
      <div id="gold-pill" class="font-mono px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)]"></div>
    </div>
    <div id="scorecard-5way" class="grid grid-cols-2 md:grid-cols-5 gap-2 text-xs pt-2 border-t border-[var(--border)]"></div>
  </section>

  <!-- TAB 1: Attention & Logit Lens -->
  <div id="view-attn" class="space-y-4">
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">图像:</span><div id="t1-img-tabs" class="flex flex-wrap gap-1"></div></div>
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">层:</span><select id="t1-layer-sel" class="bg-[var(--background)] border border-[var(--border)] rounded px-2 py-1 text-xs"></select></div>
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">叠加:</span><div id="t1-mode-tabs" class="flex flex-wrap gap-1"></div></div>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">透明度</span>
        <input id="t1-alpha" type="range" min="0" max="100" value="60" class="w-20 accent-[var(--primary)]" />
        <span id="t1-alpha-val" class="font-mono w-8">60%</span>
      </label>
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input id="t1-sync-scale" type="checkbox" checked class="accent-[var(--primary)]" />
        <span>同色标 (原图/替换后)</span>
      </label>
    </section>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <section class="lg:col-span-6 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span id="t1-canvas-title" class="font-semibold"></span>
          <span id="t1-scale-info" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
          <canvas id="t1-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
        </div>
        <div id="t1-hover-readout" class="text-xs font-mono bg-[var(--background)] border border-[var(--border)] rounded px-3 py-2">
          悬停图像查看每个 2×2 token 单元的 Pre-IG 均值、kept_frac 与注意力变化…
        </div>
      </section>

      <aside class="lg:col-span-6 space-y-3">
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
            <h2 class="text-xs font-semibold">选中 token 视觉注意力占比 (kept_share)</h2>
            <canvas id="t1-chart-kept" width="320" height="165" class="w-full"></canvas>
          </div>
          <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
            <h2 class="text-xs font-semibold">末位查询视觉总注意力 (visual_mass)</h2>
            <canvas id="t1-chart-vis" width="320" height="165" class="w-full"></canvas>
          </div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
          <h2 class="text-xs font-semibold">32 层 Logit Lens 决策 Margin (gold − best foil, L0..L31)</h2>
          <canvas id="t1-chart-lens" width="660" height="210" class="w-full"></canvas>
        </div>
      </aside>
    </div>
  </div>

  <!-- TAB 2: ViT Rollout, ERF & Feature Space -->
  <div id="view-vit" class="hidden space-y-4">
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">图像:</span><div id="t2-img-tabs" class="flex flex-wrap gap-1"></div></div>
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">左图视图:</span><div id="t2-left-modes" class="flex flex-wrap gap-1"></div></div>
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">锚点快跳:</span><div id="t2-anchor-btns" class="flex flex-wrap gap-1"></div></div>
      <label class="flex items-center gap-1.5">
        <span class="text-[var(--muted-foreground)]">透明度</span>
        <input id="t2-alpha" type="range" min="0" max="100" value="65" class="w-20 accent-[var(--primary)]" />
        <span id="t2-alpha-val" class="font-mono w-8">65%</span>
      </label>
      <span id="t2-stats-pill" class="ml-auto font-mono text-[var(--muted-foreground)]"></span>
    </section>

    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">左图: Token 座位选择器 (点击任意格子)</span>
          <span id="t2-left-info" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
          <canvas id="t2-left-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
        </div>
      </section>

      <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span id="t2-right-title" class="font-semibold">右图: 真实 ViT Rollout 信息来源</span>
          <button id="t2-toggle-erf" class="px-2 py-0.5 rounded border border-[var(--border)] text-xs">切换 Rollout / 锚点ERF</button>
        </div>
        <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
          <canvas id="t2-right-canvas" class="max-w-full rounded"></canvas>
        </div>
      </section>
    </div>

    <div id="t2-readout" class="text-xs font-mono bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2"></div>

    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">Pre-Projector 2D PCA (黄圈=当前token)</h2>
        <canvas id="t2-pca" width="320" height="210" class="w-full"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">偏移 ||x-μ|| vs 方向对齐 cosθ</h2>
        <canvas id="t2-cos" width="320" height="210" class="w-full"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">正负 Pre-IG 抵消瀑布曲线</h2>
        <canvas id="t2-cancel" width="320" height="210" class="w-full"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">2×2 Merger 混合块分布 (0/4..4/4)</h2>
        <canvas id="t2-mix" width="320" height="210" class="w-full"></canvas>
      </div>
    </div>
  </div>

  <!-- TAB 3: Semantic Decoding -->
  <div id="view-sem" class="hidden space-y-4">
    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 flex flex-wrap items-center gap-3 text-xs">
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">Decoder层:</span><div id="t3-layer-tabs" class="flex flex-wrap gap-1"></div></div>
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">条件:</span><div id="t3-cond-tabs" class="flex flex-wrap gap-1"></div></div>
      <div class="flex items-center gap-1.5"><span class="text-[var(--muted-foreground)]">热图叠加:</span><select id="t3-overlay-sel" class="bg-[var(--background)] border border-[var(--border)] rounded px-2 py-1 text-xs"></select></div>
    </section>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <section class="lg:col-span-5 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2">
        <div class="flex items-center justify-between text-xs">
          <span class="font-semibold">关键图词表空间叠加 (悬停/点击 2×2 单元)</span>
          <span id="t3-grid-info" class="font-mono text-[var(--muted-foreground)]"></span>
        </div>
        <div class="flex justify-center bg-[var(--background)] border border-[var(--border)] rounded p-2">
          <canvas id="t3-img-canvas" class="max-w-full cursor-crosshair rounded"></canvas>
        </div>
        <div id="t3-token-box" class="text-xs font-mono bg-[var(--background)] border border-[var(--border)] rounded p-2.5 space-y-1"></div>
      </section>

      <section class="lg:col-span-7 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-3">
        <div>
          <h2 class="text-xs font-semibold mb-1">关键词跨层 Visual Logit Lens 轨迹 (切换热图关键词即同步更新)</h2>
          <canvas id="t3-kw-chart" width="620" height="205" class="w-full"></canvas>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs pt-2 border-t border-[var(--border)]">
          <div class="bg-[var(--background)] border border-[var(--border)] rounded p-2">
            <div class="font-semibold text-rose-500 mb-1">High-Kept 组 Top-1 高频词</div>
            <div id="t3-freq-high" class="font-mono text-[var(--muted-foreground)]"></div>
          </div>
          <div class="bg-[var(--background)] border border-[var(--border)] rounded p-2">
            <div class="font-semibold text-blue-500 mb-1">Low-Kept (被替换) 组 Top-1 高频词</div>
            <div id="t3-freq-low" class="font-mono text-[var(--muted-foreground)]"></div>
          </div>
        </div>
      </section>
    </div>

    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span class="font-semibold">三路开放式 Patch-to-Text 生成描述对照 (无选项提示词)</span>
        <span id="t3-open-prompt" class="text-[var(--muted-foreground)]"></span>
      </div>
      <div id="t3-captions" class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs"></div>
    </section>
  </div>

  <!-- TAB 4: 5-Case Overview -->
  <div id="view-overview" class="hidden space-y-4">
    <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">1. 三路换序 L31 Margin 对比</h2>
        <canvas id="t4-c1" width="400" height="220" class="w-full"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">2. 选中 token 注意力比例 kept_share (%)</h2>
        <canvas id="t4-c2" width="400" height="220" class="w-full"></canvas>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-1">
        <h2 class="text-xs font-semibold">3. ViT 全局聚合 / 抵消率 / 2×2 混合 (%)</h2>
        <canvas id="t4-c3" width="400" height="220" class="w-full"></canvas>
      </div>
    </div>

    <section class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3 space-y-2 overflow-x-auto">
      <h2 class="text-xs font-semibold">5 个样本机制指标全览表 (点击任意行跳转至该样本)</h2>
      <table class="w-full text-xs text-left border-collapse">
        <thead>
          <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
            <th class="py-2 px-2">题号</th>
            <th class="py-2 px-2">任务类型</th>
            <th class="py-2 px-2">Full / Kept / Inv L31 Margin</th>
            <th class="py-2 px-2">kept_share (原→换)</th>
            <th class="py-2 px-2">视觉总注意力 (原→换)</th>
            <th class="py-2 px-2">ViT 全局聚合</th>
            <th class="py-2 px-2">正负抵消率</th>
            <th class="py-2 px-2">2×2 混合块</th>
            <th class="py-2 px-2">开放描述 Jaccard (Kept/Inv)</th>
          </tr>
        </thead>
        <tbody id="t4-table-body"></tbody>
      </table>
    </section>
  </div>

</div>

<script>
const DATA = __UNIFIED_JSON__;
const CASE_IDS = ['1830', '2530', '297', '2419', '1291'];
const TABS = [
  ['attn', '1. 注意力路由与 Logit Lens'],
  ['vit', '2. 穿透 ViT 溯源 & 特征空间'],
  ['sem', '3. 语义解码 (词表投影 + 开放生成)'],
  ['overview', '4. 5 例总览对比'],
];

// Standalone browser fallback theme if host variables are absent
let standaloneLight = true;
function applyStandaloneTheme(isLight) {
  const vars = isLight ? {
    '--background': '#f8fafc', '--card': '#ffffff', '--border': '#e2e8f0',
    '--foreground': '#0f172a', '--muted-foreground': '#64748b',
    '--primary': '#2563eb', '--primary-foreground': '#ffffff',
    '--chart-1': '#2563eb', '--chart-2': '#dc2626', '--chart-3': '#f59e0b', '--chart-4': '#10b981',
  } : {
    '--background': '#0b1120', '--card': '#111827', '--border': '#1f2937',
    '--foreground': '#f1f5f9', '--muted-foreground': '#94a3b8',
    '--primary': '#3b82f6', '--primary-foreground': '#ffffff',
    '--chart-1': '#60a5fa', '--chart-2': '#f87171', '--chart-3': '#fbbf24', '--chart-4': '#34d399',
  };
  Object.entries(vars).forEach(([k, v]) => document.documentElement.style.setProperty(k, v));
}
if (!getComputedStyle(document.documentElement).getPropertyValue('--background').trim()) {
  applyStandaloneTheme(true);
  const btn = document.getElementById('theme-toggle');
  btn.classList.remove('hidden');
  btn.onclick = () => { standaloneLight = !standaloneLight; applyStandaloneTheme(standaloneLight); redrawActiveTab(); };
}

let state = {
  tab: 'attn',
  caseId: '1830',
  // Tab 1
  t1ImgPos: 0, t1LayerIdx: -1, t1Mode: 'attn_mean', t1Alpha: 0.60, t1SyncScale: true,
  // Tab 2
  t2ImgPos: 0, t2Mode: 'seat', t2Alpha: 0.65, t2SelYX: [0, 0], t2Anchor: null, t2ShowERF: false,
  // Tab 3
  t3Layer: '27', t3Cond: 'full', t3Overlay: 'kept_frac', t3SelG: 0,
};

let decodeCache = {};
let imgDomCache = {};

function cssVar(name, fb) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fb;
}
function curCase() { return DATA[state.caseId]; }

function decodeGrid(d) {
  const bin = atob(d.b64), out = new Float32Array(bin.length), s = d.scale;
  if (d.signed) { for (let i=0;i<bin.length;i++) out[i] = ((bin.charCodeAt(i)-128)/127.0)*s; }
  else { for (let i=0;i<bin.length;i++) out[i] = (bin.charCodeAt(i)/255.0)*s; }
  return { data: out, h: d.shape[0], w: d.shape[1] };
}
function decodeRollout(rm) {
  const bin = atob(rm.b64), [gh, gw] = rm.grid_hw, n = gh * gw, mat = new Float32Array(n * n);
  for (let r=0; r<n; r++) {
    const rmax = rm.row_max[r], base = r * n;
    for (let c=0; c<n; c++) mat[base + c] = (bin.charCodeAt(base + c) / 255.0) * rmax;
  }
  return { mat, h: gh, w: gw, pooled: rm.pooled_2x2 };
}

function getImageObj(cid, j, cb) {
  const key = cid + ':' + j;
  if (imgDomCache[key]) { cb(imgDomCache[key]); return; }
  const img = new Image();
  img.onload = () => { imgDomCache[key] = img; cb(img); };
  img.src = 'data:image/jpeg;base64,' + DATA[cid].thumbnails[j].b64;
}

function getAttnDec(cid, j) {
  const k = 'a:' + cid + ':' + j;
  if (!decodeCache[k]) {
    const im = DATA[cid].attn.images[j];
    decodeCache[k] = {
      ig: decodeGrid(im.pre_ig_grid),
      kept: decodeGrid(im.pre_kept_grid),
      kf: decodeGrid(im.kept_frac_grid),
      fullAvg: decodeGrid(im.attn_full_grid),
      meanAvg: decodeGrid(im.attn_mean_grid),
      fullLayers: im.attn_full_layers.map(decodeGrid),
      meanLayers: im.attn_mean_layers.map(decodeGrid),
    };
  }
  return decodeCache[k];
}

function getVitDec(cid, j) {
  const k = 'v:' + cid + ':' + j;
  if (!decodeCache[k]) {
    const aim = DATA[cid].attn.images[j], vim = DATA[cid].vit.images[j];
    decodeCache[k] = {
      seat: decodeGrid(aim.pre_kept_grid),
      pre_ig: decodeGrid(aim.pre_ig_grid),
      patch_ig: decodeGrid(vim.patch_ig_grid),
      self_ret: decodeGrid(vim.self_ret_grid),
      src_diff: decodeGrid(vim.src_diff_grid),
      rollout: decodeRollout(vim.rollout_matrix),
    };
  }
  return decodeCache[k];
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
  const u = -t; return [Math.round(245*(1-0.85*u)), Math.round(245*(1-0.55*u)), 245];
}

function switchCase(id) {
  state.caseId = id;
  const c = DATA[id];
  const keyPos = Math.max(0, c.meta.image_order.indexOf(c.meta.key_image_index));
  state.t1ImgPos = 0;
  state.t2ImgPos = keyPos;
  state.t2Anchor = c.vit.anchors[1];
  state.t2SelYX = [...state.t2Anchor.seat_yx];
  state.t2ShowERF = false;
  state.t3Overlay = 'kept_frac';
  state.t3SelG = c.sem.top_pos_groups[0] || 0;
  renderChrome();
  redrawActiveTab();
}

function renderChrome() {
  const ct = document.getElementById('case-tabs'); ct.innerHTML = '';
  CASE_IDS.forEach(id => {
    const b = document.createElement('button');
    b.className = 'px-2.5 py-1 rounded text-xs font-medium border ' +
      (id===state.caseId ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--card)] border-[var(--border)]');
    b.textContent = '#' + id + (id==='1291' ? ' (反例)' : '');
    b.onclick = () => switchCase(id);
    ct.appendChild(b);
  });

  const mt = document.getElementById('main-tabs'); mt.innerHTML = '';
  TABS.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-3 py-1.5 rounded text-xs font-semibold border ' +
      (k===state.tab ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--card)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.tab = k; renderChrome(); redrawActiveTab(); };
    mt.appendChild(b);
  });

  TABS.forEach(([k]) => {
    document.getElementById('view-' + k).classList.toggle('hidden', k !== state.tab);
  });
  document.getElementById('case-header-bar').classList.toggle('hidden', state.tab === 'overview');

  if (state.tab !== 'overview') {
    const c = curCase();
    document.getElementById('prompt-box').textContent = `[${c.meta.task}] 换序题目: ` + c.meta.reordered_prompt.replace(/\\n/g, ' ');
    document.getElementById('gold-pill').textContent = `换序答案: ${c.meta.reordered_gold} (原: ${c.meta.gold_original})`;
    const sc = document.getElementById('scorecard-5way'); sc.innerHTML = '';
    const items = [
      ['原图 Full', c.meta.historical_outcomes.reordered_full, c.meta.margins_3way.full.margin],
      ['Pre-IG 均值', c.meta.historical_outcomes.reordered_pre_ig_mean, c.meta.margins_3way.kept.margin],
      ['Post-IG 均值', c.meta.historical_outcomes.reordered_post_ig_mean, c.attn.logit_lens.reordered_post_ig_mean.slice(-1)[0].margin],
      ['Pre-IG 真剪枝', c.meta.historical_outcomes.reordered_pre_ig_prune, c.attn.logit_lens.reordered_pre_ig_prune.slice(-1)[0].margin],
      ['反事实仅替换50%', { terminal_letter: c.meta.margins_3way.inv.pred_letter, correct: c.meta.margins_3way.inv.correct }, c.meta.margins_3way.inv.margin],
    ];
    items.forEach(([lbl, h, mg]) => {
      const d = document.createElement('div');
      d.className = 'p-2 rounded border border-[var(--border)] bg-[var(--background)] flex items-center justify-between';
      d.innerHTML = `<div><div class="font-medium">${lbl}</div><div class="font-mono text-[var(--muted-foreground)]">L31: ${mg>=0?'+':''}${mg.toFixed(2)}</div></div>` +
        `<span class="font-mono font-bold ${h.correct?'text-emerald-500':'text-rose-500'}">${h.terminal_letter||'?'} ${h.correct?'✓':'✗'}</span>`;
      sc.appendChild(d);
    });
  }
}

/* ================= TAB 1: ATTENTION & LOGIT LENS ================= */
function drawLineChart(canvasId, seriesList, ySuffix, extraLine, vMarkers) {
  const canvas = document.getElementById(canvasId), ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const muted = cssVar('--muted-foreground', '#64748b'), border = cssVar('--border', '#e2e8f0');
  const palette = [cssVar('--chart-1','#2563eb'), cssVar('--chart-2','#dc2626'), cssVar('--chart-3','#f59e0b'), cssVar('--chart-4','#10b981')];
  let allY = []; seriesList.forEach(s => s.ys.forEach(v => allY.push(v)));
  if (extraLine !== null) allY.push(extraLine);
  let yMin = Math.min(...allY), yMax = Math.max(...allY);
  const span = Math.max(yMax - yMin, 1e-4);
  if (extraLine !== 0) yMin = Math.max(0, yMin - 0.12*span); else yMin -= 0.10*span;
  yMax += 0.14*span;
  const pad = { l:40, r:14, t:22, b:22 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const xs = seriesList[0].xs;
  const px = i => pad.l + i / Math.max(1, xs.length - 1) * pw;
  const py = v => pad.t + ph - (v - yMin) / (yMax - yMin) * ph;

  ctx.strokeStyle = border; ctx.lineWidth = 1; ctx.font = '10px monospace'; ctx.fillStyle = muted;
  for (let k=0; k<=3; k++) {
    const val = yMin + (yMax - yMin) * k / 3;
    ctx.beginPath(); ctx.moveTo(pad.l, py(val)); ctx.lineTo(W-pad.r, py(val)); ctx.stroke();
    ctx.fillText(val.toFixed(1) + ySuffix, 3, py(val)+3);
  }
  if (extraLine !== null) {
    ctx.save(); ctx.setLineDash([4,4]); ctx.strokeStyle = muted;
    ctx.beginPath(); ctx.moveTo(pad.l, py(extraLine)); ctx.lineTo(W-pad.r, py(extraLine)); ctx.stroke(); ctx.restore();
  }
  if (vMarkers) {
    ctx.save(); ctx.setLineDash([2,3]); ctx.strokeStyle = border;
    vMarkers.forEach(vi => { ctx.beginPath(); ctx.moveTo(px(vi), pad.t); ctx.lineTo(px(vi), pad.t+ph); ctx.stroke(); });
    ctx.restore();
  }
  const stepX = xs.length > 10 ? 5 : 1;
  xs.forEach((xv, i) => { if (i % stepX === 0) ctx.fillText(String(xv), px(i)-6, H-6); });
  seriesList.forEach((s, si) => {
    const col = palette[si % palette.length];
    ctx.save(); if (s.dash) ctx.setLineDash(s.dash);
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    s.ys.forEach((v, i) => i===0 ? ctx.moveTo(px(i), py(v)) : ctx.lineTo(px(i), py(v)));
    ctx.stroke(); ctx.restore();
    ctx.fillStyle = col; ctx.fillText(s.label, pad.l + (si % 2) * (pw/2) + (si >= 2 ? 95 : 0), si >= 2 ? 19 : 10);
  });
}

function renderTab1() {
  const c = curCase();
  const it = document.getElementById('t1-img-tabs'); it.innerHTML = '';
  c.meta.image_order.forEach((origJ, pos) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (pos===state.t1ImgPos ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = c.thumbnails[origJ].role;
    b.onclick = () => { state.t1ImgPos = pos; renderTab1(); };
    it.appendChild(b);
  });

  const sel = document.getElementById('t1-layer-sel'); sel.innerHTML = '<option value="-1">平均 (L3..L31)</option>';
  c.meta.full_attn_layers.forEach((l, i) => {
    const o = document.createElement('option'); o.value = String(i); o.textContent = 'Layer ' + l; sel.appendChild(o);
  });
  sel.value = String(state.t1LayerIdx);

  const modes = [['ig','重要性'],['kept','选中token'],['attn_full','原图注意力'],['attn_mean','替换后注意力'],['attn_diff','差值 (Δ)']];
  const mt = document.getElementById('t1-mode-tabs'); mt.innerHTML = '';
  modes.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (k===state.t1Mode ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.t1Mode = k; renderTab1(); };
    mt.appendChild(b);
  });

  const origJ = c.meta.image_order[state.t1ImgPos] ?? 0;
  getImageObj(state.caseId, origJ, img => {
    const thumb = c.thumbnails[origJ], dec = getAttnDec(state.caseId, origJ);
    const canvas = document.getElementById('t1-canvas');
    const sc = Math.min(500/img.width, 330/img.height), W = Math.round(img.width*sc), H = Math.round(img.height*sc);
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d'); ctx.drawImage(img, 0, 0, W, H);
    const imgData = ctx.getImageData(0, 0, W, H), px = imgData.data, a = state.t1Alpha;
    const [gFull, gMean] = state.t1LayerIdx < 0 ? [dec.fullAvg, dec.meanAvg] : [dec.fullLayers[state.t1LayerIdx], dec.meanLayers[state.t1LayerIdx]];
    let sText = '';

    if (state.t1Mode === 'ig') {
      const g = dec.ig; let am = 1e-8; for (let i=0;i<g.data.length;i++) am = Math.max(am, Math.abs(g.data[i]));
      sText = '±' + am.toExponential(2);
      for (let y=0;y<H;y++) { const gy=Math.min(g.h-1,Math.floor(y*g.h/H)); for (let x=0;x<W;x++) { const gx=Math.min(g.w-1,Math.floor(x*g.w/W)); const rgb=diverging(g.data[gy*g.w+gx]/am); const p=(y*W+x)*4; px[p]=(1-a)*px[p]+a*rgb[0]; px[p+1]=(1-a)*px[p+1]+a*rgb[1]; px[p+2]=(1-a)*px[p+2]+a*rgb[2]; } }
      ctx.putImageData(imgData, 0, 0);
    } else if (state.t1Mode === 'kept') {
      const g = dec.kept; sText = '灰=被均值替换 (50%)';
      for (let y=0;y<H;y++) { const gy=Math.min(g.h-1,Math.floor(y*g.h/H)); for (let x=0;x<W;x++) { const gx=Math.min(g.w-1,Math.floor(x*g.w/W)); if (g.data[gy*g.w+gx]<0.5) { const p=(y*W+x)*4; px[p]=(1-a)*px[p]+a*140; px[p+1]=(1-a)*px[p+1]+a*145; px[p+2]=(1-a)*px[p+2]+a*152; } } }
      ctx.putImageData(imgData, 0, 0);
    } else if (state.t1Mode === 'attn_full' || state.t1Mode === 'attn_mean') {
      const g = state.t1Mode === 'attn_full' ? gFull : gMean; let vm = 1e-8;
      if (state.t1SyncScale) { for (let i=0;i<gFull.data.length;i++) vm=Math.max(vm,gFull.data[i],gMean.data[i]); }
      else { for (let i=0;i<g.data.length;i++) vm=Math.max(vm,g.data[i]); }
      sText = 'max=' + vm.toExponential(2) + (state.t1SyncScale ? ' (同色标)' : '');
      for (let y=0;y<H;y++) { const gy=Math.min(g.h-1,Math.floor(y*g.h/H)); for (let x=0;x<W;x++) { const gx=Math.min(g.w-1,Math.floor(x*g.w/W)); const rgb=magma(g.data[gy*g.w+gx]/vm); const p=(y*W+x)*4; px[p]=(1-a)*px[p]+a*rgb[0]; px[p+1]=(1-a)*px[p+1]+a*rgb[1]; px[p+2]=(1-a)*px[p+2]+a*rgb[2]; } }
      ctx.putImageData(imgData, 0, 0);
    } else {
      let am = 1e-8; for (let i=0;i<gFull.data.length;i++) am = Math.max(am, Math.abs(gMean.data[i]-gFull.data[i]));
      sText = '±' + am.toExponential(2) + ' (绿框=kept≥0.5)';
      for (let y=0;y<H;y++) { const gy=Math.min(gFull.h-1,Math.floor(y*gFull.h/H)); for (let x=0;x<W;x++) { const gx=Math.min(gFull.w-1,Math.floor(x*gFull.w/W)); const rgb=diverging((gMean.data[gy*gFull.w+gx]-gFull.data[gy*gFull.w+gx])/am); const p=(y*W+x)*4; px[p]=(1-a)*px[p]+a*rgb[0]; px[p+1]=(1-a)*px[p+1]+a*rgb[1]; px[p+2]=(1-a)*px[p+2]+a*rgb[2]; } }
      ctx.putImageData(imgData, 0, 0);
      const kf = dec.kf; ctx.strokeStyle='#10b981'; ctx.lineWidth=1.5;
      for (let gy=0;gy<kf.h;gy++) for (let gx=0;gx<kf.w;gx++) if (kf.data[gy*kf.w+gx]>=0.49) {
        const x0=gx*W/kf.w, x1=(gx+1)*W/kf.w, y0=gy*H/kf.h, y1=(gy+1)*H/kf.h;
        if (gy===0||kf.data[(gy-1)*kf.w+gx]<0.49) { ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x1,y0);ctx.stroke(); }
        if (gy===kf.h-1||kf.data[(gy+1)*kf.w+gx]<0.49) { ctx.beginPath();ctx.moveTo(x0,y1);ctx.lineTo(x1,y1);ctx.stroke(); }
        if (gx===0||kf.data[gy*kf.w+gx-1]<0.49) { ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x0,y1);ctx.stroke(); }
        if (gx===kf.w-1||kf.data[gy*kf.w+gx+1]<0.49) { ctx.beginPath();ctx.moveTo(x1,y0);ctx.lineTo(x1,y1);ctx.stroke(); }
      }
    }
    document.getElementById('t1-canvas-title').textContent = `${thumb.role} · 组 ${thumb.group_hw[0]}×${thumb.group_hw[1]} (细 ${thumb.patch_hw[0]}×${thumb.patch_hw[1]})`;
    document.getElementById('t1-scale-info').textContent = sText;
  });

  const rf = c.attn.attention_routing.full, rm = c.attn.attention_routing.pre_ig_mean, xs = rf.map(r => 'L'+r.layer);
  drawLineChart('t1-chart-kept', [{label:'● 原图',xs,ys:rf.map(r=>r.kept_share*100)},{label:'● Pre-IG替换',xs,ys:rm.map(r=>r.kept_share*100)}], '%', c.meta.chance_share*100);
  drawLineChart('t1-chart-vis', [{label:'● 原图',xs,ys:rf.map(r=>r.visual_mass*100)},{label:'● Pre-IG替换',xs,ys:rm.map(r=>r.visual_mass*100)}], '%', null);
  const ll = c.attn.logit_lens, lxs = ll.reordered_full.map(r => r.layer);
  drawLineChart('t1-chart-lens', [
    {label:'● 原图',xs:lxs,ys:ll.reordered_full.map(r=>r.margin)},
    {label:'● Pre-IG均值',xs:lxs,ys:ll.reordered_pre_ig_mean.map(r=>r.margin)},
    {label:'● Post-IG均值',xs:lxs,ys:ll.reordered_post_ig_mean.map(r=>r.margin),dash:[4,3]},
    {label:'● Pre-IG真剪枝',xs:lxs,ys:ll.reordered_pre_ig_prune.map(r=>r.margin),dash:[2,2]},
  ], '', 0, c.meta.full_attn_layers);
}

/* ================= TAB 2: VIT ROLLOUT, ERF & FEATURE SPACE ================= */
function drawCrosshair(ctx, yx, hw, W, H) {
  const [hp, wp] = hw, cx = (yx[1]+0.5)*W/wp, cy = (yx[0]+0.5)*H/hp;
  ctx.save(); ctx.strokeStyle='#22d3ee'; ctx.lineWidth=2;
  ctx.strokeRect(yx[1]*W/wp, yx[0]*H/hp, W/wp, H/hp);
  ctx.beginPath(); ctx.moveTo(cx-8,cy); ctx.lineTo(cx+8,cy); ctx.moveTo(cx,cy-8); ctx.lineTo(cx,cy+8); ctx.stroke(); ctx.restore();
}

function renderTab2() {
  const c = curCase();
  const it = document.getElementById('t2-img-tabs'); it.innerHTML = '';
  c.meta.image_order.forEach((origJ, pos) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (pos===state.t2ImgPos ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = c.thumbnails[origJ].role + (origJ===c.meta.key_image_index ? ' *' : '');
    b.onclick = () => { state.t2ImgPos = pos; state.t2Anchor = null; state.t2SelYX = [0, 0]; renderTab2(); };
    it.appendChild(b);
  });

  const modes = [['seat','座位表'],['pre_ig','Pre-IG'],['src_diff','Rollout差值'],['patch_ig','输入层Patch-IG'],['self_ret','本地保留R[i,i]']];
  const lm = document.getElementById('t2-left-modes'); lm.innerHTML = '';
  modes.forEach(([k, lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (k===state.t2Mode ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl;
    b.onclick = () => { state.t2Mode = k; renderTab2(); };
    lm.appendChild(b);
  });

  const ab = document.getElementById('t2-anchor-btns'); ab.innerHTML = '';
  c.vit.anchors.forEach(anc => {
    const b = document.createElement('button');
    const on = state.t2Anchor && state.t2Anchor.key === anc.key;
    b.className = 'px-2 py-1 rounded text-xs border ' + (on ? 'bg-amber-500 text-slate-950 border-transparent font-medium' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = anc.key==='top_pos'?'最强正IG':(anc.key==='global_kept'?'最全局Hub':'最强负IG');
    b.onclick = () => {
      state.t2ImgPos = Math.max(0, c.meta.image_order.indexOf(c.meta.key_image_index));
      state.t2Anchor = anc; state.t2SelYX = [...anc.seat_yx]; renderTab2();
    };
    ab.appendChild(b);
  });

  const vs = c.vit.summary_stats;
  document.getElementById('t2-stats-pill').textContent =
    `R[i,i]=${(vs.self_retention_mean*100).toFixed(1)}% | 抵消=${(c.vit.cancellation.cancellation_ratio*100).toFixed(1)}% | 2×2混合=${(vs.mixed_block_pct*100).toFixed(1)}%`;

  const origJ = c.meta.image_order[state.t2ImgPos] ?? 0;
  getImageObj(state.caseId, origJ, img => {
    const thumb = c.thumbnails[origJ], dec = getVitDec(state.caseId, origJ);
    const sc = Math.min(480/img.width, 310/img.height), W = Math.round(img.width*sc), H = Math.round(img.height*sc), a = state.t2Alpha;

    // Left canvas
    const lc = document.getElementById('t2-left-canvas'); lc.width = W; lc.height = H;
    const lctx = lc.getContext('2d'); lctx.drawImage(img, 0, 0, W, H);
    const ld = lctx.getImageData(0, 0, W, H), lpx = ld.data;
    if (state.t2Mode === 'seat') {
      const g = dec.seat;
      for (let y=0;y<H;y++) { const gy=Math.min(g.h-1,Math.floor(y*g.h/H)); for (let x=0;x<W;x++) { const gx=Math.min(g.w-1,Math.floor(x*g.w/W)); if (g.data[gy*g.w+gx]<0.5) { const p=(y*W+x)*4; lpx[p]=(1-a)*lpx[p]+a*140; lpx[p+1]=(1-a)*lpx[p+1]+a*145; lpx[p+2]=(1-a)*lpx[p+2]+a*152; } } }
      document.getElementById('t2-left-info').textContent = `细网格 ${thumb.patch_hw[0]}×${thumb.patch_hw[1]} (灰=替换)`;
    } else {
      const g = dec[state.t2Mode], signed = state.t2Mode !== 'self_ret';
      let vm = 1e-8; for (let i=0;i<g.data.length;i++) vm = Math.max(vm, signed ? Math.abs(g.data[i]) : g.data[i]);
      for (let y=0;y<H;y++) { const gy=Math.min(g.h-1,Math.floor(y*g.h/H)); for (let x=0;x<W;x++) { const gx=Math.min(g.w-1,Math.floor(x*g.w/W)); const rgb = signed ? diverging(g.data[gy*g.w+gx]/vm) : viridis(g.data[gy*g.w+gx]/vm); const p=(y*W+x)*4; lpx[p]=(1-a)*lpx[p]+a*rgb[0]; lpx[p+1]=(1-a)*lpx[p+1]+a*rgb[1]; lpx[p+2]=(1-a)*lpx[p+2]+a*rgb[2]; } }
      document.getElementById('t2-left-info').textContent = (signed ? '±' : 'max=') + vm.toExponential(2);
    }
    lctx.putImageData(ld, 0, 0); drawCrosshair(lctx, state.t2SelYX, thumb.patch_hw, W, H);

    // Right canvas
    const rc = document.getElementById('t2-right-canvas'); rc.width = W; rc.height = H;
    const rctx = rc.getContext('2d'); rctx.drawImage(img, 0, 0, W, H);
    const rd = rctx.getImageData(0, 0, W, H), rpx = rd.data;
    const useERF = state.t2ShowERF && state.t2Anchor && origJ === c.meta.key_image_index;
    let srcArr, sh, sw, rTitle;
    if (useERF) {
      const eg = decodeGrid(state.t2Anchor.erf_mag_grid);
      srcArr = eg.data; sh = eg.h; sw = eg.w;
      rTitle = `右图: 锚点 [${state.t2Anchor.label_zh}] 精确梯度 ERF (穿透27层ViT)`;
    } else {
      const rm = dec.rollout;
      const ry = rm.pooled ? Math.min(rm.h-1, Math.floor(state.t2SelYX[0]/2)) : Math.min(rm.h-1, state.t2SelYX[0]);
      const rx = rm.pooled ? Math.min(rm.w-1, Math.floor(state.t2SelYX[1]/2)) : Math.min(rm.w-1, state.t2SelYX[1]);
      const rIdx = ry * rm.w + rx;
      srcArr = rm.mat.subarray(rIdx * rm.h * rm.w, (rIdx + 1) * rm.h * rm.w);
      sh = rm.h; sw = rm.w;
      rTitle = `右图: 座位(${state.t2SelYX[0]},${state.t2SelYX[1]}) 的真实 ViT Rollout 来源` + (rm.pooled ? ' (2×2组级)' : '');
    }
    document.getElementById('t2-right-title').textContent = rTitle;
    let rmax = 1e-8; for (let i=0;i<srcArr.length;i++) rmax = Math.max(rmax, srcArr[i]);
    for (let y=0;y<H;y++) { const gy=Math.min(sh-1,Math.floor(y*sh/H)); for (let x=0;x<W;x++) { const gx=Math.min(sw-1,Math.floor(x*sw/W)); const rgb=magma(srcArr[gy*sw+gx]/rmax); const p=(y*W+x)*4; rpx[p]=(1-a)*rpx[p]+a*rgb[0]; rpx[p+1]=(1-a)*rpx[p+1]+a*rgb[1]; rpx[p+2]=(1-a)*rpx[p+2]+a*rgb[2]; } }
    rctx.putImageData(rd, 0, 0); drawCrosshair(rctx, state.t2SelYX, thumb.patch_hw, W, H);

    const idx = state.t2SelYX[0] * thumb.patch_hw[1] + state.t2SelYX[1];
    document.getElementById('t2-readout').textContent =
      `选中座位 (${state.t2SelYX[0]}, ${state.t2SelYX[1]}) | 状态: ${dec.seat.data[idx]>=0.5?'保留(Top50%)':'被替换(均值)'} | ` +
      `Pre-IG: ${dec.pre_ig.data[idx]>=0?'+':''}${dec.pre_ig.data[idx].toFixed(3)} | ` +
      `输入层 Patch-IG: ${dec.patch_ig.data[idx]>=0?'+':''}${dec.patch_ig.data[idx].toFixed(3)} | ` +
      `本地保留 R[i,i]: ${(dec.self_ret.data[idx]*100).toFixed(1)}% (全局聚合=${((1-dec.self_ret.data[idx])*100).toFixed(1)}%)`;
  });

  drawTab2Charts();
}

function drawTab2Charts() {
  const c = curCase(), fg = cssVar('--foreground','#0f172a'), muted = cssVar('--muted-foreground','#64748b'), border = cssVar('--border','#e2e8f0');
  const origJ = c.meta.image_order[state.t2ImgPos] ?? 0;

  // 1. PCA
  const pc = document.getElementById('t2-pca'), pctx = pc.getContext('2d'), PW = pc.width, PH = pc.height;
  pctx.clearRect(0, 0, PW, PH);
  const pts = c.vit.pca_points;
  let x0=0,x1=0,y0=0,y1=0; pts.forEach(p=>{x0=Math.min(x0,p.pc1);x1=Math.max(x1,p.pc1);y0=Math.min(y0,p.pc2);y1=Math.max(y1,p.pc2);});
  const pad=22, sx=v=>pad+(v-x0)/Math.max(1e-6,x1-x0)*(PW-2*pad), sy=v=>PH-pad-(v-y0)/Math.max(1e-6,y1-y0)*(PH-2*pad);
  pctx.strokeStyle=border; pctx.beginPath(); pctx.moveTo(sx(0),pad); pctx.lineTo(sx(0),PH-pad); pctx.moveTo(pad,sy(0)); pctx.lineTo(PW-pad,sy(0)); pctx.stroke();
  let hl = null;
  pts.forEach(p=>{ pctx.fillStyle=p.kept?'rgba(239,68,68,0.72)':'rgba(59,130,246,0.58)'; pctx.beginPath(); pctx.arc(sx(p.pc1),sy(p.pc2),2.8,0,Math.PI*2); pctx.fill(); if(p.yx[0]===state.t2SelYX[0]&&p.yx[1]===state.t2SelYX[1]) hl=p; });
  pctx.fillStyle=fg; pctx.font='13px sans-serif'; pctx.fillText('★', sx(0)-6, sy(0)+5);
  if (hl && origJ === c.meta.key_image_index) { pctx.strokeStyle='#facc15'; pctx.lineWidth=2.2; pctx.beginPath(); pctx.arc(sx(hl.pc1),sy(hl.pc2),6,0,Math.PI*2); pctx.stroke(); }

  // 2. Norm vs cos
  const cc2 = document.getElementById('t2-cos'), c2 = cc2.getContext('2d'), CW2 = cc2.width, CH2 = cc2.height;
  c2.clearRect(0, 0, CW2, CH2);
  let nx1=1, cy0=-0.01, cy1=0.01; pts.forEach(p=>{nx1=Math.max(nx1,p.delta_norm); cy0=Math.min(cy0,p.cos); cy1=Math.max(cy1,p.cos);});
  const nxs=v=>pad+v/nx1*(CW2-2*pad), cys=v=>CH2-pad-(v-cy0)/Math.max(1e-6,cy1-cy0)*(CH2-2*pad);
  c2.strokeStyle=border; c2.beginPath(); c2.moveTo(pad, cys(0)); c2.lineTo(CW2-pad, cys(0)); c2.stroke();
  pts.forEach(p=>{ c2.fillStyle=p.kept?'rgba(239,68,68,0.72)':'rgba(59,130,246,0.58)'; c2.beginPath(); c2.arc(nxs(p.delta_norm),cys(p.cos),2.6,0,Math.PI*2); c2.fill(); });
  c2.fillStyle=muted; c2.font='10px monospace';
  c2.fillText(`kept=${c.vit.summary_stats.cos_kept_mean>=0?'+':''}${c.vit.summary_stats.cos_kept_mean.toFixed(3)} repl=${c.vit.summary_stats.cos_repl_mean.toFixed(3)}`, pad, 13);

  // 3. Cancellation
  const canc = c.vit.cancellation, cc = document.getElementById('t2-cancel'), cx = cc.getContext('2d'), CW=cc.width, CH=cc.height;
  cx.clearRect(0,0,CW,CH);
  const cs=canc.cumsum, xs=canc.x_pct; let m0=Math.min(0,...cs), m1=Math.max(0,...cs);
  const cpad={l:38,r:12,t:18,b:22}, cxp=p=>cpad.l+p/100*(CW-cpad.l-cpad.r), cyp=v=>CH-cpad.b-(v-m0)/Math.max(1e-6,m1-m0)*(CH-cpad.t-cpad.b);
  cx.strokeStyle=border; cx.beginPath(); cx.moveTo(cpad.l,cyp(0)); cx.lineTo(CW-cpad.r,cyp(0)); cx.stroke();
  cx.save(); cx.setLineDash([4,4]); cx.strokeStyle='#ef4444'; cx.beginPath(); cx.moveTo(cxp(50),cpad.t); cx.lineTo(cxp(50),CH-cpad.b); cx.stroke(); cx.restore();
  cx.strokeStyle=fg; cx.lineWidth=2; cx.beginPath(); xs.forEach((v,i)=>i===0?cx.moveTo(cxp(v),cyp(cs[i])):cx.lineTo(cxp(v),cyp(cs[i]))); cx.stroke();
  cx.fillStyle=muted; cx.font='10px monospace'; cx.fillText(`S+=${canc.sum_pos.toFixed(1)} 净=${canc.net_sum.toFixed(1)} 抵消=${(canc.cancellation_ratio*100).toFixed(1)}%`, 8, 12);

  // 4. 2x2 Mixing
  const mc = document.getElementById('t2-mix'), mctx = mc.getContext('2d'), MW=mc.width, MH=mc.height;
  mctx.clearRect(0,0,MW,MH);
  const hist=c.vit.summary_stats.block_mixing_hist, hmax=Math.max(1,...hist), cols=['#3b82f6','#f59e0b','#f59e0b','#f59e0b','#ef4444'], lbls=['0/4','1/4','2/4','3/4','4/4'];
  hist.forEach((v,i)=>{ const bw=(MW-36)/5*0.65, bx=22+i*((MW-36)/5), bh=(v/hmax)*(MH-42); mctx.fillStyle=cols[i]; mctx.fillRect(bx,MH-22-bh,bw,bh); mctx.fillStyle=fg; mctx.font='10px monospace'; mctx.fillText(String(v),bx+bw/4,MH-25-bh); mctx.fillStyle=muted; mctx.fillText(lbls[i],bx+bw/5,MH-7); });
}

/* ================= TAB 3: SEMANTIC DECODING ================= */
function renderTab3() {
  const c = curCase(), s = c.sem;
  const lt = document.getElementById('t3-layer-tabs'); lt.innerHTML = '';
  ['0','15','23','27','31'].forEach(l => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (l===state.t3Layer ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = l==='0'?'L0(Proj)':'L'+l; b.onclick=()=>{state.t3Layer=l; renderTab3();}; lt.appendChild(b);
  });
  const condt = document.getElementById('t3-cond-tabs'); condt.innerHTML = '';
  [['full','原图 Full'],['kept','选中50%+均值 Kept'],['inv','反事实仅替换50% Inv']].forEach(([k,lbl]) => {
    const b = document.createElement('button');
    b.className = 'px-2 py-1 rounded text-xs border ' + (k===state.t3Cond ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent' : 'bg-[var(--background)] border-[var(--border)]');
    b.textContent = lbl; b.onclick=()=>{state.t3Cond=k; renderTab3();}; condt.appendChild(b);
  });
  const sel = document.getElementById('t3-overlay-sel'); sel.innerHTML = '';
  const opts = [['kept_frac','保留比例 (kept_frac)'], ['pre_ig','组 Pre-IG 分数']];
  s.keywords.forEach(kw => opts.push(['kw:'+kw, '词表 Logit: "'+kw+'"']));
  opts.forEach(([v,t])=>{const o=document.createElement('option');o.value=v;o.textContent=t;sel.appendChild(o);});
  sel.value = state.t3Overlay;

  getImageObj(state.caseId, c.meta.key_image_index, img => {
    const [gh, gw] = s.key_group_hw, canvas = document.getElementById('t3-img-canvas');
    const sc = Math.min(430/img.width, 290/img.height), W = Math.round(img.width*sc), H = Math.round(img.height*sc);
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d'); ctx.drawImage(img, 0, 0, W, H);
    let arr = new Float32Array(gh * gw), signed = true;
    if (state.t3Overlay === 'kept_frac') { signed = false; s.kept_frac_grid.flat().forEach((v,i)=>arr[i]=v); }
    else if (state.t3Overlay === 'pre_ig') { s.group_pre_ig_grid.flat().forEach((v,i)=>arr[i]=v); }
    else { arr = decodeGrid(s.vocab_lens[state.t3Cond][state.t3Layer].kw_grids[state.t3Overlay.slice(3)]).data; }
    let vm = 1e-8; for (let i=0;i<arr.length;i++) vm = Math.max(vm, signed ? Math.abs(arr[i]) : arr[i]);
    const id = ctx.getImageData(0,0,W,H), px=id.data, a=0.58;
    for (let y=0;y<H;y++) { const gy=Math.min(gh-1,Math.floor(y*gh/H)); for (let x=0;x<W;x++) { const gx=Math.min(gw-1,Math.floor(x*gw/W)); const rgb = signed ? diverging(arr[gy*gw+gx]/vm) : magma(arr[gy*gw+gx]/vm); const p=(y*W+x)*4; px[p]=(1-a)*px[p]+a*rgb[0]; px[p+1]=(1-a)*px[p+1]+a*rgb[1]; px[p+2]=(1-a)*px[p+2]+a*rgb[2]; } }
    ctx.putImageData(id, 0, 0);
    const gy = Math.floor(state.t3SelG/gw), gx = state.t3SelG % gw;
    ctx.strokeStyle='#facc15'; ctx.lineWidth=2.5; ctx.strokeRect(gx*W/gw, gy*H/gh, W/gw, H/gh);
    document.getElementById('t3-grid-info').textContent = `关键图 2×2 组 ${gh}×${gw}`;

    const fmt = ck => (s.vocab_lens[ck][state.t3Layer].per_token_top6[state.t3SelG]||[]).map(([w,l])=>`${w}(${l})`).join(' · ');
    document.getElementById('t3-token-box').innerHTML =
      `<div class="font-semibold mb-1">组 (${gy},${gx}) | kept_frac=${s.kept_frac_grid[gy][gx].toFixed(2)} | 组IG=${s.group_pre_ig_grid[gy][gx]>=0?'+':''}${s.group_pre_ig_grid[gy][gx].toFixed(3)} | L${state.t3Layer}</div>` +
      `<div><span class="text-blue-500">Full:</span> ${fmt('full')}</div>` +
      `<div><span class="text-rose-500">Kept:</span> ${fmt('kept')}</div>` +
      `<div><span class="text-purple-500">Inv :</span> ${fmt('inv')}</div>`;
  });

  // Keyword chart
  const kw = state.t3Overlay.startsWith('kw:') ? state.t3Overlay.slice(3) : s.keywords[0], ki = s.keywords.indexOf(kw);
  const ls = ['0','15','23','27','31'], xs = ['L0','L15','L23','L27','L31'];
  drawLineChart('t3-kw-chart', [
    {label:`● "${kw}" 保留组(Full)`, xs, ys:ls.map(l=>s.vocab_lens.full[l].kw_high_mean[ki])},
    {label:`● "${kw}" 替换组(Full)`, xs, ys:ls.map(l=>s.vocab_lens.full[l].kw_low_mean[ki]), dash:[5,4]},
    {label:`● "${kw}" 替换组(均值后)`, xs, ys:ls.map(l=>s.vocab_lens.kept[l].kw_low_mean[ki]), dash:[2,3]},
    {label:`● "${kw}" 保留组(Inv后)`, xs, ys:ls.map(l=>s.vocab_lens.inv[l].kw_high_mean[ki]), dash:[6,2]},
  ], '', null);

  const ldata = s.vocab_lens[state.t3Cond][state.t3Layer];
  document.getElementById('t3-freq-high').textContent = ldata.top1_freq_high.map(([w,n])=>`${w}(${n})`).join(', ');
  document.getElementById('t3-freq-low').textContent = ldata.top1_freq_low.map(([w,n])=>`${w}(${n})`).join(', ');

  document.getElementById('t3-open-prompt').textContent = '开放提示词: ' + s.open_prompt.replace(/<image>/g,'[图]').replace(/\\n/g,' ');
  const cc = document.getElementById('t3-captions'); cc.innerHTML = '';
  const hi = txt => {
    let o = txt.replace(/</g,'&lt;').replace(/>/g,'&gt;');
    s.keywords.forEach(k => { o = o.replace(new RegExp(`\\\\b(${k}[a-z]*)\\\\b`, 'gi'), '<mark class="bg-amber-500/25 text-[var(--foreground)] px-0.5 rounded font-medium">$1</mark>'); });
    return o;
  };
  [['full','原图 Full','border-blue-500/50'],['kept',`主线 Kept-50% (Jaccard=${s.caption_jaccard_vs_full.kept.toFixed(2)})`,'border-rose-500/50'],['inv',`反事实 Replaced-50% Inv (Jaccard=${s.caption_jaccard_vs_full.inv.toFixed(2)})`,'border-purple-500/50']].forEach(([k,t,cls])=>{
    const d=document.createElement('div'); d.className=`bg-[var(--background)] border ${cls} rounded p-2.5 space-y-1.5`;
    d.innerHTML=`<div class="font-semibold">${t}</div><div class="leading-relaxed">${hi(s.captions[k])}</div>`; cc.appendChild(d);
  });
}

/* ================= TAB 4: OVERVIEW ================= */
function drawGroupedBars(canvasId, groups, labels, colors, zeroLine, ySuffix) {
  const canvas = document.getElementById(canvasId), ctx = canvas.getContext('2d'), W=canvas.width, H=canvas.height;
  ctx.clearRect(0,0,W,H);
  const muted = cssVar('--muted-foreground','#64748b'), border = cssVar('--border','#e2e8f0');
  let allY = []; groups.forEach(g => g.forEach(v => allY.push(v))); if (zeroLine !== null) allY.push(zeroLine);
  let y0 = Math.min(...allY), y1 = Math.max(...allY);
  if (y0 > 0) y0 = 0; const sp = Math.max(y1 - y0, 1e-4); y1 += 0.14*sp; if (y0 < 0) y0 -= 0.10*sp;
  const pad={l:38,r:10,t:24,b:26}, pw=W-pad.l-pad.r, ph=H-pad.t-pad.b;
  const py = v => pad.t + ph - (v - y0) / (y1 - y0) * ph;
  ctx.strokeStyle=border; ctx.font='10px monospace'; ctx.fillStyle=muted;
  for (let k=0;k<=3;k++) { const v=y0+(y1-y0)*k/3; ctx.beginPath(); ctx.moveTo(pad.l,py(v)); ctx.lineTo(W-pad.r,py(v)); ctx.stroke(); ctx.fillText(v.toFixed(1)+ySuffix,2,py(v)+3); }
  if (zeroLine !== null) { ctx.save(); ctx.setLineDash([4,3]); ctx.strokeStyle=muted; ctx.beginPath(); ctx.moveTo(pad.l,py(zeroLine)); ctx.lineTo(W-pad.r,py(zeroLine)); ctx.stroke(); ctx.restore(); }
  const nG = groups.length, nB = groups[0].length, gw = pw / nG, bw = gw * 0.72 / nB;
  groups.forEach((vals, gi) => {
    const gx0 = pad.l + gi * gw + gw * 0.14;
    vals.forEach((v, bi) => {
      const bx = gx0 + bi * bw, top = Math.min(py(v), py(0)), bot = Math.max(py(v), py(0));
      ctx.fillStyle = colors[bi]; ctx.fillRect(bx, top, bw - 2, Math.max(1, bot - top));
    });
    ctx.fillStyle = muted; ctx.fillText('#' + CASE_IDS[gi], gx0 + 2, H - 7);
  });
  labels.forEach((l, i) => { ctx.fillStyle = colors[i]; ctx.fillText('■ ' + l, pad.l + i * 95, 13); });
}

function renderTab4() {
  const mean = arr => arr.reduce((a,b)=>a+b,0)/arr.length;
  const g1 = CASE_IDS.map(id => { const m=DATA[id].meta.margins_3way; return [m.full.margin, m.kept.margin, m.inv.margin]; });
  drawGroupedBars('t4-c1', g1, ['Full','Kept','Inv'], ['#3b82f6','#ef4444','#8b5cf6'], 0, '');
  const g2 = CASE_IDS.map(id => { const r=DATA[id].attn.attention_routing; return [mean(r.full.map(x=>x.kept_share*100)), mean(r.pre_ig_mean.map(x=>x.kept_share*100))]; });
  drawGroupedBars('t4-c2', g2, ['原图Full','替换后Kept'], ['#3b82f6','#ef4444'], 50, '%');
  const g3 = CASE_IDS.map(id => { const c=DATA[id]; return [c.vit.summary_stats.global_aggregation_mean*100, c.vit.cancellation.cancellation_ratio*100, c.vit.summary_stats.mixed_block_pct*100]; });
  drawGroupedBars('t4-c3', g3, ['全局聚合','正负抵消','2×2混合'], ['#a855f7','#0f766e','#f59e0b'], null, '%');

  const tb = document.getElementById('t4-table-body'); tb.innerHTML = '';
  CASE_IDS.forEach(id => {
    const c = DATA[id], m3 = c.meta.margins_3way, r = c.attn.attention_routing;
    const kf = mean(r.full.map(x=>x.kept_share*100)).toFixed(1), km = mean(r.pre_ig_mean.map(x=>x.kept_share*100)).toFixed(1);
    const vf = mean(r.full.map(x=>x.visual_mass*100)).toFixed(2), vm = mean(r.pre_ig_mean.map(x=>x.visual_mass*100)).toFixed(2);
    const tr = document.createElement('tr');
    tr.className = 'border-b border-[var(--border)] hover:bg-[var(--background)] cursor-pointer';
    tr.onclick = () => { state.tab = 'attn'; switchCase(id); };
    tr.innerHTML =
      `<td class="py-2 px-2 font-mono font-semibold text-[var(--primary)]">#${id}${id==='1291'?' (反例)':''}</td>` +
      `<td class="py-2 px-2">${c.meta.task}</td>` +
      `<td class="py-2 px-2 font-mono">${m3.full.margin.toFixed(2)} / <span class="${m3.kept.correct?'text-emerald-500':'text-rose-500'} font-bold">${m3.kept.margin>=0?'+':''}${m3.kept.margin.toFixed(2)}</span> / ${m3.inv.margin.toFixed(2)}</td>` +
      `<td class="py-2 px-2 font-mono">${kf}% → ${km}%</td>` +
      `<td class="py-2 px-2 font-mono">${vf}% → ${vm}%</td>` +
      `<td class="py-2 px-2 font-mono">${(c.vit.summary_stats.global_aggregation_mean*100).toFixed(1)}%</td>` +
      `<td class="py-2 px-2 font-mono">${(c.vit.cancellation.cancellation_ratio*100).toFixed(1)}%</td>` +
      `<td class="py-2 px-2 font-mono">${(c.vit.summary_stats.mixed_block_pct*100).toFixed(1)}%</td>` +
      `<td class="py-2 px-2 font-mono">${(c.sem.caption_jaccard_vs_full.kept*100).toFixed(0)}% / ${(c.sem.caption_jaccard_vs_full.inv*100).toFixed(0)}%</td>`;
    tb.appendChild(tr);
  });
}

function redrawActiveTab() {
  if (state.tab === 'attn') renderTab1();
  else if (state.tab === 'vit') renderTab2();
  else if (state.tab === 'sem') renderTab3();
  else renderTab4();
}

/* ================= EVENT LISTENERS ================= */
document.getElementById('t1-layer-sel').onchange = e => { state.t1LayerIdx = parseInt(e.target.value,10); renderTab1(); };
document.getElementById('t1-alpha').oninput = e => { state.t1Alpha = parseInt(e.target.value,10)/100; document.getElementById('t1-alpha-val').textContent=e.target.value+'%'; renderTab1(); };
document.getElementById('t1-sync-scale').onchange = e => { state.t1SyncScale = e.target.checked; renderTab1(); };
document.getElementById('t1-canvas').onmousemove = e => {
  const c = curCase(), origJ = c.meta.image_order[state.t1ImgPos] ?? 0, thumb = c.thumbnails[origJ], dec = getAttnDec(state.caseId, origJ);
  const rect = e.target.getBoundingClientRect(), [gh, gw] = thumb.group_hw;
  const gx = Math.min(gw-1, Math.max(0, Math.floor((e.clientX-rect.left)/rect.width*gw)));
  const gy = Math.min(gh-1, Math.max(0, Math.floor((e.clientY-rect.top)/rect.height*gh)));
  const gi = gy * gw + gx;
  let igSum = 0; for (let dy=0;dy<2;dy++) for (let dx=0;dx<2;dx++) igSum += dec.ig.data[(2*gy+dy)*dec.ig.w+(2*gx+dx)];
  const [gF, gM] = state.t1LayerIdx < 0 ? [dec.fullAvg, dec.meanAvg] : [dec.fullLayers[state.t1LayerIdx], dec.meanLayers[state.t1LayerIdx]];
  const af = gF.data[gi], am = gM.data[gi];
  document.getElementById('t1-hover-readout').textContent =
    `组 (${gy},${gx}) | 4-patch均值Pre-IG: ${(igSum/4).toExponential(2)} | kept_frac: ${dec.kf.data[gi].toFixed(2)} | 原图注意力: ${af.toExponential(2)} | 替换后: ${am.toExponential(2)} | Δ: ${(am-af)>=0?'+':''}${(am-af).toExponential(2)}`;
};

document.getElementById('t2-alpha').oninput = e => { state.t2Alpha = parseInt(e.target.value,10)/100; document.getElementById('t2-alpha-val').textContent=e.target.value+'%'; renderTab2(); };
document.getElementById('t2-left-canvas').onclick = e => {
  const c = curCase(), origJ = c.meta.image_order[state.t2ImgPos] ?? 0, [hp, wp] = c.thumbnails[origJ].patch_hw;
  const rect = e.target.getBoundingClientRect();
  state.t2SelYX = [Math.min(hp-1,Math.max(0,Math.floor((e.clientY-rect.top)/rect.height*hp))), Math.min(wp-1,Math.max(0,Math.floor((e.clientX-rect.left)/rect.width*wp)))];
  state.t2Anchor = null; state.t2ShowERF = false; renderTab2();
};
document.getElementById('t2-toggle-erf').onclick = () => {
  const c = curCase();
  if (!state.t2Anchor) { state.t2Anchor = c.vit.anchors[1]; state.t2ImgPos = Math.max(0, c.meta.image_order.indexOf(c.meta.key_image_index)); state.t2SelYX = [...state.t2Anchor.seat_yx]; }
  state.t2ShowERF = !state.t2ShowERF; renderTab2();
};

document.getElementById('t3-overlay-sel').onchange = e => { state.t3Overlay = e.target.value; renderTab3(); };
const t3Pick = e => {
  const rect = e.target.getBoundingClientRect(), [gh, gw] = curCase().sem.key_group_hw;
  const gx = Math.min(gw-1, Math.max(0, Math.floor((e.clientX-rect.left)/rect.width*gw)));
  const gy = Math.min(gh-1, Math.max(0, Math.floor((e.clientY-rect.top)/rect.height*gh)));
  const g = gy * gw + gx; if (g !== state.t3SelG) { state.t3SelG = g; renderTab3(); }
};
document.getElementById('t3-img-canvas').onclick = t3Pick;
document.getElementById('t3-img-canvas').onmousemove = t3Pick;

window.addEventListener('themechange', redrawActiveTab);
switchCase('1830');
</script>
</body>
</html>
"""

    out_html = OUT_DIR / 'interpretability_workbench.html'
    out_html.write_text(html_template.replace('__UNIFIED_JSON__', bundle_json), encoding='utf-8')
    print(f'Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB)', flush=True)


if __name__ == '__main__':
    main()
