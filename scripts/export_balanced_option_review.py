"""Export auditable per-question explanations, local thumbnails and stage plots."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = Path('/home/jingyue/icml2027/datasets/SpinBench')


def strip_ids(value):
    if isinstance(value, dict):
        return {k: strip_ids(v) for k, v in value.items() if k != 'generated_token_ids'}
    if isinstance(value, list):
        return [strip_ids(v) for v in value]
    return value


def main(out):
    from PIL import Image, ImageOps
    records = json.loads((out / 'review_records.json').read_text())
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['complete'] and len(records) == 2739
    thumbs = out / 'thumbnails'; thumbs.mkdir(exist_ok=True)
    for row in records:
        row['thumbnails'] = []
        for name in row['images']:
            target = thumbs / (hashlib.sha256(name.encode()).hexdigest()[:20] + '.jpg')
            if not target.exists():
                with Image.open(RESOURCE / name) as im:
                    im = ImageOps.exif_transpose(im).convert('RGB')
                    im.thumbnail((256, 256)); im.save(target, quality=82)
            row['thumbnails'].append('thumbnails/' + target.name)
    data = json.dumps(strip_ids(records), ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    template = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>选项打乱逐题复核</title>
<style>body{font:14px system-ui;background:#f5f6f7;color:#223;margin:22px}h1{font-size:23px}select,input{padding:8px;margin:4px}main{display:grid;grid-template-columns:30% 70%;gap:16px}#list{max-height:78vh;overflow:auto}#detail{max-height:78vh;overflow:auto;background:white;padding:18px}table{border-collapse:collapse;width:100%}td,th{padding:7px;text-align:left;border-bottom:1px solid #ddd}tr:hover{background:#dcebe7;cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px system-ui;line-height:1.55}figure{display:inline-block;margin:5px;vertical-align:top}img{max-width:180px;max-height:160px}section{border-top:1px solid #ccd;padding:8px 0}.bad{color:#a32}small{color:#567}@media(max-width:900px){main{display:block}}</style>
<h1>全部 2,739 题：多顺序解释、投票与逐题复核</h1>
<p>所有答案均映射回原始选项。标准答案仅供事后核对；生成与选择不读取标准答案。Gold-positive 掩码来自原始题目的 oracle 归因。格式通过及同模型复核不保证视觉解释正确。</p>
<select id="condition"><option value="full">完整视觉</option><option value="frozen_gold_positive">固定 Gold-positive 掩码</option></select>
<select id="task"><option value="">全部题型</option></select><select id="filter"><option value="">全部题目</option><option value="oldfail">历史 Gold-positive 601 道错题</option><option value="wrong">当前复核后错误 / 弃答</option><option value="disagree">排列之间不一致</option><option value="changed">复核改变投票</option><option value="harm">复核将正确投票改错</option><option value="invalid">存在无效输出 / 重试</option></select>
<input id="search" placeholder="题号或题目关键词"><span id="count"></span>
<main><div id="list"><table><thead><tr><th>题号</th><th>标准</th><th>原序 / 投票 / 复核</th></tr></thead><tbody id="body"></tbody></table></div><div id="detail">点击题目查看解释和原始图像缩略图。</div></main>
<script id="data" type="application/json">DATA</script><script>
const data=JSON.parse(document.getElementById('data').textContent),el=id=>document.getElementById(id),condition=el('condition'),task=el('task'),filter=el('filter'),search=el('search'),body=el('body'),detail=el('detail');
for(const t of [...new Set(data.map(r=>r.task))].sort()){const o=document.createElement('option');o.value=t;o.textContent=t;task.append(o)}
const invalid=c=>!c.review.quality.valid||c.trials.some(t=>t.attempts.length>1||!t.quality.valid);
function text(parent,tag,s){const x=document.createElement(tag);x.textContent=s;parent.append(x);return x}
function show(r){detail.replaceChildren();const c=r.conditions[condition.value];text(detail,'h2',`题号 ${r.row_index} · ${r.task}`);text(detail,'p',`原始标准 ${r.gold}；原顺序 ${c.trials[0].mapped_answer??'弃答'}；投票 ${c.vote.winner??'弃答'}；复核后 ${c.selected_answer??'弃答'}；选择来源 ${c.selection_source}`);
const images=document.createElement('div');r.thumbnails.forEach((src,i)=>{const f=document.createElement('figure'),im=document.createElement('img');im.src=src;im.loading='lazy';f.append(im);text(f,'figcaption',`原始图像 ${i+1}`);images.append(f)});detail.append(images);text(detail,'pre',r.problem);
for(const t of c.trials){const s=document.createElement('section');text(s,'h3',`排列 ${t.permutation_index}：${t.new_to_original.map((v,k)=>String.fromCharCode(65+k)+' → 原'+String.fromCharCode(65+v)).join('；')}`);text(s,'p',`图像顺序：${t.image_order.map(i=>i+1).join(', ')}；映射答案 ${t.mapped_answer??'无效'}；${t.quality.valid?'格式通过':t.quality.errors.join(', ')}`);t.attempts.forEach((a,k)=>{text(s,'small',`第 ${k+1} 次输出 · ${a.generated_tokens} token · ${a.quality.valid?'格式通过':a.quality.errors.join(', ')}`);text(s,'pre',a.prediction)});detail.append(s)}
const review=document.createElement('section');text(review,'h3','原始图像与全部解释的同模型复核');text(review,'pre',c.review.prediction);text(review,'p',`有效：${c.review.quality.valid}；质量标记：${c.review.quality.errors.join(', ')||'无'}；投票计数 ${JSON.stringify(c.vote.counts)}`);detail.append(review)}
function render(){const query=search.value.trim().toLowerCase();const rr=data.filter(r=>{const c=r.conditions[condition.value],f=filter.value;return(!task.value||r.task===task.value)&&(!query||(`${r.row_index} ${r.problem} ${r.task}`).toLowerCase().includes(query))&&(!f||(f==='oldfail'&&!r.old_positive_correct)||(f==='wrong'&&c.selected_answer!==r.gold)||(f==='disagree'&&c.vote.disagreement)||(f==='changed'&&c.selected_answer!==c.vote.winner)||(f==='harm'&&c.vote.winner===r.gold&&c.selected_answer!==r.gold)||(f==='invalid'&&invalid(c)))});body.replaceChildren();el('count').textContent=`${rr.length} 题`;for(const r of rr){const c=r.conditions[condition.value],tr=document.createElement('tr');for(const value of [r.row_index,r.gold,`${c.trials[0].mapped_answer??'—'} / ${c.vote.winner??'—'} / ${c.selected_answer??'—'}`])text(tr,'td',value);if(c.selected_answer!==r.gold)tr.className='bad';tr.onclick=()=>show(r);body.append(tr)}if(rr.length)show(rr[0])}
for(const x of [condition,task,filter,search])x.addEventListener('input',render);render();
</script></html>'''
    (out / 'review_browser.html').write_text(template.replace('DATA', data))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, (key, name) in enumerate([('full', 'Full vision'), ('frozen_gold_positive', 'Frozen Gold-positive')]):
        stages = summary['cohorts']['all'][key]['stages']
        values = [100 * stages[s]['accuracy'] for s in ['identity', 'vote', 'reviewed']]
        bars = ax.bar([i + (j - .5) * .35 for i in range(3)], values, width=.34, label=name)
        ax.bar_label(bars, fmt='%.2f%%', padding=3)
    ax.set(xticks=range(3), xticklabels=['Original order + explanation', 'Mapped vote', 'Evidence review'], ylabel='Accuracy (%)', ylim=(0, 100))
    ax.legend(); fig.tight_layout(); fig.savefig(out / 'stage_accuracy.png', dpi=180); plt.close(fig)
    print(json.dumps(dict(questions=len(records),browser_bytes=(out/'review_browser.html').stat().st_size,thumbnails=len(list(thumbs.glob('*.jpg'))))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, default=ROOT/'results/balanced-options-full-20261116')
    main(p.parse_args().output)
