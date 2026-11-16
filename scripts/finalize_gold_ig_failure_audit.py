"""Audit completed counterfactuals and export a local residual-error browser."""
import collections
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/gold-ig-failure-analysis-20261116'
def read(p):return json.loads(p.read_text())
def write(p,r):p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    rows=read(OUT/'rows.json');assert len(rows)==2739
    failures=[r for r in rows if not r['positive_correct']];assert len(failures)==601
    phases=[('restoration','probe_gold_ig_failure_restoration.py',45),('long-generation','probe_gold_ig_failure_generation.py',32),('face-option-swap','probe_gold_ig_face_option_swap.py',94)]
    audit=dict(questions=2739,failures=601,phases={})
    snapshot=OUT/'sources';snapshot.mkdir(exist_ok=True)
    for phase,source,expected in phases:
        directory=OUT/phase;manifest=read(directory/'manifest.json')
        assert sha(ROOT/'scripts'/source)==manifest['source_sha256']
        rr=[read(p) for p in sorted((directory/'rows').glob('*.json'))]
        selected=manifest.get('indices',[r['row_index'] for r in manifest.get('selected',[])])
        assert len(rr)==expected and sorted(r['row_index'] for r in rr)==selected
        audit['phases'][phase]=dict(count=len(rr),expected=expected,complete=True,source_sha_exact=True)
        if phase=='restoration':
            summary=dict(count=len(rr),expected=expected,complete=True,conditions={},policy=manifest['policy'])
            for key in rr[0]['conditions']:
                v=[r['conditions'][key] for r in rr]
                summary['conditions'][key]=dict(candidate_correct=sum(x['candidate_correct'] for x in v),
                    mean_margin=sum(x['margin'] for x in v)/expected,mean_gold_probability=sum(x['gold_probability'] for x in v)/expected)
            parity={}
            for key,histkey in [('positive','positive'),('full','original')]:
                diffs=[]
                for r in rr:
                    h=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{r["row_index"]:05d}.json')
                    m=h['conditions']['main']['measure'] if histkey=='positive' else h['original_measure']
                    diffs.extend(abs(a-b) for a,b in zip(r['conditions'][key]['logits'],m['option_logits']))
                    assert r['conditions'][key]['candidate_prediction']==m['candidate_prediction']
                parity[key]=max(diffs)
            summary['max_cached_logit_delta']=parity
        elif phase=='long-generation':
            summary=dict(count=len(rr),expected=expected,complete=True,strata={},policy=manifest['policy'])
            for stratum in sorted(set(r['stratum'] for r in rr)):
                v=[r for r in rr if r['stratum']==stratum]
                summary['strata'][stratum]=dict(count=len(v),official_correct=sum(x['score']['correct'] for x in v),
                    explicit_correct=sum(x['explicit_answer_correct'] is True for x in v),no_explicit_answer=sum(x['explicit_answer'] is None for x in v),
                    budget_exhausted=sum(x['budget_exhausted'] for x in v))
            for r in rr:
                h=read(ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{r["row_index"]:05d}.json')['conditions']['main']
                assert r['generated_token_ids'][:len(h['generated_token_ids'])]==h['generated_token_ids']
            summary['all_128_prefix_exact']=True
        else:
            summary=dict(count=len(rr),expected=expected,complete=True,conditions={},policy=manifest['policy'])
            for key in ['full','positive']:
                v=[r['conditions'][key] for r in rr]
                summary['conditions'][key]=dict(original_correct=sum(x['original_correct'] for x in v),swapped_correct=sum(x['correct'] for x in v),
                    original_B=sum(x['original_prediction']=='B' for x in v),swapped_B=sum(x['prediction']=='B' for x in v),
                    letter_unchanged=sum(x['letter_unchanged'] for x in v),semantic_choice_unchanged=sum(x['semantic_choice_unchanged'] for x in v))
        write(directory/'summary.json',summary)
        (snapshot/source).write_bytes((ROOT/'scripts'/source).read_bytes())
    audit['offline_analysis_source_sha_exact']=read(OUT/'summary.json')['source_sha256']==sha(ROOT/'scripts/analyze_gold_ig_failures.py')
    assert audit['offline_analysis_source_sha_exact']
    for name in ['analyze_gold_ig_failures.py','finalize_gold_ig_failure_audit.py','plot_gold_ig_failures.py']:
        (snapshot/name).write_bytes((ROOT/'scripts'/name).read_bytes())
    labels={}
    for task in ['face_rotation_classification_own_perspective','face_rotation_classification_viewer_perspective','infinigen_mental_rotation']:
        v=[r for r in rows if r['task']==task]
        labels[task]={c:dict(count=sum(x['gold']==c for x in v),full_correct=sum(x['gold']==c and x['baseline_correct'] for x in v),
            positive_correct=sum(x['gold']==c and x['positive_correct'] for x in v),predictions=dict(collections.Counter(x['parsed'] for x in v if x['gold']==c))) for c in sorted(set(x['gold'] for x in v))}
    write(OUT/'label_confusions.json',labels);write(OUT/'audit.json',audit)
    long={p.stem:read(p) for p in (OUT/'long-generation/rows').glob('*.json')}
    for r in failures:
        if f'{r["row_index"]:05d}' in long:r['long_generation']=long[f'{r["row_index"]:05d}']
    data=json.dumps(failures,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>Gold-IG 残余错误浏览器</title>
<style>body{font:15px system-ui;margin:24px;color:#233;background:#fafafa}h1{font-size:24px}select,input{padding:8px;margin:6px}main{display:grid;grid-template-columns:48% 52%;gap:18px}#list{max-height:76vh;overflow:auto}table{border-collapse:collapse;width:100%;background:white}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}tr:hover{background:#e6f1ed;cursor:pointer}#detail{white-space:pre-wrap;background:white;padding:20px;max-height:72vh;overflow:auto;border:1px solid #ddd}small{color:#667} @media(max-width:1000px){main{display:block}}</style>
<h1>Gold-positive 后仍答错的 601 题</h1><p>只做错误诊断；保持历史评分不变。题型、退步和截断筛选可组合。点击一行查看题目、原始输出、置信度与已有预算对照。</p>
<select id="task"><option value="">全部题型</option></select><select id="kind"><option value="">全部错误</option><option value="lost">原对 → 筛选后错</option><option value="persistent_wrong">原错 → 仍错</option><option value="truncated">达到 128 token 上限</option><option value="candidate_right">候选排序对、生成评分错</option></select><input id="search" placeholder="题号或关键词"><span id="count"></span>
<main><div id="list"><table><thead><tr><th>题号</th><th>题型</th><th>标准/输出</th><th>P(标准)</th></tr></thead><tbody id="body"></tbody></table></div><div id="detail">选择一题查看详情。</div></main>
<script id="data" type="application/json">DATA</script><script>
const data=JSON.parse(document.getElementById('data').textContent),task=document.getElementById('task'),kind=document.getElementById('kind'),search=document.getElementById('search'),body=document.getElementById('body'),detail=document.getElementById('detail');
for(const t of [...new Set(data.map(r=>r.task))].sort()){const o=document.createElement('option');o.value=t;o.textContent=t;task.append(o)}
function show(r){let s=`题号 ${r.row_index}　题型 ${r.task}\\n${r.group==='lost'?'原对 → 筛选后错':'原错 → 仍错'}\\n标准答案：${r.gold}　解析答案：${r.parsed}　候选最高分：${r.candidate_prediction}\\n标准候选概率：${r.original_gold_probability.toFixed(4)} → ${r.gold_probability.toFixed(4)}\\n标准减最佳错误项 margin：${r.original_margin.toFixed(3)} → ${r.margin.toFixed(3)}\\n标准 logit 变化：${r.gold_logit_delta.toFixed(3)}；掩码后最佳错误项 logit 变化：${r.fixed_competitor_logit_delta.toFixed(3)}\\n保留比例：${(100*r.retained_fraction).toFixed(1)}%；生成 token：${r.generated_tokens}；截断：${r.budget_exhausted}\\n\\n题目：\\n${r.problem}\\n\\n完整视觉输出：\\n${r.baseline_prediction}\\n\\nGold-positive 输出：\\n${r.prediction}\\n\\nGold-IG 前 50% 输出：\\n${r.top50_prediction}\\n\\n不同预算的候选排序对照（非自由生成）：\\n${JSON.stringify(r.controls,null,2)}\\n\\n元数据：\\n${JSON.stringify(r.metadata,null,2)}`;
if(r.long_generation)s+=`\\n\\n延长至 768 token 的输出（固定诊断子集）：\\n${r.long_generation.prediction}\\n明确答案：${r.long_generation.explicit_answer}`;detail.textContent=s}
function render(){const query=search.value.trim().toLowerCase();const rr=data.filter(r=>(!task.value||r.task===task.value)&&(!kind.value||r.group===kind.value||(kind.value==='truncated'&&r.budget_exhausted)||(kind.value==='candidate_right'&&r.candidate_correct))&&(!query||(`${r.row_index} ${r.task} ${r.problem} ${r.prediction}`).toLowerCase().includes(query)));body.replaceChildren();for(const r of rr){const tr=document.createElement('tr');for(const value of [r.row_index,r.task,`${r.gold} / ${r.parsed??'未解析'}`,r.gold_probability.toFixed(3)]){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>show(r);body.append(tr)}document.getElementById('count').textContent=`${rr.length} 题`}
task.onchange=kind.onchange=search.oninput=render;render();</script></html>'''
    (OUT/'failure_browser.html').write_text(html.replace('DATA',data))
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
