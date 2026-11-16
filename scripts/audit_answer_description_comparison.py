"""Audit final choices separately from the official first-letter fallback."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re


def final_answer(text):
    tags=re.findall(r'<answer>\s*([A-D])\s*</answer>',text,re.I)
    if tags:return tags[-1].upper(),'answer_tag'
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    if lines:
        m=re.fullmatch(r'(?:\*\*)?\(?([A-D])\)?[.]?(?:\*\*)?',lines[-1])
        if m:return m[1],'terminal_letter'
        m=re.search(r'\\boxed\{\s*([A-D])\s*\}',lines[-1])
        if m:return m[1],'terminal_boxed_letter'
    patterns=[r'(?:correct (?:answer|image|option)|final answer|answer)\s*(?:is|:)\s*(?:\*\*)?\(?([A-D])\b',
              r'(?:therefore|thus|hence|based on this)[\s\S]{0,180}?\boption\s+(?:\*\*)?([A-D])\b']
    hits=[]
    for p in patterns:
        hits.extend((m.start(),m[1].upper()) for m in re.finditer(p,text,re.I))
    if hits:return max(hits)[1],'explicit_conclusion'
    return None,'unresolved'


def main(output):
    manifest=json.loads((output/'manifest.json').read_text())
    records=[json.loads((output/'rows'/f'{p["row_index"]:05d}.json').read_text())for p in manifest['plan']]
    assert len(records)==10
    audit=[]
    counts={c:dict(n=0,correct=0,unresolved=0,official_disagreements=0,truncated=0) for c in ['full_answer','mean_answer']}
    for r in records:
        assert set(r['conditions'])==set(manifest['conditions'])
        item=dict(row_index=r['row_index'],task=r['task'],gold=r['gold'],conditions={})
        for c,v in r['conditions'].items():
            assert v['generation']['ended_with_eos'] and not v['generation']['budget_exhausted']
            if c.startswith('full_'):
                assert all(x['exactly_equal'] and x['max_absolute_difference']==0 for x in v['live_vision_vs_cached_features'])
            if c.endswith('_description'):
                headings=re.findall(r'(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?Image[ \t]+(\d+)(?:[ \t]*:|[ \t]*(?:\*\*)?[ \t]*$)',v['prediction'])
                observed=[int(s)for s in headings];expected=list(range(1,len(r['images'])+1))
                item['conditions'][c]=dict(generated_tokens=v['generation']['generated_tokens'],
                    expected_image_headings=expected,observed_image_headings=observed,
                    image_headings_complete=observed==expected)
            else:
                a,rule=final_answer(v['prediction']);correct=a==r['gold'];official=v['score']['parsed']
                ct=counts[c];ct['n']+=1;ct['correct']+=correct;ct['unresolved']+=a is None
                ct['official_disagreements']+=a!=official;ct['truncated']+=v['generation']['budget_exhausted']
                item['conditions'][c]=dict(final_answer=a,extraction_rule=rule,correct=correct,official_parsed=official,official_correct=v['score']['correct'])
        audit.append(item)
    paired=dict(gained=sum(not r['conditions']['full_answer']['correct']and r['conditions']['mean_answer']['correct']for r in audit),
                lost=sum(r['conditions']['full_answer']['correct']and not r['conditions']['mean_answer']['correct']for r in audit))
    heading_errors=[dict(row_index=r['row_index'],condition=c,**v) for r in audit for c,v in r['conditions'].items()
                    if c.endswith('_description') and not v['image_headings_complete']]
    report=dict(complete=True,n=10,total_outputs=40,all_naturally_ended=True,
        all_image_description_headings_complete=not heading_errors,image_heading_errors=heading_errors,
        all_live_original_features_exactly_equal_cached=True,counts=counts,paired=paired,rows=audit,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'final_answer_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    summary=output/'summary.json'
    if summary.exists() and not (output/'native_parser_summary.json').exists():
        (output/'native_parser_summary.json').write_bytes(summary.read_bytes())
    summary.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    table=['## 最终选项人工可核对审计','',
        '以下依据明确的最终选择计分；官方 first-letter fallback 可能抓到分析中的 A，另行保留用于对照。十题为机制观察样本，不能用来估计整体增益。','',
        '| Row | 正确答案 | 原图最终选择 | 均值替换最终选择 | 原图是否正确 | 均值替换是否正确 |',
        '|---|---|---|---|---|---|']
    h=['<aside style="border:2px solid #366;padding:16px"><h2>最终选择审计</h2><p>按输出末尾明确选择核对，避免官方解析器误抓分析中的 A。十题用于机制观察，不能据此估计整体增益。</p><table border="1" cellpadding="6"><tr><th>Row</th><th>Gold</th><th>原图最终选择</th><th>均值替换最终选择</th></tr>']
    for r in audit:
        a=r['conditions']['full_answer'];b=r['conditions']['mean_answer']
        table.append(f'| {r["row_index"]} | {r["gold"]} | {a["final_answer"]} | {b["final_answer"]} | {a["correct"]} | {b["correct"]} |')
        h.append(f'<tr><td>{r["row_index"]}</td><td>{r["gold"]}</td><td>{a["final_answer"]} ({a["correct"]})</td><td>{b["final_answer"]} ({b["correct"]})</td></tr>')
    errors='；'.join(f'Row {r["row_index"]} {r["condition"]}: 输入 {len(r["expected_image_headings"])} 图，输出标题 {r["observed_image_headings"]}'for r in heading_errors)
    h.append('</table><p>全部 40 条输出自然结束；原图实时视觉特征与缓存完全一致。</p><p>描述图数异常：'+html.escape(errors or '无')+'</p></aside>')
    table.extend(['','描述图数异常：'+(errors or '无'),''])
    md=output/'comparison.md';s=md.read_text().split('## 最终选项人工可核对审计')[0];md.write_text(s+'\n'+'\n'.join(table)+'\n')
    hp=output/'comparison.html';s=hp.read_text();s=re.sub(r'<aside[\s\S]*?</aside>','',s)
    s=s.replace('<h1>十题四条件对照</h1>','<h1>十题四条件对照</h1>'+''.join(h));hp.write_text(s)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
