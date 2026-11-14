"""Validate masks, cache audits and paired generated-answer accuracy."""
import argparse
import json
import math
from pathlib import Path
import random
import hashlib
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_value_factor_sweep import sha,CACHE,BASELINE,PERCENTS,TARGETS,FACTORS
from scripts.run_visual_ig_ablation import write_json
from evaluation.protocols import load_rows,score


def summarize(output,require_complete=False):
    m=json.loads((output/'manifest.json').read_text())
    assert sha(output/'selection_plan.jsonl')==m['plan_sha256']
    assert sha(BASELINE)==m['baseline_sha256']
    for f,h in m['source_sha256'].items():assert sha(ROOT/f)==h,f
    plan={x['row_index']:x for x in map(json.loads,(output/'selection_plan.jsonl').read_text().splitlines())}
    dataset=load_rows('spinbench')
    records=[]
    for path in sorted((output/'rows').glob('*/result.json')):
        r=json.loads(path.read_text());index=r['row_index'];item=plan[index]
        assert r['gold']==item['gold'] and r['features_sha256']==item['features_sha256']
        attrs={}
        for target in ('model','gold'):
            p=CACHE/target/f'{index:05d}.json';assert sha(p)==r['ig_sha256'][target]==item[f'{target}_ig_sha256']
            attrs[target]=json.loads(p.read_text())
        assert len(r['conditions'])==len(TARGETS)*len(PERCENTS)*len(FACTORS)
        assert {(c['target'],c['percent'],c['factor']) for c in r['conditions']}=={(t,p,f) for t in TARGETS for p in PERCENTS for f in FACTORS}
        for c in [r['baseline_identity']]+r['conditions']:
            assert score('spinbench',dataset[index],c['prediction'])==c['score']
            logits=c['option_logits'];z=max(logits.values());denom=sum(math.exp(x-z) for x in logits.values())
            assert abs(c['gold_probability']-math.exp(logits[r['gold']]-z)/denom)<1e-12
        for c in r['conditions']:
            offset=0;selected=0
            attr=attrs['gold' if c['target']=='gold' else 'model']
            assert len(c['selection'])==len(item['tokens_per_image'])
            for image,(check,n,scores) in enumerate(zip(c['selection'],item['tokens_per_image'],attr['scores'])):
                order=sorted(range(n),key=lambda j:(-scores[j],j))
                if c['target']=='random':
                    order=list(range(n));seed=int.from_bytes(hashlib.sha256(f'{m["seed"]}:{index}:{image}'.encode()).digest()[:8],'big')
                    random.Random(seed).shuffle(order)
                expected=order[:n*c['percent']//100]
                assert check['selected_indices']==expected
                assert check['sequence_positions']==[r['visual_sequence_positions'][offset+j] for j in expected]
                assert all(j<r['prompt_length']-1 for j in check['sequence_positions'])
                selected+=len(expected);offset+=n
            assert offset==len(r['visual_sequence_positions'])
            assert c['factor'] in m['factors']
            assert [a['layer'] for a in c['projection_audit']]==[3,7,11,15,19,23,27,31]
            assert all(a['selected']==selected and a['qk_projection_unmodified'] and a['unselected_values_unchanged'] and a['selected_values_exact'] for a in c['projection_audit'])
        records.append(r)
    assert len(records)==len({r['row_index'] for r in records})
    if require_complete:assert len(records)==m['expected'],'Incomplete rows'
    if not records:return None
    n=len(records);base=sum(r['baseline_identity']['score']['correct'] for r in records)
    groups=[]
    for factor in FACTORS:
        for target in TARGETS:
            for percent in PERCENTS:
                pairs=[(r,next(c for c in r['conditions'] if (c['target'],c['percent'],c['factor'])==(target,percent,factor))) for r in records]
                correct=sum(c['score']['correct'] for r,c in pairs)
                diffs=[c['gold_probability']-r['baseline_identity']['gold_probability'] for r,c in pairs]
                groups.append(dict(factor=factor,target=target,percent=percent,correct=correct,count=n,accuracy=correct/n,
                    delta_accuracy=(correct-base)/n,
                    gained=sum(c['score']['correct'] and not r['baseline_identity']['score']['correct'] for r,c in pairs),
                    lost=sum(r['baseline_identity']['score']['correct'] and not c['score']['correct'] for r,c in pairs),
                    mean_gold_probability=statistics.mean(c['gold_probability'] for r,c in pairs),
                    paired_gold_probability_change=statistics.mean(diffs),
                    changed_first_logits=sum(c['option_logits']!=r['baseline_identity']['option_logits'] for r,c in pairs)))
    summary=dict(updated_at=time.strftime('%F %T'),completed=n,expected=m['expected'],complete=n==m['expected'],
        baseline_identity_correct=base,baseline_identity_accuracy=base/n,
        baseline_identity_vs_historical_score_mismatches=[r['row_index'] for r in records if r['baseline_identity']['score']['correct']!=r['historical_correct']],
        groups=groups)
    anchor_path=ROOT/m['anchor_campaign']/'summary.json'
    assert sha(anchor_path)==m['anchor_summary_sha256']
    anchor=json.loads(anchor_path.read_text());assert anchor['complete']
    summary['factor2_full_dataset_anchor']=anchor['groups']
    write_json(output/'summary.json',summary)
    lines=['# SpinBench：IG选区 v_proj增强系数3/4/8对照',f'已完成 {n}/{m["expected"]}。'+('全量结果。' if summary['complete'] else '部分结果有任务顺序偏差，不作全量结论。'),
        f'配对基线：{100*base/n:.2f}%；历史完整视觉基线65.68%。',
        '按图选IG前p%的位置作为增强对象，仅直接修改8层full attention的v_proj输出。其他层的激活和缓存可随前向传播自然改变。',
        '原图特征不填均值，不复制、不加噪声。标准完整prefill中，在V投影后、写入缓存与attention加权前增强；不拆分提示，不修改decode文本token。',
        '', '|系数|选区|比例|正确数|准确率|相对配对基线/百分点|原错变对|原对变错|正确选项概率变化|',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f'|{g["factor"]:g}×|{g["target"]}|{g["percent"]}%|{g["correct"]}|{100*g["accuracy"]:.2f}%|{100*g["delta_accuracy"]:+.2f}|{g["gained"]}|{g["lost"]}|{g["paired_gold_probability_change"]:+.4f}|')
    lines+=['','Gold选择使用标签，为oracle对照。此为LoRe启发的V增强适配：已有IG选区，冻结权重，前向期间增强V，不是生成box后修改cache。',
        '候选字母next-token概率与历史自由生成准确率分别报告；评分沿用原生成协议。']
    lines+=['','## 原2倍增强参照（全部2739题）','','|选区|比例|准确率|','|---|---:|---:|']
    for g in anchor['groups']:lines.append(f'|{g["target"]}|{g["percent"]}%|{100*g["accuracy"]:.2f}%|')
    (output/'comparison.md').write_text('\n\n'.join(lines[:5])+'\n\n'+'\n'.join(lines[5:])+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--require-complete',action='store_true')
    a=p.parse_args();r=summarize(a.output,a.require_complete);print(json.dumps(r,ensure_ascii=False))
