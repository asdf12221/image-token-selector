"""Audit paired confidence measurements and report correct-vs-wrong IG effects."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_ig_answer_confidence import sha,CACHE,PERCENTS
from scripts.run_visual_ig_ablation import write_json
from evaluation.ig_answer_confidence import confidence


def avg(values):return statistics.mean(values)
def ci(values):
    m=avg(values);s=1.96*statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else 0
    return [m-s,m+s]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path);p.add_argument('--require-complete',action='store_true')
    args=p.parse_args();root=args.output
    manifest=json.loads((root/'manifest.json').read_text())
    assert sha(root/'selection_plan.jsonl')==manifest['plan_sha256']
    assert sha(ROOT/'datasets/SpinBench/test.jsonl')==manifest['dataset_sha256']
    for f,h in manifest['source_sha256'].items():assert sha(ROOT/f)==h,f
    plan={v['row_index']:v for v in map(json.loads,(root/'selection_plan.jsonl').read_text().splitlines())}
    results=[]
    for path in sorted((root/'rows').glob('*/result.json')):
        r=json.loads(path.read_text());item=plan[r['row_index']]
        assert r['gold']==item['gold'] and r['wrong']==item['wrong'] and r['gold']!=r['wrong']
        assert r['features_sha256']==item['features_sha256'] and r['gold_ig_sha256']==item['gold_ig_sha256']
        gold_path=CACHE/'gold'/f'{r["row_index"]:05d}.json';wrong_path=Path(r['wrong_ig_path'])
        assert sha(gold_path)==r['gold_ig_sha256'] and sha(wrong_path)==r['wrong_ig_sha256']
        g=json.loads(gold_path.read_text());w=json.loads(wrong_path.read_text())
        assert w['target_option']==r['wrong'] and g['target_option']==r['gold']
        assert r['original_candidate_correct']==item['original_candidate_correct']
        pairs={(c['target'],c['keep_percent']):c for c in r['conditions']};assert len(pairs)==8
        for target,attribution in [('gold',g),('wrong',w)]:
            assert attribution['tokens_per_image']==item['tokens_per_image'] and attribution['steps']==50
            for percent in PERCENTS:
                c=pairs[target,percent];assert c['target_option']==r[target]
                assert len(c['checks'])==len(attribution['scores'])
                for check,scores,n in zip(c['checks'],attribution['scores'],item['tokens_per_image']):
                    expected=sorted(range(n),key=lambda i:(-scores[i],i))[:n*percent//100]
                    assert check['kept_indices']==expected and check['tokens']==n and check['retained']==len(expected)
                    assert check['retained_unchanged'] and check['others_equal_original_mean']
        for c in [r['baseline_full'],r['baseline_all_mean']]+r['conditions']:
            probs=c['option_probabilities'];logits=c['option_logits'];assert set(probs)==set(logits)==set(r['letters'])
            assert abs(sum(probs.values())-1)<1e-10
            assert c['gold_probability']==probs[r['gold']] and c['wrong_probability']==probs[r['wrong']]
            top=max(r['letters'],key=lambda s:logits[s]);assert c['predicted_option']==top and c['candidate_correct']==(top==r['gold'])
            largest=max(logits.values());den=sum(math.exp(logits[s]-largest) for s in r['letters'])
            for s in r['letters']:assert abs(probs[s]-math.exp(logits[s]-largest)/den)<1e-12
            assert 0<=c['gold_full_vocabulary_probability']<=c['candidate_probability_mass']<=1.0001
        assert r['full_repeat_max_logit_difference']<=1e-6
        results.append(r)
    assert len(set(r['row_index'] for r in results))==len(results)
    complete=len(results)==manifest['expected']
    if args.require_complete:assert complete,'Incomplete question coverage'
    if not results:print('No completed measurements yet',flush=True);return
    def aggregate(rs):
        n=len(rs);groups=[]
        full=avg(r['baseline_full']['gold_probability'] for r in rs)
        for percent in PERCENTS:
            gold=[next(c for c in r['conditions'] if c['target']=='gold' and c['keep_percent']==percent) for r in rs]
            wrong=[next(c for c in r['conditions'] if c['target']=='wrong' and c['keep_percent']==percent) for r in rs]
            diff=[a['gold_probability']-b['gold_probability'] for a,b in zip(gold,wrong)]
            gf=[c['gold_probability']-r['baseline_full']['gold_probability'] for c,r in zip(gold,rs)]
            wf=[c['gold_probability']-r['baseline_full']['gold_probability'] for c,r in zip(wrong,rs)]
            groups.append(dict(keep_percent=percent,count=n,
                gold_target_mean_gold_probability=avg(c['gold_probability'] for c in gold),
                wrong_target_mean_gold_probability=avg(c['gold_probability'] for c in wrong),
                paired_gold_minus_wrong_mean=avg(diff),paired_mean_difference_ci95_normal=ci(diff),
                gold_selection_higher_fraction=sum(x>0 for x in diff)/n,
                gold_selection_equal_fraction=sum(x==0 for x in diff)/n,
                gold_target_vs_full_mean_difference=avg(gf),wrong_target_vs_full_mean_difference=avg(wf),
                gold_target_vs_full_increased_fraction=sum(x>0 for x in gf)/n,
                wrong_target_vs_full_increased_fraction=sum(x>0 for x in wf)/n,
                gold_target_candidate_accuracy=avg(c['candidate_correct'] for c in gold),
                wrong_target_candidate_accuracy=avg(c['candidate_correct'] for c in wrong),
                gold_target_mean_gold_full_vocab_probability=avg(c['gold_full_vocabulary_probability'] for c in gold),
                wrong_target_mean_gold_full_vocab_probability=avg(c['gold_full_vocabulary_probability'] for c in wrong),
                gold_target_mean_candidate_mass=avg(c['candidate_probability_mass'] for c in gold),
                wrong_target_mean_candidate_mass=avg(c['candidate_probability_mass'] for c in wrong),
                gold_target_mean_gold_wrong_logit_margin=avg(c['gold_minus_fixed_wrong_logit'] for c in gold),
                wrong_target_mean_gold_wrong_logit_margin=avg(c['gold_minus_fixed_wrong_logit'] for c in wrong)))
        return dict(count=n,full_mean_gold_probability=full,
            full_mean_gold_full_vocab_probability=avg(r['baseline_full']['gold_full_vocabulary_probability'] for r in rs),
            full_candidate_accuracy=avg(r['baseline_full']['candidate_correct'] for r in rs),
            all_mean_gold_probability=avg(r['baseline_all_mean']['gold_probability'] for r in rs),
            all_mean_candidate_accuracy=avg(r['baseline_all_mean']['candidate_correct'] for r in rs),results=groups)
    summary=dict(complete=complete,completed=len(results),expected=manifest['expected'],updated_at=time.strftime('%F %T'),
        overall=aggregate(results),original_correct_subset=aggregate([r for r in results if r['original_candidate_correct']]) if any(r['original_candidate_correct'] for r in results) else None,
        original_wrong_subset=aggregate([r for r in results if not r['original_candidate_correct']]) if any(not r['original_candidate_correct'] for r in results) else None,
        reused_wrong_cache=sum(r['wrong_ig_source']=='historical_model_cache' for r in results),
        new_wrong_cache=sum(r['wrong_ig_source']=='new_wrong_cache' for r in results),masks_and_probabilities_verified=True)
    write_json(root/'summary.json',summary)
    paired=[]
    for r in results:
        for percent in PERCENTS:
            g=next(c for c in r['conditions'] if c['target']=='gold' and c['keep_percent']==percent)
            w=next(c for c in r['conditions'] if c['target']=='wrong' and c['keep_percent']==percent)
            paired.append(dict(row_index=r['row_index'],task=r['task'],keep_percent=percent,gold=r['gold'],wrong=r['wrong'],
                original_candidate_correct=r['original_candidate_correct'],full_Pgold=r['baseline_full']['gold_probability'],
                gold_selection_Pgold=g['gold_probability'],wrong_selection_Pgold=w['gold_probability'],difference=g['gold_probability']-w['gold_probability']))
    with (root/'paired_confidences.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    s=summary['overall'];lines=['# 正确与错误答案 IG 选区后的置信度对照','',f'完成 {len(results)}/{manifest["expected"]} 题；全量完成：{complete}。',
        '正确目标为标准答案；错误目标为原图下 logit 最高的错误选项，两者都在干预前固定。其余 token 按原实验换成同图均值。',
        '主指标 P(正确答案) 为仅在候选字母之间归一化的 next-token softmax；完整词表概率与选项概率总质量也单独记录。',
        f'原图平均 P(正确答案)：{s["full_mean_gold_probability"]:.2%}；全部均值平均 P(正确答案)：{s["all_mean_gold_probability"]:.2%}。',
        '','|保留比例|正确目标选区后 P(正确答案)|错误目标选区后 P(正确答案)|配对差值 / 百分点|正确选区概率更高的题目比例|','|---|---:|---:|---:|---:|']
    for v in s['results']:
        lines.append(f'|{v["keep_percent"]}%|{v["gold_target_mean_gold_probability"]:.2%}|{v["wrong_target_mean_gold_probability"]:.2%}|{100*v["paired_gold_minus_wrong_mean"]:+.2f}|{v["gold_selection_higher_fraction"]:.2%}|')
    lines+=['','|保留比例|正确选区相对原图概率变化 / 百分点|错误选区相对原图概率变化 / 百分点|正确选区选项准确率|错误选区选项准确率|','|---|---:|---:|---:|---:|']
    for v in s['results']:
        lines.append(f'|{v["keep_percent"]}%|{100*v["gold_target_vs_full_mean_difference"]:+.2f}|{100*v["wrong_target_vs_full_mean_difference"]:+.2f}|{v["gold_target_candidate_accuracy"]:.2%}|{v["wrong_target_candidate_accuracy"]:.2%}|')
    lines+=['','以上准确率为候选选项 logits 的 argmax，不等同于之前的自由生成解析准确率。两组都使用标准答案参与目标构造，是 oracle 机制分析。',
        '不能只看各自目标分数是否升高；主要比较同一题在两种选区下对同一个正确答案的概率，以及相对原图的变化。',
        'summary.json 另外给出原模型答对/答错子集、完整词表正确答案概率、选项总概率质量、logit 差及配对平均差的正态近似 95% 区间；paired_confidences.csv 保留逐题配对值。',
        '部分完成阶段存在任务顺序偏差；不能将局部均值当作全量结论。']
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(completed=len(results),complete=complete,overall=s),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
