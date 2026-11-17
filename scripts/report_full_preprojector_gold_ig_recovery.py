"""Full campaign audit with exact native/IG-endpoint precision recovery checks."""
import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
RESOURCE=Path('/home/jingyue/icml2027')
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json
from scripts.run_full_preprojector_gold_ig import CONDITIONS,sha
from scripts.audit_cross_task_image_shuffle import explicit_terminal_letter
from scripts.report_cross_task_image_shuffle import components
from evaluation.image_shuffle_tasks import stratum


def paired(records,method,reference,field='terminal_correct'):
    import numpy as np
    b=np.array([r['conditions'][reference][field]for r in records],dtype=float)
    x=np.array([r['conditions'][method][field]for r in records],dtype=float)
    delta=x-b;labels=components(records);unique=sorted(set(labels))
    indices=[[i for i,v in enumerate(labels)if v==c]for c in unique]
    sums=np.array([delta[ix].sum()for ix in indices]);sizes=np.array([len(ix)for ix in indices])
    if len(unique)>1:
        draws=np.random.default_rng(20261116).integers(0,len(unique),(2000,len(unique)))
        ci=np.quantile(100*sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975]).tolist()
    else:ci=None
    bt=np.array([r['conditions'][reference]['generation']['budget_exhausted']for r in records],dtype=bool)
    xt=np.array([r['conditions'][method]['generation']['budget_exhausted']for r in records],dtype=bool)
    bounds=[100*(np.where(xt,0,x)-np.where(bt,1,b)).mean(),100*(np.where(xt,1,x)-np.where(bt,0,b)).mean()]
    return dict(method=method,reference=reference,field=field,n=len(records),clusters=len(unique),
        accuracy=float(x.mean()),reference_accuracy=float(b.mean()),gain_pp=float(100*delta.mean()),ci95_pp=ci,
        gained=int(((x==1)&(b==0)).sum()),lost=int(((x==0)&(b==1)).sum()),
        gain_bounds_if_truncated_outputs_resolved_pp=[float(v)for v in bounds])


def main(args):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    import evaluation.protocols as p
    p.ROOT=RESOURCE;torch.set_num_threads(2)
    out=args.output;manifest=json.loads((out/'manifest.json').read_text())
    for source,digest in manifest['sources'].items():assert sha(ROOT/source)==digest
    rows=p.load_rows('spinbench');records=[];missing=[];anomalies=[];masks=[];digest=hashlib.sha256()
    tokenizer=AutoTokenizer.from_pretrained(str(RESOURCE/'models/Qwen3.5-9B'),local_files_only=True)
    from transformers import AutoConfig
    config=AutoConfig.from_pretrained(str(RESOURCE/'models/Qwen3.5-9B'),local_files_only=True)
    eos_ids=config.text_config.eos_token_id
    eos_ids={eos_ids}if isinstance(eos_ids,int)else set(eos_ids)
    image_hash_cache={}
    def image_hash(rel):
        if rel not in image_hash_cache:
            im=p.image(str(RESOURCE/'datasets/SpinBench'/rel));h=hashlib.sha256();h.update(str(im.size).encode());h.update(im.tobytes());image_hash_cache[rel]=h.hexdigest()
        return image_hash_cache[rel]
    for item in manifest['plan']:
        dest=out/'rows'/f'{item["row_index"]:05d}.json'
        if not dest.exists():missing.append(item['row_index']);continue
        data=dest.read_bytes();digest.update(data);r=json.loads(data);row=rows[item['row_index']]
        assert all(r[k]==v for k,v in item.items())and r['gold']==row['answer']and r['images']==row['images']and r['prompt']==row['problem']
        assert all(r['exact_checks'].values())and set(r['conditions'])==set(CONDITIONS)
        audit=r.get('cache_logit_audit')
        if audit:
            assert audit['endpoint_exact_match']and audit['native_vocab_exact_match']
            assert audit['current_ig_endpoint']==audit['historical_ig_endpoint']
            assert audit['current_native_vocab']==audit['historical_native_vocab']
            assert sha(Path(__file__).with_name('run_full_preprojector_gold_ig_recovery.py'))==r['recovery_runner_sha256']
        assert all(a==4*b for a,b in zip(r['pre_tokens_per_image'],r['post_tokens_per_image']))
        r['image_hashes']=[image_hash(rel)for rel in r['images']];r['scene_hints']=[];r['stratum']=stratum('spinbench',row)
        assert sha(Path(r['pre_attribution_path']))==r['pre_attribution_sha256']
        pre=json.loads(Path(r['pre_attribution_path']).read_text());post=json.loads(Path(r['post_attribution_path']).read_text())
        assert pre['steps']==50 and pre['target_option']==r['gold']and post['target_option']==r['gold']
        grouped=[np.array(x).reshape(-1,4).sum(1)for x in pre['scores']]
        for j,(pre_s,post_s,g)in enumerate(zip(pre['scores'],post['scores'],grouped)):
            from scipy.stats import spearmanr
            corr=float(spearmanr(g,post_s).statistic)if np.std(g)>0 and np.std(post_s)>0 else None
            pset=set(np.flatnonzero(g>0).tolist());sset=set(np.flatnonzero(np.array(post_s)>0).tolist())
            masks.append(dict(row_index=item['row_index'],image=j,post_tokens=len(post_s),spearman_group_pre_vs_post=corr,
                sign_agreement=float(np.mean((g>0)==(np.array(post_s)>0))),positive_jaccard=len(pset&sset)/len(pset|sset)if pset|sset else 1.))
        for condition,v in r['conditions'].items():
            assert p.score('spinbench',row,v['prediction'])==v['score']
            assert v['attempts'][-1]['prediction']==v['prediction']
            for a in v['attempts']:
                assert tokenizer.decode(a['generated_token_ids'],skip_special_tokens=True).strip()==a['prediction']
                assert a['budget']in manifest['generation']['budgets']
                assert len(a['generated_token_ids'])<=a['budget']
                ended=bool(a['generated_token_ids']and a['generated_token_ids'][-1]in eos_ids)
                assert a['ended_with_eos']==ended and a['budget_exhausted']==(not ended)
            assert [a['budget']for a in v['attempts']]==manifest['generation']['budgets'][:len(v['attempts'])]
            assert all(a['budget_exhausted']for a in v['attempts'][:-1])
            assert v['generation']['budget_exhausted']==v['attempts'][-1]['budget_exhausted']
            assert len(v['attempts'][-1]['generated_token_ids'])==v['generation']['generated_tokens']
            letter,rule=explicit_terminal_letter(v['prediction']);v['terminal_letter']=letter;v['terminal_rule']=rule
            v['native_correct']=bool(v['score']['correct'])
            # Do not award an unresolvable final choice; report its count explicitly.
            v['terminal_correct']=letter==row['answer']if letter is not None else False
            issues=[]
            if letter is None:issues.append('no_unambiguous_final_choice')
            if v['generation']['budget_exhausted']:issues.append('budget_exhausted')
            if v['terminal_correct']!=v['native_correct']:issues.append('native_terminal_correctness_disagreement')
            if issues:anomalies.append(dict(row_index=item['row_index'],condition=condition,issues=issues,
                terminal_letter=letter,native_parsed=v['score']['parsed'],prediction=v['prediction']))
            checks=v['retention']
            if condition!='baseline':
                counts=r['pre_tokens_per_image']if condition.startswith('pre_')and condition!='pre_group_ig_post_top50'else r['post_tokens_per_image']
                assert [c['tokens']for c in checks]==counts
                for j,c in enumerate(checks):
                    assert c['retained_unchanged']and c['others_equal_original_mean']and c['retained']==len(set(c['kept_indices']))
                    if condition in ['pre_gold_positive','post_gold_positive']:
                        source=pre['scores'][j]if condition.startswith('pre_')else post['scores'][j]
                        assert c['kept_indices']==[k for k,vv in enumerate(source)if vv>0]
                    elif condition.endswith('top50'):
                        source=grouped[j]if condition=='pre_group_ig_post_top50'else pre['scores'][j]if condition.startswith('pre_')else post['scores'][j]
                        expected=sorted(range(len(source)),key=lambda k:(-source[k],k))[:len(source)//2]
                        assert c['kept_indices']==expected
                    elif 'random_matched'in condition:
                        base=condition.split('_random')[0]+'_gold_positive'
                        assert c['retained']==r['conditions'][base]['retention'][j]['retained']
        records.append(r)
    if args.require_complete:assert not missing,f'{len(missing)} missing'
    if not records:print('No rows yet');return
    comparisons=[]
    for field in ['terminal_correct','native_correct']:
        for condition in CONDITIONS[1:]:comparisons.append(paired(records,condition,'baseline',field))
        for method,reference in [('pre_gold_positive','post_gold_positive'),('pre_gold_top50','post_gold_top50'),
                ('pre_group_ig_post_top50','post_gold_top50'),('pre_gold_positive','pre_random_matched_positive'),
                ('post_gold_positive','post_random_matched_positive')]:comparisons.append(paired(records,method,reference,field))
    statistics={}
    for condition in CONDITIONS:
        values=[r['conditions'][condition]for r in records]
        statistics[condition]=dict(n=len(values),native_correct=sum(v['native_correct']for v in values),terminal_correct=sum(v['terminal_correct']for v in values),
            terminal_unresolved=sum(v['terminal_letter']is None for v in values),truncated=sum(v['generation']['budget_exhausted']for v in values),
            mean_generated_tokens=float(np.mean([v['generation']['generated_tokens']for v in values])),
            mean_gold_next_token_logit=float(np.mean([v['gold_next_token_logit']for v in values])))
    truncated_outputs=sum(v['truncated']for v in statistics.values())
    per_task={}
    for task in sorted({r['stratum']for r in records}):
        subset=[r for r in records if r['stratum']==task]
        per_task[task]={condition:dict(n=len(subset),
            terminal_correct=sum(r['conditions'][condition]['terminal_correct']for r in subset),
            native_correct=sum(r['conditions'][condition]['native_correct']for r in subset),
            truncated=sum(r['conditions'][condition]['generation']['budget_exhausted']for r in subset))for condition in CONDITIONS}
    summary=dict(complete=not missing and truncated_outputs==0,coverage_complete=not missing,
        final_eos_verified=truncated_outputs==0,truncated_outputs=truncated_outputs,
        expected=len(manifest['plan']),completed=len(records),outputs=len(records)*len(CONDITIONS),
        counts=statistics,comparisons=comparisons,anomalies=anomalies,per_task=per_task,
        precision_replay_rows=[r['row_index']for r in records if r.get('cache_logit_audit')],
        native_cached_parity_rows=[r['row_index']for r in records if r.get('native_cached_generation_parity')],
        pre_completeness_absolute_residual_mean=float(np.mean([abs(r['pre_diagnostics']['completeness_residual'])for r in records])),
        post_completeness_absolute_residual_mean=float(np.mean([abs(r['post_diagnostics']['completeness_residual'])for r in records])),
        mean_pre_post_baseline_logit_difference=float(np.mean([r['pre_diagnostics']['score_mean_baseline']-r['post_diagnostics']['score_mean_baseline']for r in records])),
        image_equal_weight_mean_spearman=float(np.mean([m['spearman_group_pre_vs_post']for m in masks if m['spearman_group_pre_vs_post']is not None])),
        image_equal_weight_mean_sign_agreement=float(np.mean([m['sign_agreement']for m in masks])),
        image_equal_weight_mean_positive_jaccard=float(np.mean([m['positive_jaccard']for m in masks])),
        row_files_sha256=digest.hexdigest(),source_sha256=sha(Path(__file__)))
    write_json(out/'summary.json',summary);write_json(out/'mask_comparison.json',masks)
    primary=[c for c in comparisons if c['field']=='terminal_correct'and c['reference']=='baseline']
    lines=['# projector 前 / 后 Gold-IG 对照','',
        f'完成 {len(records)}/{len(manifest["plan"])} 题、{summary["outputs"]} 条输出。'+('该实验完整，最终输出全部通过 EOS 检查。'if summary['complete']else'当前存在缺题或未正常结束的输出，不作为完整实验结论。'),'',
        'SpinBench 全量 2739 题，原始行顺序、无结果筛选；原始问题、模型和图片处理一致。50 步右端点 IG，以 gold 选项 next-token 原始 logit 为目标；属于 oracle 实验。原始完整特征与历史缓存逐元素相等，捕获 projector 前特征再投影与原输出逐元素相等，原生词表 gold logit 与历史原生缓存、梯度插值端点与历史 IG 端点分别精确核验；两条执行路径的数值差异单列审计，不用容差放宽替代检查。','',
        '| 条件 | 原评分正确数 | 明确最终选择正确数 | 最终选择准确率 | 相对原图 / pp | 配对场景簇 95% CI | 截断 | 无明确最终选择 |',
        '|---|---:|---:|---:|---:|---|---:|---:|']
    for condition in CONDITIONS:
        ct=statistics[condition];comparison=next((c for c in primary if c['method']==condition),None)
        ci=comparison['ci95_pp']if comparison else None
        cit=f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'if ci else'—'
        gain=f'{comparison["gain_pp"]:+.2f}'if comparison else'—'
        lines.append(f'| {condition} | {ct["native_correct"]} | {ct["terminal_correct"]} | {100*ct["terminal_correct"]/ct["n"]:.2f}% | {gain} | {cit} | {ct["truncated"]} | {ct["terminal_unresolved"]} |')
    lines+=['','## 前后归因 / 替换的直接差异','',
        '| 方法 | 对照 | 净变化 / pp | 95% CI | 救回 / 损失 |','|---|---|---:|---|---|']
    for c in comparisons:
        if c['field']!='terminal_correct'or c['reference']=='baseline':continue
        ci=c['ci95_pp'];cit=f'[{ci[0]:+.2f}, {ci[1]:+.2f}]'if ci else'NA'
        lines.append(f'| {c["method"]} | {c["reference"]} | {c["gain_pp"]:+.2f} | {cit} | {c["gained"]} / {c["lost"]} |')
    lines+=['','投影前每 4 个 1152 维视觉 token 经过 LayerNorm、拼接及非线性 MLP，形成一个 4096 维 LLM 图像 token。前后分别在自己的 token 空间中计算每图均值、50 步 IG，并在对应空间均值替换。','',
        '`pre_group_ig_post_top50` 将投影前每 4 个 token 的 signed IG 求和，再按组选择后 50% 位置，在投影后进行替换。这与 `post_gold_top50` 的替换位置和数量一致，用于区别归因位置与替换粒度的影响。随机对照逐图匹配对应 positive 规则保留的数量。','',
        '非线性 projector 意味着“投影前均值经 projector”不等于“投影后的特征均值”，两条 IG 插值路径也不同。因此前后差异不能只解释为维度变化。positive 与 top50 分别报告，不把前 50% 等同于全部正归因 token。','',
        f'按图像实例等权：前 IG 四合一后与后 IG 的平均 Spearman 为 {summary["image_equal_weight_mean_spearman"]:.4f}，符号一致率 {100*summary["image_equal_weight_mean_sign_agreement"]:.2f}%，正号集合 Jaccard {summary["image_equal_weight_mean_positive_jaccard"]:.4f}。',
        f'完整性残差绝对值均值：前 {summary["pre_completeness_absolute_residual_mean"]:.4f}，后 {summary["post_completeness_absolute_residual_mean"]:.4f}。50 步积分为有限步近似，残差及不同路径须与效果一起解释。','',
        '生成保留原始问题，关闭 thinking，greedy；预算 8192，用尽时依次重跑到 16384、32768。每次尝试保留原文及 token；任何最终未以 EOS 结束的输出均阻止发布完成标志。主表按末尾明确最终选择计分；无法明确解析则计错并列出数量；原本评分器结果同时保留。任何截断均不剔除，最坏情况范围见 summary.json 中的 gain_bounds_if_truncated_outputs_resolved_pp。本实验覆盖全部 2739 题，其中 256 题已用于前期探索；不将该全量结果称为未触碰测试集，仍属于 gold 目标的 oracle 实验。','',
        '- [逐条件统计及全部配对比较](summary.json)',
        '- [前后掩码差异](mask_comparison.json)',
        '- [完整原始回答浏览器](responses.html)',
        '- 所有逐题原始 token、八条件输出和掩码位于 `rows/`，前 IG 位于 `attributions/`。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    parts=['<!doctype html><meta charset="utf-8"><title>Before/after projector Gold IG</title><style>body{font:15px system-ui;margin:24px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}article{border:1px solid #ccc;padding:12px}details{margin:15px 0}summary{cursor:pointer}</style>',
        '<h1>projector 前后 Gold-IG 原始回答</h1><p>2739 题全量，八条件；oracle 归因。图片路径与原始问题见每题展开内容。</p>']
    for r in records:
        parts.append(f'<details><summary>Row {r["row_index"]} / {html.escape(r["task"])} / Gold {r["gold"]}</summary><pre>{html.escape(r["prompt"])}</pre><pre>{html.escape(json.dumps(r["images"],ensure_ascii=False))}</pre><div class="grid">')
        for c in CONDITIONS:
            v=r['conditions'][c];parts.append(f'<article><h3>{c}</h3><p>最终选择 {v["terminal_letter"]}；正确 {v["terminal_correct"]}；截断 {v["generation"]["budget_exhausted"]}</p><pre>{html.escape(v["prediction"])}</pre></article>')
        parts.append('</div></details>')
    (out/'responses.html').write_text('\n'.join(parts))
    if summary['complete']:
        assert len(summary['native_cached_parity_rows'])>=4,'Missing one native/cached generation parity check per worker'
        launch=json.loads((out/'launcher.json').read_text());assert all(x['returncode']==0 for x in launch['workers'])
        doc=ROOT/'docs/full-preprojector-gold-ig-20261117.md';doc.write_text('\n'.join(lines).replace('(summary.json)',f'(../{out.relative_to(ROOT)}/summary.json)').replace('(mask_comparison.json)',f'(../{out.relative_to(ROOT)}/mask_comparison.json)').replace('(responses.html)',f'(../{out.relative_to(ROOT)}/responses.html)')+'\n')
        write_json(out/'completion.json',dict(complete=True,questions=len(records),outputs=summary['outputs'],max_gpus=4,report=str(doc.relative_to(ROOT)),summary_sha256=sha(out/'summary.json')))
        navigation=ROOT/'README.md';text=navigation.read_text()
        entry='全量归因位置对照：[projector 前后 Gold-IG](docs/full-preprojector-gold-ig-20261117.md)，2739 题、八条件、8192 起步生成预算及 EOS 核查。\n\n'
        if '(docs/full-preprojector-gold-ig-20261117.md)'not in text:
            navigation.write_text(text.replace('## 目录\n',entry+'## 目录\n',1))
    print(json.dumps({k:v for k,v in summary.items()if k in ['complete','completed','outputs','counts']},ensure_ascii=False),flush=True)
    if args.require_complete:assert summary['complete'],'Unresolved final generations; see summary.json and anomalies; completion not published'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args();args.output=args.output.resolve();main(args)
