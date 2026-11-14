"""Publish paired, complete-benchmark comparisons under a common protocol."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.protocols import TASKS
from scripts.run_official_evaluation import atomic_json
PRIMARY={'vsibench':'overall','cv_bench':'official_source_weighted','mmvp':'pair_accuracy',
         'blink':'official_macro_accuracy','embspatial':'accuracy','mmsi_bench':'average',
         '3dsrbench':'official_overall','multihopspatial':'acc50iou','spinbench':'accuracy',
         'mindcube_tinybench':'accuracy','ssi_bench':'accuracy','spacecast':'macro_type_accuracy'}
CAVEATS={'blink':'使用 lmms-eval 本地选项解析；未运行作者 GPT-3.5 自由文本映射。',
         '3dsrbench':'circular 数据/汇总与作者一致；使用 lmms-eval 本地解析，未运行 OpenAI 备选裁判。',
         'perceptionbench':'官方语义裁判待运行。','spatialqa':'官方语义步骤匹配及评分待运行。'}
_CACHE={}


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def flat(value,prefix=''):
    result={}
    for key,v in value.items():
        path=f'{prefix}/{key}' if prefix else key
        if isinstance(v,dict):result.update(flat(v,path))
        elif isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v):result[path]=v
    return result


def details(task,base):
    paths=[base/model/task/'predictions.jsonl' for model in ['qwen3_5','cambrians']]
    key=(task,tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths))
    if key in _CACHE:return _CACHE[key]
    rows=[[json.loads(line) for line in p.open() if line.strip()] for p in paths]
    result={}
    if task=='mmvp':
        grouped=[]
        for records in rows:
            pairs=defaultdict(list)
            for r in records:
                s=r['score']['mmvp_accuracy'];pairs[s['pair_index']].append(s['is_correct'])
            assert all(len(v)==2 for v in pairs.values())
            grouped.append({k:all(v) for k,v in pairs.items()})
        q,c=grouped;assert q.keys()==c.keys()
        result['paired_outcomes']={'both_correct':sum(q[k] and c[k] for k in q),
            'qwen_only_correct':sum(q[k] and not c[k] for k in q),
            'cambrian_only_correct':sum(c[k] and not q[k] for k in q),
            'both_incorrect':sum(not q[k] and not c[k] for k in q),'pairs':len(q)}
    for group_key in ['task','category','setting']:
        per_model=[]
        for records in rows:
            groups=defaultdict(list)
            for r in records:
                s=r['score']
                if group_key in s and 'correct' in s:groups[str(s[group_key])].append(bool(s['correct']))
            per_model.append({k:sum(v)/len(v) for k,v in groups.items()})
        q,c=per_model
        if q and q.keys()==c.keys():result['by_'+group_key]={k:{'qwen':q[k],'cambrian':c[k],'delta_percentage_points':100*(q[k]-c[k])} for k in sorted(q)}
    _CACHE[key]=result
    return result


def update(base):
    entries=[]
    for task in TASKS:
        paths={m:base/m/task for m in ['qwen3_5','cambrians']}
        summaries={m:read(p/'summary.json') for m,p in paths.items()}
        configs={m:read(p/'config.json') for m,p in paths.items()}
        entry={'task':task,'primary_metric':PRIMARY.get(task),'caveat':CAVEATS.get(task),
               'progress':{},'status':'pending'}
        for model,p in paths.items():
            progress=read(p/'progress.json') or {};summary=summaries[model] or {}
            entry['progress'][model]={'completed':summary.get('completed',progress.get('completed',0)),
                'expected':summary.get('expected',progress.get('expected')),
                'complete':summary.get('complete',False),'budget_exhausted_count':summary.get('budget_exhausted_count')}
        reviews={m:read(p/'score_review.json') for m,p in paths.items()}
        blocked={m:r for m,r in reviews.items() if r and r.get('blocks_capability_comparison')}
        if blocked:
            entry.update(status='score_review_required',score_reviews=blocked)
        elif all(s and s.get('complete') and not s.get('sampled') for s in summaries.values()):
            q,c=configs['qwen3_5'],configs['cambrians']
            identity=['protocol','protocol_source_sha256','reference_manifest_sha256','task','budget','expected','indices_count','indices_sha256']
            mismatch=[k for k in identity if q.get(k)!=c.get(k)]
            if task=='vsibench':
                override=read(paths['qwen3_5']/'adapter_override.json') or {}
                if override.get('protocol')!='matched-official-vsi-frames-v1':mismatch.append('video_frame_selection')
            if mismatch:entry.update(status='protocol_mismatch',mismatch=mismatch)
            elif task in ['perceptionbench','spatialqa']:entry['status']='official_judge_pending'
            else:
                qm=summaries['qwen3_5']['metrics'];cm=summaries['cambrians']['metrics'];metric=PRIMARY[task]
                qv,cv=qm[metric],cm[metric]
                entry.update(status='reference_scorer_comparison' if task in ['blink','3dsrbench'] else 'complete_comparison',
                    qwen=qv,cambrian=cv,delta_percentage_points=100*(qv-cv),
                    higher_model='qwen3_5' if qv>cv else 'cambrians' if cv>qv else 'tie')
                fq,fc=flat(qm),flat(cm)
                entry['metrics']={k:{'qwen':fq[k],'cambrian':fc[k],'delta_percentage_points':100*(fq[k]-fc[k])} for k in sorted(fq.keys() & fc.keys())}
                entry.update(details(task,base))
        entries.append(entry)
    report={'updated_at':time.strftime('%F %T'),'models':['Qwen3.5-9B nonthinking','Cambrian-S-7B'],
       'standard':'identical benchmark data, prompts, token budgets and scoring implementation; native model processors',
       'video_standard':'released Cambrian-S selected frame indices, 1 fps, maximum 128; native Qwen temporal padding recorded',
       'no_cross_benchmark_average':True,'benchmarks':entries}
    atomic_json(base/'model_comparison.json',report)
    lines=['# Qwen3.5-9B 与 Cambrian-S-7B 能力对比','',f'更新时间：{report["updated_at"]}。','',
      '两模型使用相同题目、benchmark 提示词、输出 token 预算与评分代码，保留各自原生图像处理器和聊天模板。Qwen 为非思考模式。VSI 使用相同原视频帧；Qwen 为适配时间 patch，可能重复最后一帧。',
      '', '仅双方全量完成且协议相同后显示分数；不把不同 benchmark 简单平均成综合能力分。分差为 Qwen − Cambrian，单位为百分点。','',
      '| Benchmark / 主指标 | Qwen | Cambrian | 分差 | 状态 |','|---|---:|---:|---:|---|']
    for e in entries:
        if 'qwen' in e:
            lines.append(f"| {e['task']} / {e['primary_metric']} | {100*e['qwen']:.2f}% | {100*e['cambrian']:.2f}% | {e['delta_percentage_points']:+.2f} | {'参考解析器，见下文' if e['caveat'] else '完整对比'} |")
        else:
            progress=[f"{v['completed']}/{v['expected'] if v['expected'] is not None else '?'}" for v in e['progress'].values()]
            lines.append(f"| {e['task']} / {e['primary_metric'] or '官方裁判'} | — | — | — | {e['status']}；Q {progress[0]}，C {progress[1]} |")
    lines.extend(['','## 分项与逐题对照',''])
    for e in entries:
        if 'qwen' not in e:continue
        lines.extend([f"### {e['task']}",''])
        if e.get('paired_outcomes'):
            p=e['paired_outcomes'];lines.extend([f"共 {p['pairs']} 对：双方都对 {p['both_correct']}；仅 Qwen 对 {p['qwen_only_correct']}；仅 Cambrian 对 {p['cambrian_only_correct']}；双方都错 {p['both_incorrect']}。",''])
        secondary={k:v for k,v in e['metrics'].items() if k!=e['primary_metric']}
        if secondary:
            lines.extend(['| 分项指标 | Qwen | Cambrian | 分差（百分点） |','|---|---:|---:|---:|'])
            for k,v in secondary.items():lines.append(f"| {k} | {100*v['qwen']:.2f}% | {100*v['cambrian']:.2f}% | {v['delta_percentage_points']:+.2f} |")
            lines.append('')
        for group_key in ['task','category','setting']:
            groups=e.get('by_'+group_key,{})
            if groups:
                lines.extend([f'按 {group_key} 分项：','', '| 分项 | Qwen | Cambrian | 分差（百分点） |','|---|---:|---:|---:|'])
                for k,v in groups.items():lines.append(f"| {k} | {100*v['qwen']:.2f}% | {100*v['cambrian']:.2f}% | {v['delta_percentage_points']:+.2f} |")
                lines.append('')
    lines.extend(['## 适用范围','',
      '- MMVP 按成对全对，CV-Bench 按来源加权，BLINK 按子任务宏平均，3DSR 按 circular，MultihopSpatial 主报 Acc@50IoU，SpaceCast 按 16 类宏平均。',
      '- BLINK 与 3DSR 的自由文本选择采用 lmms-eval 参考解析器；没有运行作者云端备选裁判，相关行明确标为参考实现对比。',
      '- PerceptionBench 与 SpatiaLQA 未完成官方裁判前不报告准确率。',
      '- 各模型原生分辨率、视觉 token 数和数值精度不同；相同评测协议不代表计算量相同。',
      '- 单个 benchmark 的结果只能说明该项任务表现，整体能力结论等待更多完整分项。',''])
    tmp=(base/'model_comparison.md.tmp');tmp.write_text('\n'.join(lines));tmp.replace(base/'model_comparison.md')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,default=ROOT/'results/official-aligned-20261024');args=p.parse_args()
    r=update(args.campaign);print(json.dumps([e for e in r['benchmarks'] if 'qwen' in e],ensure_ascii=False,indent=2))
