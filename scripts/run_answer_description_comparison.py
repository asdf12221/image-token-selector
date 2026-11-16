"""Ten paired image QA/caption cases, with frozen Gold-positive mean filling."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import random
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RESOURCE = Path('/home/jingyue/icml2027')
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import prepare, write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(output):
    rows = [json.loads(s) for s in (RESOURCE/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    rng = random.Random(20261116)
    mental = [i for i, r in enumerate(rows) if r['metadata']['task_type'] == 'infinigen_mental_rotation']
    indices = sorted(rng.sample(mental, 5))
    for task in ['car_canonical_view_selection_back', 'object_mental_rotation',
                 'face_rotation_classification_own_perspective',
                 'infinigen_spatial_relationship_front_behind',
                 'infinigen_spatial_relation_grounding_far_near']:
        indices.append(rng.choice([i for i, r in enumerate(rows) if r['metadata']['task_type'] == task]))
    assert len(indices) == len(set(indices)) == 10
    plan = []
    for i in indices:
        fp = ROOT/f'results/object-region-spinbench-20261103/rows/{i:05d}/tokens.pt'
        ap = ROOT/f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{i:05d}.json'
        assert fp.exists() and ap.exists()
        a = json.loads(ap.read_text())
        assert a['row_index'] == i and a['target_option'] == rows[i]['answer'].strip()
        plan.append(dict(row_index=i, task=rows[i]['metadata']['task_type'],
                         feature_path=str(fp), feature_sha256=sha(fp),
                         attribution_path=str(ap), attribution_sha256=sha(ap),
                         images=rows[i]['images'], original_problem=rows[i]['problem'],
                         gold=rows[i]['answer']))
    sources = ['scripts/run_answer_description_comparison.py', 'evaluation/models.py',
               'evaluation/entropy_ig_retention.py', 'scripts/run_visual_ig_ablation.py']
    manifest = dict(protocol='frozen-gold-positive-qa-caption-v1', model='Qwen3.5-9B',
        selection='seed 20261116: five random infinigen mental rotation rows; one random row from each of five declared other tasks; no correctness filtering',
        seed=20261116, plan=plan, conditions=['full_answer','full_description','mean_answer','mean_description'],
        mean_definition='Keep cached original-question Gold IG > 0 tokens; replace all others by each original image token mean computed in FP32 then cast to BF16; no token deletion',
        caption_mask='Identical frozen original-question mask for QA and caption, no caption IG recomputation',
        answer_prompt='Original dataset problem unchanged',
        caption_prompt='Image-only per-image description in original order; no question, choices, or gold answer',
        generation=dict(enable_thinking=False, do_sample=False, initial_budget=2048, retry_budget=4096),
        scope='Qualitative oracle intervention comparison; not an estimate of benchmark accuracy or answer-free selection',
        dataset_sha256=sha(RESOURCE/'datasets/SpinBench/test.jsonl'),
        sources={s:sha(ROOT/s) for s in sources})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'manifest.json',manifest)
    for s in sources:
        dst=output/'sources'/s
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes((ROOT/s).read_bytes())
    return manifest,rows


def render(output):
    from PIL import Image
    manifest=json.loads((output/'manifest.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((output/'rows').glob('*.json'))]
    order={p['row_index']:k for k,p in enumerate(manifest['plan'])}
    records.sort(key=lambda r:order[r['row_index']])
    titles={'full_answer':'原图答题','full_description':'原图描述',
            'mean_answer':'Gold-positive 均值替换后答题','mean_description':'Gold-positive 均值替换后描述'}
    lines=['# 十题四条件对照','',
        '抽样不按历史正确性筛选：5 道 infinigen 旋转题，另外 5 类任务各 1 道。', '',
        '均值替换沿用原问题的 Gold-positive 掩码（使用正确答案计算）；描述时固定同一掩码，不重新计算 IG。原图条件实际输入原始图片；均值替换发生在视觉编码后的特征层。', '',
        '答题保留原始问题；描述只输入按原顺序排列的图片，不输入问题、选项文字、答案或先前输出。每次生成都是独立对话，关闭 thinking、贪心解码。上限 2048，耗尽时重试 4096。','']
    parts=['<!doctype html><meta charset="utf-8"><title>十题四条件对照</title><style>body{font:16px system-ui;margin:24px;max-width:1600px} .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}article{border:1px solid #ccc;padding:16px;min-width:0}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.5}img{max-width:240px;max-height:220px}.imgs{display:flex;flex-wrap:wrap}section{border-top:3px solid #555;margin:30px 0}small{color:#555}</style><h1>十题四条件对照</h1><p>'+html.escape(lines[4])+'</p><p>展示图片均为原始参考图；干预发生在模型视觉特征层。描述条件不含题目。</p>']
    counts={c:dict(n=0,truncated=0,correct=0,explicit_answer=0) for c in manifest['conditions']}
    (output/'thumbnails').mkdir(exist_ok=True)
    for r in records:
        i=r['row_index']; gold=r['gold']
        lines.extend([f'## Row {i} · {r["task"]} · 正确答案 {gold}', '',r['original_problem'],''])
        parts.append(f'<section><h2>Row {i} · {html.escape(r["task"])} · 正确答案 {gold}</h2><pre>{html.escape(r["original_problem"])}</pre><div class="imgs">')
        for j,rel in enumerate(r['images']):
            thumb=f'thumbnails/{i:05d}_{j}.jpg'
            if not (output/thumb).exists():
                with Image.open(RESOURCE/'datasets/SpinBench'/rel) as im:
                    im=im.convert('RGB');im.thumbnail((400,320));im.save(output/thumb,quality=85)
            parts.append(f'<figure><img src="{thumb}"><figcaption>Image {j+1}</figcaption></figure>')
            lines.extend([f'![Image {j+1}]({thumb})',''])
        parts.append('</div><div class="grid">')
        for c in manifest['conditions']:
            v=r['conditions'][c]; gen=v['generation']; ct=counts[c];ct['n']+=1;ct['truncated']+=gen['budget_exhausted']
            if 'score' in v:
                ct['correct']+=v['score']['correct'];ct['explicit_answer']+=v['explicit_answer'] is not None
            status=f'{gen["generated_tokens"]} tokens；预算耗尽：{gen["budget_exhausted"]}'
            if 'score'in v:status+=f'；官方提取：{v["score"]["parsed"]}；正确：{v["score"]["correct"]}；明确选项：{v["explicit_answer"]}'
            lines.extend([f'### {titles[c]}', '',status,'','```text',v['prediction'],'```',''])
            parts.append(f'<article><h3>{titles[c]}</h3><small>{html.escape(status)}</small><pre>{html.escape(v["prediction"])}</pre></article>')
        parts.append('</div></section>')
    summary=dict(completed=len(records),expected=10,complete=len(records)==10,counts=counts,
                 caveat=manifest['scope'])
    write_json(output/'summary.json',summary)
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    (output/'comparison.html').write_text('\n'.join(parts))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def run(output):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.entropy_ig_retention import retain_indices
    models.ROOT=protocols.ROOT=RESOURCE
    torch.set_num_threads(4)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    manifest=json.loads((output/'manifest.json').read_text())
    rows=protocols.load_rows('spinbench')
    for s,digest in manifest['sources'].items():assert sha(ROOT/s)==digest
    adapter=models.Qwen();adapter.model.requires_grad_(False)
    write_json(output/'model_environment.json',adapter.metadata)
    actual_get_features=adapter.model.model.get_image_features
    state={}
    def checked_features(pixel_values,image_grid_thw=None,**kwargs):
        result=actual_get_features(pixel_values,image_grid_thw=image_grid_thw,**kwargs)
        assert len(result.pooler_output)==len(state['features'])
        checks=[]
        for actual,cached in zip(result.pooler_output,state['features']):
            assert actual.shape==cached.shape
            equal=torch.equal(actual,cached)
            checks.append(dict(tokens=len(actual),exactly_equal=equal,
                max_absolute_difference=float((actual.float()-cached.float()).abs().max())))
            assert equal,'Current original-image features differ from frozen cache'
        state['checks']=checks
        return result
    adapter.model.model.get_image_features=checked_features
    for p in manifest['plan']:
        i=p['row_index'];dest=output/'rows'/f'{i:05d}.json'
        if dest.exists():continue
        assert sha(Path(p['feature_path']))==p['feature_sha256']
        assert sha(Path(p['attribution_path']))==p['attribution_sha256']
        saved=torch.load(p['feature_path'],map_location='cpu',weights_only=True)
        features=tuple(x['original_features'].to(adapter.device) for x in saved)
        state['features']=features
        attr=json.loads(Path(p['attribution_path']).read_text())
        chosen=[[j for j,s in enumerate(ss) if s>0] for ss in attr['scores']]
        changed,audit=retain_indices(features,chosen)
        answer=protocols.sample('spinbench',rows[i])
        content=[dict(type='text',text='Describe each supplied image separately in its displayed order. For each image, describe the visible objects, their appearance, orientation, and spatial arrangement. Use headings Image 1, Image 2, and so on. Ground your description in what is visible; state uncertainty when needed. Do not infer an unstated question or choose an answer option.')]
        for j,rel in enumerate(p['images']):
            content.extend([dict(type='text',text=f'\nImage {j+1}:\n'),dict(type='image',image=str(RESOURCE/'datasets/SpinBench'/rel))])
        description=dict(content=content)
        record=dict(**p,retention=audit,conditions={})
        for c in manifest['conditions']:
            write_json(output/'progress.json',dict(status='running',row_index=i,condition=c,updated_at=time.strftime('%F %T')))
            spec=answer if c.endswith('_answer') else description
            state['checks']=None
            inputs=prepare(adapter,spec)
            assert inputs.image_grid_thw.tolist()==[s['image_grid_thw'] for s in saved]
            n=inputs.input_ids.shape[1]
            # Original image condition runs the actual visual encoder; modified condition injects cached features.
            if c.startswith('full_'):
                feed=dict(inputs)
            else:
                feed={k:v for k,v in inputs.items() if k!='pixel_values'}
                feed['mm_encoder_outputs']={'image':BaseModelOutputWithPooling(pooler_output=changed)}
            attempts=[]
            for budget in [2048,4096]:
                started=time.monotonic()
                adapter.model.model.rope_deltas=None
                with torch.inference_mode():
                    generated=adapter.model.generate(**feed,max_new_tokens=budget,do_sample=False,use_cache=True)
                ids=generated[0,n:].tolist()
                text=adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
                eos=adapter.model.generation_config.eos_token_id
                eos=[eos]if isinstance(eos,int) else (eos or [])
                exhausted=len(ids)>=budget and (not ids or ids[-1]not in eos)
                info=dict(generated_tokens=len(ids),input_tokens=n,budget=budget,budget_exhausted=exhausted,ended_with_eos=bool(ids and ids[-1] in eos))
                attempts.append(dict(prediction=text,generation=info,seconds=time.monotonic()-started,generated_token_ids=ids))
                del generated
                if not exhausted:break
            result=dict(attempts=attempts,prediction=text,generation=info)
            if c.startswith('full_'):
                assert state['checks']is not None
                result['live_vision_vs_cached_features']=state['checks']
            if c.endswith('_answer'):
                result['score']=protocols.score('spinbench',rows[i],text)
                match=re.search(r'<answer>\s*([A-D])\s*</answer>',text,re.I)
                if not match:match=re.fullmatch(r'\s*\(?([A-D])\)?[.\s]*',text)
                if not match:match=re.search(r'(?:final answer|correct answer|answer is|correct option|answer:)\s*(?:is\s*)?(?:\*\*)?\(?([A-D])\b',text,re.I)
                result['explicit_answer']=match[1].upper()if match else None
            record['conditions'][c]=result
            write_json(output/'partial'/f'{i:05d}.json',record)
            print(f'row={i} condition={c} tokens={len(ids)} exhausted={exhausted} {text[:100]!r}',flush=True)
            del inputs,feed
        write_json(dest,record)
        render(output)
        del features,changed
    write_json(output/'progress.json',dict(status='complete',completed=10,updated_at=time.strftime('%F %T')))
    render(output)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['setup','run','render'])
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.mode=='setup':
        m,_=setup(args.output);print(json.dumps(m,ensure_ascii=False,indent=2))
    elif args.mode=='run':run(args.output)
    else:render(args.output)
