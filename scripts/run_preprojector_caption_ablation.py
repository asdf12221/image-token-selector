"""Compare image-only captions before/after frozen pre-projector Gold-IG masking."""
import argparse
import html
import json
import os
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_pre_ig_speed import HISTORY, RESOURCE, prepare, read, sha, write_json
from evaluation.entropy_ig_retention import retain_indices, matched_random_indices
from evaluation.visual_ig import top_token_indices

OLD = ROOT/'results/answer-description-ten-20261116/manifest.json'
DEFAULT = ROOT/'results/preprojector-caption-top50-20261118'
CONDITIONS = {'original':'原图', 'gold_top50':'屏蔽低 IG 的一半', 'random_top50':'屏蔽随机一半'}
PROMPT = ("Exactly {n} {noun} supplied, in the labeled order. Use exactly these headings: {headings}. "
          "Under each heading, write 1–2 sentences about what is visible in that image: main objects, "
          "their count, distinctive parts and orientation, and spatial relationships where visible. "
          "Describe only the supplied images. State uncertainty if an important detail is unclear.")


def setup(out):
    dataset = RESOURCE/'datasets/SpinBench/test.jsonl'
    history = read(HISTORY/'manifest.json')
    assert sha(dataset) == history['dataset_sha256']
    assert sha(Path(history['modeling_source'])) == history['modeling_source_sha256']
    plan = [r['row_index'] for r in read(OLD)['plan']]
    assert len(set(plan)) == len(plan) == 10
    manifest = dict(plan=plan, plan_source_sha256=sha(OLD), history_manifest_sha256=sha(HISTORY/'manifest.json'),
        runner_sha256=sha(Path(__file__)), dataset_sha256=sha(dataset), model='Qwen3.5-9B',
        attribution='Frozen pre-projector 50-step signed Gold-IG of the source question, BF16 target; oracle.',
        perturbation='Per image, keep top floor(N/2) by stable descending score (or random same count), fill other positions with the same original pre-projector image mean, then project. No pixel change or token removal.',
        template=PROMPT,budgets=[1024,2048,4096],decode='Greedy, thinking disabled',conditions=CONDITIONS)
    if (out/'manifest.json').exists(): assert read(out/'manifest.json') == manifest
    else:
        write_json(out/'manifest.json',manifest)
        src=out/'source'/Path(__file__).name
        src.parent.mkdir(parents=True,exist_ok=True)
        src.write_bytes(Path(__file__).read_bytes())
    return manifest


def render(out):
    from PIL import Image
    manifest=read(out/'manifest.json')
    rows=[read(out/'rows'/f'{i:05d}.json') for i in manifest['plan'] if (out/'rows'/f'{i:05d}.json').exists()]
    lines=['# Projector 前低 Gold-IG 50% 均值替换：图像描述对照','',
        '同一批 10 题；生成时仅输入图片及描述要求。固定原答题的 50 步 Gold-IG 掩码；额外做同预算随机屏蔽。','']
    parts=['<!doctype html><meta charset="utf-8"><title>Projector 前图像描述对照</title><style>body{font:16px system-ui;margin:24px}section{border-top:2px solid #555;margin-top:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}article{border:1px solid #ccc;padding:12px}pre{white-space:pre-wrap}figure{display:inline-block;margin:6px}img{max-width:250px;max-height:230px}</style><h1>Projector 前图像描述对照</h1><p>图片为原始参考，三组使用相同的描述提示。</p>']
    (out/'thumbnails').mkdir(exist_ok=True)
    for r in rows:
        i=r['row_index']
        lines += [f'## Row {i} · {r["task"]}', '']
        parts += [f'<section><h2>Row {i} · {html.escape(r["task"])}</h2>']
        for j,rel in enumerate(r['images'],1):
            name=f'thumbnails/{i:05d}_{j}.jpg'
            if not (out/name).exists():
                with Image.open(RESOURCE/'datasets/SpinBench'/rel) as im:
                    im=im.convert('RGB');im.thumbnail((420,340));im.save(out/name,quality=88)
            lines.append(f'![Image {j}]({name})')
            parts += [f'<figure><img src="{name}"><figcaption>Image {j}</figcaption></figure>']
        parts += ['<div class="grid">']
        for key,title in CONDITIONS.items():
            v=r['conditions'][key]; t=v['text']
            lines += ['',f'### {title}','',t,'']
            parts += [f'<article><h3>{title}</h3><pre>{html.escape(t)}</pre></article>']
        parts += ['</div></section>']
    summary={'rows':len(rows),'images':sum(len(r['images']) for r in rows),'expected':len(manifest['plan']),
        'parity_checks':sum(r['original_cached_token_parity'] for r in rows),'conditions':{}}
    for k in CONDITIONS:
        data=[r['conditions'][k] for r in rows]
        summary['conditions'][k]=dict(ended_with_eos=sum(v['ended_with_eos'] for v in data),
            exact_text_matches_with_original=sum(v['text']==r['conditions']['original']['text'] for v,r in zip(data,rows)),
            heading_matches=sum(v['headings']==list(range(1,len(r['images'])+1)) for v,r in zip(data,rows)),
            token_counts=[len(v['token_ids']) for v in data],
            text_similarity=[SequenceMatcher(None,v['text'].split(),r['conditions']['original']['text'].split(),autojunk=False).ratio() for v,r in zip(data,rows)])
    write_json(out/'summary.json',summary)
    (out/'comparison.html').write_text('\n'.join(parts))
    (out/'comparison.md').write_text('\n'.join(lines)+'\n')


def run(out,manifest):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    models.ROOT=protocols.ROOT=RESOURCE
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(3)
    assert torch.cuda.device_count()==1
    adapter=models.Qwen()
    model=adapter.model
    model.requires_grad_(False)
    assert json.loads(json.dumps(adapter.metadata))==read(HISTORY/'environment_0.json')
    write_json(out/'environment.json',dict(model=adapter.metadata,gpu=torch.cuda.get_device_name(),command=sys.argv,
                                           cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
    rows=protocols.load_rows('spinbench')
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    for i in manifest['plan']:
        dest=out/'rows'/f'{i:05d}.json'
        if dest.exists(): continue
        row=rows[i]
        historical=read(HISTORY/'rows'/f'{i:05d}.json')
        attr_path=HISTORY/'attributions'/f'{i:05d}.json'
        assert sha(attr_path)==historical['pre_attribution_sha256']
        a=read(attr_path)
        assert a['steps']==50 and a['row_index']==i and a['target_option']==row['answer'].strip()
        assert historical['images']==row['images'] and historical['prompt']==row['problem']
        n=len(row['images'])
        prompt=PROMPT.format(n=n,noun='image is' if n==1 else 'images are',
                             headings=', '.join(f'Image {j}' for j in range(1,n+1)))
        content=[dict(type='text',text=prompt)]
        for j,rel in enumerate(row['images'],1):
            content += [dict(type='text',text=f'\nImage {j}:\n'),dict(type='image',image=str(RESOURCE/'datasets/SpinBench'/rel))]
        inputs=prepare(adapter,dict(content=content))
        assert inputs.image_grid_thw.tolist()==historical['image_grid_thw']
        with torch.no_grad():
            original=model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
            post=tuple(original.pooler_output)
            sizes=[len(p) for p in post]
            pre=tuple(original.last_hidden_state.split([4*s for s in sizes]))
            def project(parts):
                return tuple(model.model.visual.merger(torch.cat(parts)).split(sizes))
            assert all(torch.equal(x,y) for x,y in zip(project(pre),post))
            assert list(map(len,pre))==a['pre_tokens_per_image'] and sizes==a['post_tokens_per_image']
        feature=Path(historical['feature_path'])
        assert sha(feature)==historical['feature_sha256']
        saved=torch.load(feature,map_location='cpu',weights_only=True)
        assert len(post)==len(saved) and all(torch.equal(x.cpu(),y['original_features']) for x,y in zip(post,saved))
        scores=[torch.tensor(ss,dtype=torch.float32) for ss in a['scores']]
        gold=[top_token_indices(s,50).tolist() for s in scores]
        assert gold==[x['kept_indices'] for x in historical['conditions']['pre_gold_top50']['retention']]
        random=[matched_random_indices(len(x),len(k),i,j) for j,(x,k) in enumerate(zip(pre,gold))]
        def generate(features=None):
            feed=dict(inputs)
            if features is not None:
                feed.pop('pixel_values')
                feed['mm_encoder_outputs']={'image':BaseModelOutputWithPooling(pooler_output=features)}
            n_in=inputs.input_ids.shape[1]; attempts=[]
            for budget in manifest['budgets']:
                model.model.rope_deltas=None
                with torch.no_grad(): output=model.generate(**feed,max_new_tokens=budget,do_sample=False,use_cache=True)
                ids=output[0,n_in:].tolist()
                text=adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
                ended=bool(ids and ids[-1] in eos)
                attempts.append(dict(budget=budget,text=text,token_ids=ids,ended_with_eos=ended))
                if ended:break
            headings=[int(x) for x in re.findall(r'(?im)^\s*[-*#\s]*Image\s*(\d+)\b',text)]
            return dict(text=text,token_ids=ids,ended_with_eos=ended,attempts=attempts,headings=headings)
        write_json(out/'progress.json',dict(row=i,phase='native'))
        results={'original':generate()}
        check=generate(post)
        assert results['original']['token_ids']==check['token_ids'],'Native and cached captions differ'
        for name,keep in [('gold_top50',gold),('random_top50',random)]:
            write_json(out/'progress.json',dict(row=i,phase=name))
            with torch.no_grad():
                new,audit=retain_indices(pre,keep)
                features=project(new)
            results[name]=generate(features)
            results[name]['retention']=audit
        write_json(dest,dict(row_index=i,task=row['metadata']['task_type'],images=row['images'],
                   prompt=prompt,conditions=results,original_cached_token_parity=True,attr_sha256=sha(attr_path)))
        print(i,{k:(len(v['token_ids']),v['ended_with_eos']) for k,v in results.items()},flush=True)
        render(out)
    write_json(out/'progress.json',dict(phase='complete',count=len(manifest['plan'])))
    render(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['run','render']);parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    m=setup(args.output)
    if args.mode=='run':run(args.output,m)
    else:render(args.output)
