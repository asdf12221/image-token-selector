"""Gold IG at vision input patch embeddings, before positional encoding or attention."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];RESOURCE=Path('/home/jingyue/icml2027')
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json,prepare,option_letters
from scripts.audit_cross_task_image_shuffle import explicit_terminal_letter
CONDITIONS=['baseline','patch_gold_positive','patch_gold_top50','patch_random_matched_positive']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(out):
    prior=ROOT/'results/preprojector-gold-ig-20261116/manifest.json'
    items=json.loads(prior.read_text())['plan'];assert len(items)==256
    sources=['scripts/run_patch_embedding_region_ig.py','scripts/queue_patch_embedding_region_ig.py',
        'evaluation/patch_embedding_ig.py','evaluation/visual_ig.py','evaluation/entropy_ig_retention.py',
        'evaluation/models.py','evaluation/protocols.py','evaluation/image_shuffle_tasks.py',
        'scripts/run_visual_ig_ablation.py','scripts/audit_cross_task_image_shuffle.py',
        'scripts/report_cross_task_image_shuffle.py','scripts/report_full_preprojector_gold_ig.py',
        'scripts/run_full_preprojector_gold_ig.py']
    import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
    import transformers.vision_utils as vision_utils
    from transformers.models.qwen2_vl import image_processing_qwen2_vl as image_processing
    manifest=dict(protocol='input-patch-embedding-gold-ig-v1',model='Qwen3.5-9B',plan=items,
        selection='Identical fixed 256 exploratory rows from the preceding pre/post control; no outcome selection',
        selection_manifest=str(prior),selection_sha256=sha(prior),conditions=CONDITIONS,
        boundary='Output of model.model.visual.patch_embed Conv3d, BEFORE added positional embeddings and all vision transformer blocks',
        target='Gold literal option next-token raw logit; oracle',steps=50,quadrature='Right endpoints k/50',
        baseline='Per-image coordinate-wise patch-embedding mean, FP32 reduced then BF16; positions and image order fixed',
        gradient='Through all frozen vision blocks, merger and decoder; recompute vision for every IG point; activation offload and checkpoint both vision and decoder',
        masks='Keep selected original input embeddings; replace remaining embeddings with same-image original mean. Do not delete tokens or crop images.',
        random_seed=20261118,budgets=[8192,16384,32768],do_sample=False,enable_thinking=False,
        visualization='Invert the actual 2x2 block-major patch order, map each 16x16 processed patch to original image coordinates; signed and positive maps; no learned object detector',
        prerequisite=str(ROOT/'results/full-preprojector-gold-ig-20261117'),max_simultaneous_gpus=4,gpus=[0,1,2,3],
        sources={s:sha(ROOT/s)for s in sources},external_sources={str(Path(m.__file__)):sha(m.__file__)for m in [modeling,vision_utils,image_processing]},
        dataset_sha256=sha(RESOURCE/'datasets/SpinBench/test.jsonl'))
    assert not(out/'manifest.json').exists()
    write_json(out/'manifest.json',manifest)
    for s in sources:
        dest=out/'sources'/s;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/s).read_bytes())
    print('Prepared 256 questions; patch experiment waits for preceding full inference and audit',flush=True)


def verify(manifest):
    for s,h in manifest['sources'].items():assert sha(ROOT/s)==h,s
    for s,h in manifest['external_sources'].items():assert sha(s)==h,s
    assert sha(RESOURCE/'datasets/SpinBench/test.jsonl')==manifest['dataset_sha256']


def worker(args):
    import torch
    import evaluation.models as models
    import evaluation.protocols as p
    from evaluation.visual_ig import integrated_gradients,activation_offload,checkpoint_decoder_for_attribution,top_token_indices
    from evaluation.entropy_ig_retention import retain_indices,matched_random_indices
    from evaluation.patch_embedding_ig import replace_patch_embeddings,checkpoint_vision,save_maps,token_coordinates
    models.ROOT=p.ROOT=RESOURCE;torch.set_num_threads(3)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    out=args.output;manifest=json.loads((out/'manifest.json').read_text());verify(manifest)
    dependency=json.loads((out/'dependency_release.json').read_text());assert dependency['inference_and_audit_finished']
    plan=manifest['plan'][args.worker::args.workers];completed=0
    def progress(**kwargs):write_json(out/f'worker_{args.worker}.json',dict(pid=os.getpid(),worker=args.worker,
        expected=len(plan),completed=completed,updated_at=time.strftime('%F %T'),**kwargs))
    progress(status='loading');adapter=models.Qwen();model=adapter.model;model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model);checkpoint_vision(model.model.visual)
    write_json(out/f'environment_{args.worker}.json',adapter.metadata)
    rows=p.load_rows('spinbench');patch_module=model.model.visual.patch_embed
    try:
        for item in plan:
            i=item['row_index'];dest=out/'rows'/f'{i:05d}.json'
            if dest.exists():completed+=1;continue
            started=time.monotonic();row=rows[i];progress(status='running',row_index=i,phase='encode')
            inputs=prepare(adapter,p.sample('spinbench',row));grids=inputs.image_grid_thw.tolist();counts=[t*h*w for t,h,w in grids]
            assert all(t==1 for t,_,_ in grids)
            assert sha(item['feature_path'])==item['feature_sha256']
            reference=json.loads((Path(manifest['prerequisite'])/'rows'/f'{i:05d}.json').read_text())
            assert reference['prompt']==row['problem']and reference['gold']==row['answer']
            with torch.no_grad():
                patch=tuple(torch.split(patch_module(inputs.pixel_values).detach(),counts))
                native=model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
            original_post=tuple(x.detach()for x in native.pooler_output);del native
            saved=torch.load(item['feature_path'],map_location='cpu',weights_only=True)
            assert all(torch.equal(x.cpu(),y['original_features'])for x,y in zip(original_post,saved));del saved
            def encode(points):
                with replace_patch_embeddings(patch_module,points):
                    value=model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
                    return tuple(value.pooler_output)
            with torch.no_grad():
                reconstructed=encode(patch)
                assert all(torch.equal(x,y)for x,y in zip(original_post,reconstructed))
            # Verify coordinates against the exact installed model helper, every image.
            from transformers.vision_utils import get_vision_position_ids
            coords=get_vision_position_ids(inputs.image_grid_thw,model.model.visual.spatial_merge_size).cpu().tolist()
            assert coords==[list(c)for grid in grids for c in token_coordinates(grid,model.model.visual.spatial_merge_size)]
            feed={k:v for k,v in inputs.items()if k!='pixel_values'}
            with torch.no_grad():feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,
                mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
            target=row['answer'].strip();assert target in option_letters(row['problem'])
            ids=adapter.processor.tokenizer.encode(target,add_special_tokens=False);assert len(ids)==1;target_id=ids[0]
            from transformers.modeling_outputs import BaseModelOutputWithPooling
            def scalar_post(features):
                value=model.model(**feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)},use_cache=False,return_dict=True)
                bias=model.lm_head.bias;bias=None if bias is None else bias[target_id:target_id+1]
                return torch.nn.functional.linear(value.last_hidden_state[:,-1:,:],model.lm_head.weight[target_id:target_id+1],bias).float().reshape(())
            def scalar(points):return scalar_post(encode(points))
            with torch.no_grad():native_logit=float(scalar_post(original_post))
            attr_path=out/'attributions'/f'{i:05d}.json'
            if attr_path.exists():attr=json.loads(attr_path.read_text())
            else:
                def step(k,total,value):
                    progress(status='running',row_index=i,phase='integrating_full_vision',integration_step=k,target_score=value)
                    if k==1 or k%10==0:print(f'worker={args.worker} row={i} patch_IG={k}/{total} logit={value}',flush=True)
                with activation_offload():scores,diagnostics=integrated_gradients(patch,scalar,50,step)
                attr=dict(**diagnostics,row_index=i,target_option=target,target_token_id=target_id,
                    native_original_logit=native_logit,grid_thw=grids,scores=[s.cpu().tolist()for s in scores])
                write_json(attr_path,attr)
            assert attr['row_index']==i and attr['target_option']==target and attr['grid_thw']==grids and attr['steps']==50
            scores=[torch.tensor(s,dtype=torch.float32)for s in attr['scores']]
            positive=[[j for j,x in enumerate(s)if x>0]for s in scores]
            top=[top_token_indices(s,50).tolist()for s in scores]
            random=[matched_random_indices(len(s),len(k),i,j,seed=manifest['random_seed'])for j,(s,k)in enumerate(zip(scores,positive))]
            choices={'patch_gold_positive':positive,'patch_gold_top50':top,'patch_random_matched_positive':random}
            mapping=[]
            for j,(rel,s,grid)in enumerate(zip(row['images'],attr['scores'],grids)):
                image=p.image(str(RESOURCE/'datasets/SpinBench'/rel))
                mapping.append(dict(image_index=j,image=rel,**save_maps(image,s,grid,out/'maps'/f'{i:05d}',f'image_{j}',model.model.visual.spatial_merge_size)))
            write_json(out/'regions'/f'{i:05d}.json',mapping)
            record=dict(row_index=i,worker=args.worker,task=item['task'],gold=target,prompt=row['problem'],images=row['images'],
                grid_thw=grids,attribution_path=str(attr_path),attribution_sha256=sha(attr_path),
                regions_path=str(out/'regions'/f'{i:05d}.json'),regions_sha256=sha(out/'regions'/f'{i:05d}.json'),
                reference_row_path=str(Path(manifest['prerequisite'])/'rows'/f'{i:05d}.json'),reference_row_sha256=sha(Path(manifest['prerequisite'])/'rows'/f'{i:05d}.json'),
                checks=dict(original_post_matches_historical_features=True,native_patch_reinjection_exact=True,spatial_coordinates_exact=True),conditions={})
            partial=out/'partial_rows'/f'{i:05d}.json'
            if partial.exists():
                previous=json.loads(partial.read_text());assert previous['gold']==target and previous['attribution_sha256']==record['attribution_sha256'];record['conditions']=previous['conditions']
            def generate(features,condition,native=False):
                attempt_path=out/'generation_attempts'/f'{i:05d}'/(condition+('_native'if native else'')+'.json')
                attempts=json.loads(attempt_path.read_text())['attempts']if attempt_path.exists()else[];n=inputs.input_ids.shape[1]
                for budget in manifest['budgets']:
                    if attempts and(not attempts[-1]['budget_exhausted']or budget<=attempts[-1]['budget']):continue
                    assert n+budget<=model.config.text_config.max_position_embeddings
                    generation_feed={k:v for k,v in feed.items()if k!='position_ids'}
                    kwargs=dict(inputs)if native else dict(generation_feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)})
                    model.model.rope_deltas=None
                    with torch.no_grad():output=model.generate(**kwargs,max_new_tokens=budget,do_sample=False,use_cache=True)
                    token_ids=output[0,n:].tolist();eos=model.generation_config.eos_token_id;eos=[eos]if isinstance(eos,int)else eos
                    ended=bool(token_ids and token_ids[-1]in eos)
                    attempts.append(dict(prediction=adapter.processor.tokenizer.decode(token_ids,skip_special_tokens=True).strip(),
                        generated_token_ids=token_ids,budget=budget,ended_with_eos=ended,budget_exhausted=not ended))
                    write_json(attempt_path,dict(row_index=i,input_tokens=n,condition=condition,attempts=attempts))
                    if ended:break
                final=attempts[-1]
                return dict(prediction=final['prediction'],score=p.score('spinbench',row,final['prediction']),attempts=attempts,
                    generation=dict(input_tokens=n,generated_tokens=len(final['generated_token_ids']),budget=final['budget'],budget_exhausted=final['budget_exhausted']))
            for condition in CONDITIONS:
                if condition in record['conditions']:continue
                progress(status='running',row_index=i,phase='generating',condition=condition)
                if condition=='baseline':features=original_post;checks=None
                else:
                    changed,checks=retain_indices(patch,choices[condition])
                    with torch.no_grad():features=encode(changed)
                result=generate(features,condition);result['retention']=checks
                if condition=='baseline':
                    result['matches_full_baseline_tokens']=result['attempts'][-1]['generated_token_ids']==reference['conditions']['baseline']['attempts'][-1]['generated_token_ids']
                    if completed==0:
                        native=generate(original_post,'baseline',native=True)
                        assert native['attempts'][-1]['generated_token_ids']==result['attempts'][-1]['generated_token_ids']
                        record['checks']['native_cached_generation_parity']=True
                record['conditions'][condition]=result;write_json(partial,record)
                if condition!='baseline':del changed
            record['seconds']=time.monotonic()-started;write_json(dest,record);completed+=1
            progress(status='running',row_index=i,phase='saved');print(f'worker={args.worker} completed={completed}/{len(plan)} row={i} seconds={record["seconds"]:.2f}',flush=True)
            del inputs,patch,original_post,reconstructed,feed,scores,features,record
        progress(status='complete')
    except Exception as exc:
        progress(status='failed',error=repr(exc));traceback.print_exc();raise


def report(out):
    import numpy as np
    import evaluation.protocols as p
    from transformers import AutoTokenizer,AutoConfig
    from evaluation.patch_embedding_ig import spatial_grid,region_boxes
    from scripts.report_full_preprojector_gold_ig import paired
    p.ROOT=RESOURCE;manifest=json.loads((out/'manifest.json').read_text());verify(manifest)
    tokenizer=AutoTokenizer.from_pretrained(str(RESOURCE/'models/Qwen3.5-9B'),local_files_only=True)
    eos=AutoConfig.from_pretrained(str(RESOURCE/'models/Qwen3.5-9B'),local_files_only=True).text_config.eos_token_id;eos={eos}if isinstance(eos,int)else set(eos)
    dataset=p.load_rows('spinbench');records=[];digest=hashlib.sha256();anomalies=[]
    for item in manifest['plan']:
        path=out/'rows'/f'{item["row_index"]:05d}.json';r=json.loads(path.read_text());digest.update(path.read_bytes());row=dataset[item['row_index']]
        assert r['gold']==row['answer']and r['prompt']==row['problem']and r['images']==row['images']and all(r['checks'].values())
        assert sha(r['attribution_path'])==r['attribution_sha256']and sha(r['regions_path'])==r['regions_sha256']
        assert sha(r['reference_row_path'])==r['reference_row_sha256']
        attr=json.loads(Path(r['attribution_path']).read_text());maps=json.loads(Path(r['regions_path']).read_text());reference=json.loads(Path(r['reference_row_path']).read_text())
        assert attr['target_option']==r['gold']and attr['steps']==50 and attr['grid_thw']==r['grid_thw']
        r['image_hashes']=[];r['scene_hints']=[]
        for scores,grid,mapping in zip(attr['scores'],r['grid_thw'],maps):
            image=p.image(str(RESOURCE/'datasets/SpinBench'/mapping['image']));h=hashlib.sha256();h.update(str(image.size).encode());h.update(image.tobytes());r['image_hashes'].append(h.hexdigest())
            assert mapping['regions']==region_boxes(scores,grid,image.size)
            assert len(mapping['regions'])==int(np.prod(grid));spatial_grid(scores,grid)
            for path in mapping['paths'].values():assert Path(path).exists()
        assert set(r['conditions'])==set(CONDITIONS)
        for name,v in r['conditions'].items():
            assert p.score('spinbench',row,v['prediction'])==v['score']
            assert [a['budget']for a in v['attempts']]==manifest['budgets'][:len(v['attempts'])]
            for a in v['attempts']:
                assert tokenizer.decode(a['generated_token_ids'],skip_special_tokens=True).strip()==a['prediction']
                ended=bool(a['generated_token_ids']and a['generated_token_ids'][-1]in eos)
                assert a['ended_with_eos']==ended and a['budget_exhausted']==(not ended)and len(a['generated_token_ids'])<=a['budget']
            assert all(a['budget_exhausted']for a in v['attempts'][:-1])
            assert v['prediction']==v['attempts'][-1]['prediction']and v['generation']['budget_exhausted']==v['attempts'][-1]['budget_exhausted']
            if name!='baseline':
                for j,check in enumerate(v['retention']):
                    s=attr['scores'][j];assert check['retained_unchanged']and check['others_equal_original_mean']
                    expected=[i for i,x in enumerate(s)if x>0]if name=='patch_gold_positive'else sorted(range(len(s)),key=lambda i:(-s[i],i))[:len(s)//2]if name=='patch_gold_top50'else None
                    if expected is not None:assert check['kept_indices']==expected
                    else:assert check['retained']==len(r['conditions']['patch_gold_positive']['retention'][j]['kept_indices'])
        for name in ['post_gold_positive','pre_gold_positive']:
            r['conditions'][name]=reference['conditions'][name]
        for name,v in r['conditions'].items():
            letter,rule=explicit_terminal_letter(v['prediction']);v['terminal_letter']=letter;v['terminal_correct']=letter==r['gold']if letter is not None else False;v['native_correct']=bool(v['score']['correct'])
            if letter is None or v['generation']['budget_exhausted']:anomalies.append(dict(row_index=r['row_index'],condition=name,unresolved=letter is None,truncated=v['generation']['budget_exhausted']))
        records.append(r)
    conditions=CONDITIONS+['post_gold_positive','pre_gold_positive'];counts={}
    for name in conditions:
        values=[r['conditions'][name]for r in records]
        counts[name]=dict(n=len(records),terminal_correct=sum(v['terminal_correct']for v in values),native_correct=sum(v['native_correct']for v in values),
            unresolved=sum(v['terminal_letter']is None for v in values),truncated=sum(v['generation']['budget_exhausted']for v in values))
    comparisons=[paired(records,name,'baseline')for name in conditions[1:]]
    comparisons += [paired(records,'patch_gold_positive',name)for name in ['patch_random_matched_positive','pre_gold_positive','post_gold_positive']]
    launch=json.loads((out/'launcher.json').read_text());assert all(w['returncode']==0 for w in launch['workers'])
    complete=all(v['truncated']==0 for v in counts.values())
    summary=dict(complete=complete,coverage_complete=True,questions=len(records),outputs=len(records)*len(CONDITIONS),counts=counts,comparisons=comparisons,
        anomalies=anomalies,row_files_sha256=digest.hexdigest(),reference='Same 256 rows from preceding full campaign; post/pre positive shown as paired references',
        baseline_full_token_disagreements=[r['row_index']for r in records if not r['conditions']['baseline']['matches_full_baseline_tokens']])
    write_json(out/'summary.json',summary)
    lines=['# 输入 patch embedding 的图片区域 Gold-IG','',f'256题、{len(CONDITIONS)}组新生成条件；全视觉编码器50步IG。Gold目标，属于oracle实验。',
        '归因位置为patch卷积输出、位置编码之前。热力图已按模型实际2×2块顺序反变换回原图，每张图红正蓝负；颜色强度在每张图内归一化，不可直接跨图比较。','',
        '| 条件 | 正确数 | 准确率 | 相对原图 / pp | 截断 | 无明确答案 |','|---|---:|---:|---:|---:|---:|']
    base=counts['baseline']['terminal_correct']/len(records)
    for name,c in counts.items():
        acc=c['terminal_correct']/c['n'];lines.append(f'| {name} | {c["terminal_correct"]}/{c["n"]} | {100*acc:.2f}% | {100*(acc-base):+.2f} | {c["truncated"]} | {c["unresolved"]} |')
    lines+=['','这是固定256题探索性对照；准确率计入全部题，无法明确解析最终答案则计错。若存在最终未EOS的输出，完整标志不会发布。',
        '均值替换patch embedding衡量的是输入局部信息的干预效果；下游视觉注意力会混合区域，不能将高归因patch自动等同于语义物体。完整配对区间、与随机/投影前后比较见summary.json。',
        f'原图重新生成与前一全量测试的token序列不一致题数：{len(summary["baseline_full_token_disagreements"])}。','',
        '[逐题图片区域与回答](responses.html)']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    parts=['<!doctype html><meta charset="utf-8"><title>Input patch IG regions</title><style>body{font:15px system-ui;margin:24px}img{max-width:46%;max-height:400px}pre{white-space:pre-wrap}details{margin:20px 0}</style><h1>输入 patch embedding 区域 Gold-IG</h1><p>红正蓝负；每图单独归一化；oracle归因。mask是patch选择，非物体标注。</p>']
    for r in records:
        parts.append(f'<details><summary>Row {r["row_index"]} / {html.escape(r["task"])} / Gold {r["gold"]}</summary><pre>{html.escape(r["prompt"])}</pre>')
        for m in json.loads(Path(r['regions_path']).read_text()):
            for kind in ['original','overlay','positive_mask']:
                rel=os.path.relpath(m['paths'][kind],out);parts.append(f'<img loading="lazy" src="{html.escape(rel)}" alt="{kind}">')
        for name,v in r['conditions'].items():parts.append(f'<h3>{name} / {v["terminal_letter"]} / correct {v["terminal_correct"]}</h3><pre>{html.escape(v["prediction"])}</pre>')
        parts.append('</details>')
    (out/'responses.html').write_text('\n'.join(parts))
    doc=ROOT/'docs/patch-embedding-region-ig-20261118.md';doc.write_text('\n'.join(lines).replace('(responses.html)',f'(../{out.relative_to(ROOT)}/responses.html)')+'\n')
    if complete:write_json(out/'completion.json',dict(complete=True,questions=len(records),outputs=summary['outputs'],report=str(doc.relative_to(ROOT)),summary_sha256=sha(out/'summary.json')))
    print(json.dumps(dict(complete=complete,counts=counts)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['setup','worker','report']);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();args.output=args.output.resolve()
    assert 1<=args.workers<=4 and 0<=args.worker<args.workers
    if args.mode=='setup':setup(args.output)
    elif args.mode=='worker':worker(args)
    else:report(args.output)
