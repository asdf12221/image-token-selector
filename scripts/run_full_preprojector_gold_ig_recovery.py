"""Recovery worker: distinguish native logits from finite-precision IG endpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
RESOURCE=Path('/home/jingyue/icml2027')
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import prepare,write_json,option_letters

CONDITIONS=['baseline','post_gold_positive','pre_gold_positive','post_random_matched_positive',
            'pre_random_matched_positive','post_gold_top50','pre_gold_top50','pre_group_ig_post_top50']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(out):
    prior=ROOT/'results/preprojector-gold-ig-20261116/manifest.json'
    prior_manifest=json.loads(prior.read_text())
    prior_plan={v['row_index']:v for v in prior_manifest['plan']}
    assert json.loads((prior.parent/'completion.json').read_text())['complete']
    rows=[json.loads(x)for x in (RESOURCE/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    indices=list(range(len(rows)));assert len(indices)==2739
    plan=[]
    for i in indices:
        if i%250==0:print(f'Preflight cache hashes {i}/{len(indices)}',flush=True)
        feature=ROOT/f'results/object-region-spinbench-20261103/rows/{i:05d}/tokens.pt'
        attr=ROOT/f'results/visual-ig-spinbench-50steps-20261102/attributions/gold/{i:05d}.json'
        a=json.loads(attr.read_text());assert a['steps']==50 and a['target_option']==rows[i]['answer']
        item=dict(row_index=i,task=rows[i]['metadata']['task_type'],feature_path=str(feature),
            feature_sha256=sha(feature),post_attribution_path=str(attr),post_attribution_sha256=sha(attr))
        if i in prior_plan:
            saved=json.loads((prior.parent/'rows'/f'{i:05d}.json').read_text())
            assert all(saved[k]==v for k,v in item.items())
            assert all(saved['exact_checks'].values())
            path=Path(saved['pre_attribution_path']);assert sha(path)==saved['pre_attribution_sha256']
            item.update(reused_pre_attribution_path=str(path),reused_pre_attribution_sha256=sha(path))
        plan.append(item)
    sources=['scripts/run_full_preprojector_gold_ig.py','scripts/launch_full_preprojector_gold_ig.py','evaluation/visual_ig.py','evaluation/entropy_ig_retention.py',
             'evaluation/models.py','evaluation/protocols.py','scripts/run_visual_ig_ablation.py',
             'scripts/report_full_preprojector_gold_ig.py','scripts/queue_full_preprojector_gold_ig.py',
             'scripts/audit_cross_task_image_shuffle.py','scripts/report_cross_task_image_shuffle.py','evaluation/image_shuffle_tasks.py']
    import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
    model_source=Path(modeling.__file__)
    manifest=dict(protocol='preprojector-gold-ig-full-long-generation-v1',model='Qwen3.5-9B',plan=plan,
        selection='All 2739 SpinBench test rows in original order; no outcome filtering. Regenerate all eight conditions with larger budgets; reuse verified 50-step pre IG for the prior 256 rows only.',
        prior_selection_manifest=str(prior),prior_selection_sha256=sha(prior),conditions=CONDITIONS,
        attribution=dict(target='Gold option next-token raw logit at original prompt; oracle',steps=50,
            quadrature='Right endpoints k/50',pre_boundary='Visual encoder final hidden states immediately before model.model.visual.merger, before its LayerNorm and 2x2 concatenation',
            post_boundary='Merger output fed to the LLM',baseline='Per-image coordinate-wise original-token mean, FP32 reduced then BF16, separately at each attribution boundary',
            pre_path='Interpolate pre-merger hidden states and differentiate through frozen LayerNorm, concatenation, MLP projector, and decoder; no vision encoder recomputation along IG path',
            caveat='The nonlinear merger makes pre/post means and straight paths different; this is not a pure change-of-coordinate comparison'),
        intervention='Keep original selected vectors and positions, replace other vectors by original same-image mean at the selected boundary; do not delete tokens',
        grouped_control='Sum signed IG over the exact four contiguous pre-merger tokens consumed by each merger output; rank output groups and replace post-merger tokens at 50% to match post-intervention granularity',
        random_control='Per-image random selections match the corresponding positive-IG retained counts, deterministic seed 20261116',
        generation=dict(budgets=[8192,16384,32768],enable_thinking=False,do_sample=False,
            completion_policy='Require every final generation to end with EOS before publishing completion; preserve exhausted attempts and unresolved choices, never drop questions',
            prompt='Original unmodified SpinBench problem; no answer-label suffix added'),
        max_simultaneous_gpus=4,gpu_policy='GPU 0,1,2,3 only, after both cross-task shuffle phases complete',
        sources={s:sha(ROOT/s)for s in sources},dataset_sha256=sha(RESOURCE/'datasets/SpinBench/test.jsonl'),
        modeling_source=str(model_source),modeling_source_sha256=sha(model_source),
        post_cache_config_sha256=sha(ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions/gold/config.json'))
    assert not(out/'manifest.json').exists(),'Use a new campaign directory for setup'
    write_json(out/'manifest.json',manifest)
    for source in sources:
        dest=out/'sources'/source;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/source).read_bytes())
    print('Prepared',len(plan),'questions',len(CONDITIONS),'conditions; GPU execution not started',flush=True)


def worker(args):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as p
    from evaluation.visual_ig import activation_offload,checkpoint_decoder_for_attribution,integrated_gradients,top_token_indices
    from evaluation.entropy_ig_retention import retain_indices,matched_random_indices
    models.ROOT=p.ROOT=RESOURCE
    torch.set_num_threads(3)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    out=args.output;manifest=json.loads((out/'manifest.json').read_text())
    for source,digest in manifest['sources'].items():assert sha(ROOT/source)==digest,source
    assert sha(Path(manifest['modeling_source']))==manifest['modeling_source_sha256']
    assert sha(RESOURCE/'datasets/SpinBench/test.jsonl')==manifest['dataset_sha256']
    assert sha(ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions/gold/config.json')==manifest['post_cache_config_sha256']
    # Explicit dependency barrier: the user asked for this control after the shuffle experiment.
    dependency=json.loads((args.after/'completion.json').read_text());assert dependency['complete']
    plan=manifest['plan'][args.worker::args.workers];completed=0
    def progress(**kw):write_json(out/f'worker_{args.worker}.json',dict(pid=os.getpid(),worker=args.worker,
        expected=len(plan),completed=completed,updated_at=time.strftime('%F %T'),**kw))
    progress(status='loading')
    adapter=models.Qwen();model=adapter.model;model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    write_json(out/f'environment_{args.worker}.json',adapter.metadata)
    rows=p.load_rows('spinbench');merger=model.model.visual.merger
    merge_size=model.config.vision_config.spatial_merge_size**2;assert merge_size==4
    try:
        for ordinal,item in enumerate(plan):
            i=item['row_index'];dest=out/'rows'/f'{i:05d}.json'
            if dest.exists():completed+=1;continue
            started=time.monotonic();row=rows[i];progress(status='running',row_index=i,phase='encode')
            assert sha(Path(item['feature_path']))==item['feature_sha256']
            assert sha(Path(item['post_attribution_path']))==item['post_attribution_sha256']
            inputs=prepare(adapter,p.sample('spinbench',row))
            with torch.no_grad():encoded=model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
            post=tuple(x.detach()for x in encoded.pooler_output);sizes=[len(x)for x in post]
            pre=tuple(x.detach()for x in torch.split(encoded.last_hidden_state,[n*merge_size for n in sizes]))
            cached=torch.load(item['feature_path'],map_location='cpu',weights_only=True)
            assert len(cached)==len(post)
            for actual,saved in zip(post,cached):assert torch.equal(actual.cpu(),saved['original_features'])
            feed={k:v for k,v in inputs.items()if k!='pixel_values'}
            with torch.no_grad():
                feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,
                    mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,attention_mask=inputs.attention_mask)
            def project(points):
                values=merger(torch.cat(tuple(x.to(post[0].dtype)for x in points)))
                return tuple(torch.split(values,sizes))
            with torch.no_grad():
                reconstructed=project(pre)
                assert all(torch.equal(a,b)for a,b in zip(reconstructed,post)),'Pre-merger capture / projector reconstruction failed'
            target=row['answer'].strip();letters=option_letters(row['problem']);assert target in letters
            target_ids=adapter.processor.tokenizer.encode(target,add_special_tokens=False);assert len(target_ids)==1
            target_id=target_ids[0]
            def scalar(features):
                payload=BaseModelOutputWithPooling(pooler_output=tuple(x.to(post[0].dtype)for x in features))
                value=model.model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,return_dict=True)
                bias=model.lm_head.bias
                if bias is not None:bias=bias[target_id:target_id+1]
                return torch.nn.functional.linear(value.last_hidden_state[:,-1:,:],model.lm_head.weight[target_id:target_id+1],bias).float().reshape(())
            post_attr=json.loads(Path(item['post_attribution_path']).read_text())
            with torch.no_grad():full_logit=float(scalar(post))
            cache_logit_audit=None
            def endpoint_score(points,evaluate):
                means=tuple(x.float().mean(0).to(x.dtype)for x in points)
                endpoint=tuple((m.float()+(x.float()-m.float())).detach().requires_grad_(True)for x,m in zip(points,means))
                with activation_offload(),torch.enable_grad():
                    value=float(evaluate(endpoint).detach())
                return value
            if full_logit!=post_attr['score_original']:
                # score_original is the last gradient-enabled interpolation evaluation,
                # not the separately cached native vocabulary logit. Require exact
                # agreement with both historical execution paths; do not relax a tolerance.
                current_endpoint=endpoint_score(post,scalar)
                with torch.no_grad():
                    payload=BaseModelOutputWithPooling(pooler_output=post)
                    native_logits=model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,
                        logits_to_keep=1,return_dict=True).logits
                    current_native=float(native_logits[0,-1,target_id]);del native_logits
                historical_native=post_attr['original_option_logits'][post_attr['option_letters'].index(target)]
                cache_logit_audit=dict(native_scalar=full_logit,historical_ig_endpoint=post_attr['score_original'],
                    current_ig_endpoint=current_endpoint,current_native_vocab=current_native,historical_native_vocab=historical_native,
                    endpoint_exact_match=current_endpoint==post_attr['score_original'],native_vocab_exact_match=current_native==historical_native,
                    explanation='Historical score_original is a gradient-enabled interpolation endpoint; native original_option_logits are a separate cached execution. Both paths independently replayed exactly.')
                write_json(out/'precision_audits'/f'{i:05d}.json',cache_logit_audit)
                assert cache_logit_audit['endpoint_exact_match']and cache_logit_audit['native_vocab_exact_match'],(i,cache_logit_audit)
                print('CACHE_ENDPOINT_AUDIT',i,cache_logit_audit,flush=True)
            pre_attr_path=out/'attributions'/f'{i:05d}.json'
            if pre_attr_path.exists():pre_attr=json.loads(pre_attr_path.read_text())
            elif 'reused_pre_attribution_path'in item:
                source=Path(item['reused_pre_attribution_path'])
                assert sha(source)==item['reused_pre_attribution_sha256']
                pre_attr=json.loads(source.read_text())
                assert pre_attr['steps']==50 and pre_attr['target_option']==target
                assert pre_attr['score_original']==full_logit
                assert pre_attr['pre_tokens_per_image']==[len(x)for x in pre]and pre_attr['post_tokens_per_image']==sizes
                write_json(pre_attr_path,pre_attr)
            else:
                def step(k,total,value):
                    progress(status='running',row_index=i,phase='integrating',integration_step=k,target_score=value)
                    if k==1 or k%10==0:print(f'worker={args.worker} row={i} IG={k}/{total} logit={value}',flush=True)
                with activation_offload():scores,diagnostics=integrated_gradients(pre,lambda points:scalar(project(points)),50,step)
                if diagnostics['score_original']!=full_logit:
                    assert diagnostics['score_original']==endpoint_score(pre,lambda points:scalar(project(points)))
                pre_attr=dict(**diagnostics,row_index=i,target_option=target,target_token_id=target_id,
                    pre_tokens_per_image=[len(x)for x in pre],post_tokens_per_image=sizes,
                    scores=[x.cpu().tolist()for x in scores])
                write_json(pre_attr_path,pre_attr)
            pre_scores=[torch.tensor(x,dtype=torch.float32)for x in pre_attr['scores']]
            post_scores=[torch.tensor(x,dtype=torch.float32)for x in post_attr['scores']]
            pre_positive=[[j for j,v in enumerate(s)if v>0]for s in pre_scores]
            post_positive=[[j for j,v in enumerate(s)if v>0]for s in post_scores]
            pre_top=[top_token_indices(s,50).tolist()for s in pre_scores]
            post_top=[top_token_indices(s,50).tolist()for s in post_scores]
            grouped=[s.reshape(-1,merge_size).sum(1)for s in pre_scores]
            grouped_top=[top_token_indices(s,50).tolist()for s in grouped]
            pre_random=[matched_random_indices(len(x),len(indices),i,j)for j,(x,indices)in enumerate(zip(pre,pre_positive))]
            post_random=[matched_random_indices(len(x),len(indices),i,j)for j,(x,indices)in enumerate(zip(post,post_positive))]
            choices={'post_gold_positive':(post,post_positive,False),'pre_gold_positive':(pre,pre_positive,True),
                'post_random_matched_positive':(post,post_random,False),'pre_random_matched_positive':(pre,pre_random,True),
                'post_gold_top50':(post,post_top,False),'pre_gold_top50':(pre,pre_top,True),
                'pre_group_ig_post_top50':(post,grouped_top,False)}
            def generate(features,native=False,condition='baseline'):
                attempt_path=out/'generation_attempts'/f'{i:05d}'/(condition+('_native'if native else'')+'.json')
                attempts=[];n=inputs.input_ids.shape[1]
                if attempt_path.exists():
                    prior_attempts=json.loads(attempt_path.read_text())
                    assert prior_attempts['row_index']==i and prior_attempts['input_tokens']==n
                    attempts=prior_attempts['attempts']
                context_limit=model.config.text_config.max_position_embeddings
                for budget in manifest['generation']['budgets']:
                    if attempts:
                        if not attempts[-1]['budget_exhausted']:break
                        if budget<=attempts[-1]['budget']:continue
                    assert n+budget<=context_limit,(i,n,budget,context_limit)
                    # Let generation prepare multimodal position IDs itself, as in native inference.
                    generation_feed={k:v for k,v in feed.items()if k!='position_ids'}
                    kwargs=dict(inputs)if native else dict(generation_feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)})
                    model.model.rope_deltas=None
                    with torch.no_grad():output=model.generate(**kwargs,max_new_tokens=budget,do_sample=False,use_cache=True)
                    ids=output[0,n:].tolist();prediction=adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
                    eos=model.generation_config.eos_token_id;eos=[eos]if isinstance(eos,int)else eos
                    exhausted=not bool(ids and ids[-1]in eos)
                    attempts.append(dict(prediction=prediction,generated_token_ids=ids,budget=budget,budget_exhausted=exhausted,
                        ended_with_eos=bool(ids and ids[-1]in eos)))
                    write_json(attempt_path,dict(row_index=i,condition=condition,native=native,input_tokens=n,attempts=attempts))
                    if not exhausted:break
                final=attempts[-1];prediction=final['prediction'];ids=final['generated_token_ids']
                budget=final['budget'];exhausted=final['budget_exhausted']
                return dict(prediction=prediction,score=p.score('spinbench',row,prediction),attempts=attempts,
                    generation=dict(generated_tokens=len(ids),budget=budget,budget_exhausted=exhausted,input_tokens=n))
            record=dict(**item,cache_logit_audit=cache_logit_audit,recovery_runner_sha256=sha(Path(__file__)),worker=args.worker,gold=target,images=row['images'],prompt=row['problem'],image_grid_thw=inputs.image_grid_thw.tolist(),
                pre_tokens_per_image=[len(x)for x in pre],post_tokens_per_image=sizes,
                pre_attribution_path=str(pre_attr_path),pre_attribution_sha256=sha(pre_attr_path),
                post_diagnostics={k:post_attr[k]for k in ['score_original','score_mean_baseline','ig_sum','completeness_residual']},
                pre_diagnostics={k:pre_attr[k]for k in ['score_original','score_mean_baseline','ig_sum','completeness_residual']},
                exact_checks=dict(native_features_equal_historical_cache=True,projecting_captured_pre_equals_original_post=True,
                    original_gold_logit_equals_historical_cache=True),conditions={})
            partial_path=out/'partial_rows'/f'{i:05d}.json'
            if partial_path.exists():
                saved=json.loads(partial_path.read_text())
                assert saved['gold']==target and saved['row_index']==i
                assert all(saved[k]==v for k,v in item.items())
                record['conditions']=saved['conditions']
                if saved.get('native_cached_generation_parity'):record['native_cached_generation_parity']=True
            for condition in CONDITIONS:
                if condition in record['conditions']:continue
                progress(status='running',row_index=i,phase='generating',condition=condition)
                if condition=='baseline':features=post;checks=None
                else:
                    original,selected,is_pre=choices[condition]
                    changed,checks=retain_indices(original,selected)
                    with torch.no_grad():features=project(changed)if is_pre else changed
                result=generate(features,condition=condition);result['retention']=checks
                with torch.no_grad():result['gold_next_token_logit']=float(scalar(features))
                if condition=='baseline'and ordinal==0:
                    native=generate(post,native=True)
                    assert native['attempts'][-1]['generated_token_ids']==result['attempts'][-1]['generated_token_ids']
                    record['native_cached_generation_parity']=True
                record['conditions'][condition]=result
                write_json(partial_path,record)
                if condition!='baseline':del changed
            record['seconds']=time.monotonic()-started;write_json(dest,record)
            completed+=1;progress(status='running',row_index=i,phase='saved')
            print(f'worker={args.worker} completed={completed}/{len(plan)} row={i} seconds={record["seconds"]:.2f} '+str({c:v['score']['correct']for c,v in record['conditions'].items()}),flush=True)
            del inputs,encoded,pre,post,feed,cached,features,reconstructed,record,pre_scores,post_scores
        progress(status='complete')
    except Exception as exc:
        progress(status='failed',error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['setup','worker'])
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--after',type=Path,default=ROOT/'results/cross-task-image-shuffle-20261116')
    args=parser.parse_args()
    if not 1<=args.workers<=4 or not 0<=args.worker<args.workers:parser.error('At most four GPU workers')
    if args.mode=='setup':setup(args.output)
    else:worker(args)
