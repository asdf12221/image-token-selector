"""Paired correct/wrong-target IG interventions and next-option confidence."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json
from evaluation.ig_answer_confidence import wrong_answer,confidence

CACHE=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
FEATURES=ROOT/'results/object-region-spinbench-20261103/rows'
PERCENTS=(10,25,50,75)
SOURCES=['scripts/run_ig_answer_confidence.py','scripts/run_ig_answer_confidence_campaign.py',
    'scripts/summarize_ig_answer_confidence.py','evaluation/ig_answer_confidence.py',
    'evaluation/visual_ig.py','evaluation/models.py','evaluation/protocols.py',
    'scripts/run_visual_ig_ablation.py']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare_campaign(output):
    from evaluation.protocols import load_rows
    rows=load_rows('spinbench');assert len(rows)==2739
    plan=[]
    for i,row in enumerate(rows):
        gp,mp=CACHE/'gold'/f'{i:05d}.json',CACHE/'model'/f'{i:05d}.json'
        gold,model=json.loads(gp.read_text()),json.loads(mp.read_text())
        result_path=FEATURES/f'{i:05d}'/'result.json';r=json.loads(result_path.read_text())
        assert r['ig_sha256']=={'gold':sha(gp),'model':sha(mp)}
        assert gold['option_letters']==model['option_letters']
        assert gold['original_option_logits']==model['original_option_logits']
        assert gold['tokens_per_image']==model['tokens_per_image']
        answer=row['answer'].strip();assert answer==gold['target_option']
        wrong=wrong_answer(gold['option_letters'],gold['original_option_logits'],answer)
        plan.append(dict(row_index=i,task=row['metadata']['task_type'],gold=answer,wrong=wrong,
            letters=gold['option_letters'],frozen_original_option_logits=gold['original_option_logits'],
            original_candidate_correct=model['target_option']==answer,
            reuse_wrong_model_cache=model['target_option']==wrong,
            tokens_per_image=gold['tokens_per_image'],gold_ig_sha256=sha(gp),model_ig_sha256=sha(mp),
            features_sha256=r['tokens_sha256'],region_result_sha256=sha(result_path)))
    encoded=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in plan)
    manifest=dict(protocol='paired-gold-hardest-wrong-ig-confidence-v1',task='spinbench',model='Qwen3.5-9B',
        expected=2739,percentages=list(PERCENTS),steps=50,
        wrong_target='highest frozen original-image option logit excluding gold; stable original option order on ties; fixed before intervention',
        ranking='signed IG of fixed target next-token logit; per image descending; original-index tie break',
        replacement='same-image original token mean, FP32 reduced then BF16; retain original vectors and positions',
        primary_confidence='softmax only among candidate letter next-token logits under unchanged original prompt',
        secondary_confidence='gold next-token probability over full vocabulary; candidate probability mass; logit margins',
        classification='argmax candidate logits; distinct from historical free-generation accuracy',
        controls=['full original features','all-mean features'],generation=False,
        label_policy='Both target-selection arms use gold labels: oracle mechanism analysis, not label-free inference',
        feature_source=str(FEATURES),attribution_cache=str(CACHE),
        dataset_sha256=sha(ROOT/'datasets/SpinBench/test.jsonl'),plan_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
        source_sha256={f:sha(ROOT/f) for f in SOURCES},
        cache_config_sha256={t:sha(CACHE/t/'config.json') for t in ['gold','model']},
        cached_wrong_rows=sum(x['reuse_wrong_model_cache'] for x in plan),
        new_wrong_ig_rows=sum(not x['reuse_wrong_model_cache'] for x in plan))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'manifest.json').exists():
        assert json.loads((output/'manifest.json').read_text())==manifest
        assert (output/'selection_plan.jsonl').read_text()==encoded
    else:
        (output/'selection_plan.jsonl').write_text(encoded)
        (output/'sources').mkdir()
        for f in SOURCES:(output/'sources'/Path(f).name).write_bytes((ROOT/f).read_bytes())
        write_json(output/'manifest.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--num-shards',type=int,default=2)
    p.add_argument('--validate-before-full',action='store_true')
    args=p.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare_campaign(args.output),ensure_ascii=False),flush=True);return
    manifest=json.loads((args.output/'manifest.json').read_text())
    for f,h in manifest['source_sha256'].items():assert sha(ROOT/f)==h,f
    plan_raw=(args.output/'selection_plan.jsonl').read_bytes()
    assert hashlib.sha256(plan_raw).hexdigest()==manifest['plan_sha256']
    plan=[json.loads(x) for x in plan_raw.decode().splitlines()]
    assert 0<=args.shard<args.num_shards
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows,sample
    from evaluation.visual_ig import integrated_gradients,activation_offload,checkpoint_decoder_for_attribution,retain_top_tokens,per_image_means
    from scripts.run_visual_ig_ablation import prepare
    torch.set_num_threads(4)
    worker=args.output/'workers'/f'{os.getpid()}.json'
    def progress(**kwargs):
        write_json(worker,dict(pid=os.getpid(),shard=args.shard,num_shards=args.num_shards,
            updated_at=time.strftime('%F %T'),**kwargs))
    progress(status='loading')
    adapter=Qwen();model=adapter.model;model.requires_grad_(False);checkpoint_decoder_for_attribution(model)
    write_json(args.output/'workers'/f'{os.getpid()}_environment.json',adapter.metadata)
    rows=load_rows('spinbench')

    def run_row(index):
        item=plan[index];folder=args.output/'rows'/f'{index:05d}';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'row.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
            started=time.monotonic();progress(status='running',row_index=index,phase='preparing')
            fp=FEATURES/f'{index:05d}'/'tokens.pt';assert sha(fp)==item['features_sha256']
            saved=torch.load(fp,map_location='cpu',weights_only=True)
            features=tuple(t['original_features'].to(adapter.device) for t in saved)
            assert [len(x) for x in features]==item['tokens_per_image']
            inputs=prepare(adapter,sample('spinbench',rows[index]))
            assert inputs.image_grid_thw.tolist()==[t['image_grid_thw'] for t in saved]
            feed={k:v for k,v in inputs.items() if k!='pixel_values'}
            with torch.no_grad():
                feed['position_ids'],_=model.model.get_rope_index(input_ids=inputs.input_ids,
                    mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,
                    attention_mask=inputs.attention_mask)
            letters=item['letters'];ids=[adapter.processor.tokenizer.encode(c,add_special_tokens=False) for c in letters]
            assert all(len(x)==1 for x in ids);ids=[x[0] for x in ids];assert len(set(ids))==len(ids)
            def all_logits(points):
                payload=BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
                out=model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,logits_to_keep=1,return_dict=True)
                return out.logits[0,-1].float()
            def measure(points):
                with torch.no_grad():
                    logits=all_logits(points);v=[float(logits[t]) for t in ids]
                    return confidence(letters,v,item['gold'],item['wrong'],float(torch.logsumexp(logits,dim=0)))
            full=measure(features)
            means=per_image_means(features)
            all_mean=measure(tuple(m.expand_as(x) for m,x in zip(means,features)))
            gp=CACHE/'gold'/f'{index:05d}.json';assert sha(gp)==item['gold_ig_sha256'];gold=json.loads(gp.read_text())
            wrong_path=args.output/'wrong_attributions'/f'{index:05d}.json'
            if item['reuse_wrong_model_cache']:
                mp=CACHE/'model'/f'{index:05d}.json';assert sha(mp)==item['model_ig_sha256']
                wrong=json.loads(mp.read_text());source='historical_model_cache';source_path=mp
            elif wrong_path.exists():
                wrong=json.loads(wrong_path.read_text());source='new_wrong_cache';source_path=wrong_path
            else:
                token_id=ids[letters.index(item['wrong'])]
                def evaluate(points):
                    payload=BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
                    out=model.model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,return_dict=True)
                    bias=model.lm_head.bias
                    if bias is not None:bias=bias[token_id:token_id+1]
                    return torch.nn.functional.linear(out.last_hidden_state[:,-1:,:],
                        model.lm_head.weight[token_id:token_id+1],bias).float().reshape(())
                def step(k,total,value):
                    progress(status='running',row_index=index,phase='wrong_ig',integration_step=k,target_option=item['wrong'])
                    if k in (1,10,25,50):print(f'row={index} wrong={item["wrong"]} IG {k}/50 score={value:.5f}',flush=True)
                with activation_offload():scores,diagnostics=integrated_gradients(features,evaluate,50,step)
                wrong=dict(diagnostics,row_index=index,target_mode='wrong',target_option=item['wrong'],
                    target_token_id=token_id,option_letters=letters,tokens_per_image=item['tokens_per_image'],
                    original_option_logits=item['frozen_original_option_logits'],scores=[x.cpu().tolist() for x in scores],
                    gold_option=item['gold'],features_sha256=item['features_sha256'])
                write_json(wrong_path,wrong);source='new_wrong_cache';source_path=wrong_path
            assert wrong['target_option']==item['wrong'] and wrong['steps']==gold['steps']==50
            assert wrong['row_index']==index and wrong['tokens_per_image']==item['tokens_per_image']
            if source=='new_wrong_cache':assert wrong['features_sha256']==item['features_sha256']
            conditions=[]
            for target,attribution in [('gold',gold),('wrong',wrong)]:
                scores=tuple(torch.tensor(s,dtype=torch.float32) for s in attribution['scores'])
                for percent in PERCENTS:
                    progress(status='running',row_index=index,phase='confidence',target=target,keep_percent=percent)
                    with torch.no_grad():changed,checks=retain_top_tokens(features,scores,percent)
                    result=measure(changed)
                    conditions.append(dict(target=target,target_option=item[target],keep_percent=percent,checks=checks,**result))
                    del changed
            repeat=measure(features)
            error=max(abs(full['option_logits'][c]-repeat['option_logits'][c]) for c in letters)
            assert error<=1e-6,f'Original forward changed across interventions: {error}'
            result=dict(row_index=index,task=item['task'],gold=item['gold'],wrong=item['wrong'],letters=letters,
                original_candidate_correct=item['original_candidate_correct'],baseline_full=full,baseline_all_mean=all_mean,
                conditions=conditions,wrong_ig_source=source,wrong_ig_path=str(source_path),wrong_ig_sha256=sha(source_path),
                gold_ig_sha256=item['gold_ig_sha256'],features_sha256=item['features_sha256'],
                wrong_completeness_residual=wrong['completeness_residual'],full_repeat_max_logit_difference=error,
                original_vs_frozen_max_logit_difference=max(abs(full['option_logits'][c]-v) for c,v in zip(letters,item['frozen_original_option_logits'])),
                seconds=time.monotonic()-started)
            write_json(folder/'result.json',result)
            print(f'row={index} completed source={source} seconds={result["seconds"]:.2f} baseline_Pgold={full["gold_probability"]:.4f}',flush=True)
            return result

    if args.validate_before_full:
        smoke_indices=[0,20,238];smoke=[run_row(i) for i in smoke_indices]
        assert all(len(r['conditions'])==8 for r in smoke)
        assert {'new_wrong_cache','historical_model_cache'}=={r['wrong_ig_source'] for r in smoke}
        for r in smoke:
            assert r['gold']!=r['wrong']
            for v in r['conditions']:
                assert abs(sum(v['option_probabilities'].values())-1)<1e-10
                assert 0<=v['gold_probability']<=1 and 0<=v['gold_full_vocabulary_probability']<=1
                assert all(c['retained']==c['tokens']*v['keep_percent']//100 and c['retained_unchanged'] and c['others_equal_original_mean'] for c in v['checks'])
        write_json(args.output/'smoke_validation.json',dict(passed=True,indices=smoke_indices,
            new_and_reused_wrong_ig_verified=True,paired_masks_and_probabilities_verified=True,
            original_forward_restored=True,updated_at=time.strftime('%F %T')))
    for i in range(args.shard,len(rows),args.num_shards):run_row(i)
    progress(status='complete')


if __name__=='__main__':main()
