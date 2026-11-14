"""Finite per-question cached-V boosting, with a split-prefill identity gate."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json,prepare
from evaluation.visual_value_boost import selected_positions,clone_and_boost

CACHE=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
FEATURES=ROOT/'results/object-region-spinbench-20261103/rows'
BASELINE=ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
PLAN_SOURCE=ROOT/'results/ig-gold-wrong-confidence-20261103/selection_plan.jsonl'
PERCENTS=(10,25,50,75)
TARGETS=('model','gold','random')
SMOKE=(0,20,238,2619)
SOURCES=('evaluation/visual_value_boost.py','scripts/run_visual_value_boost.py',
    'scripts/run_visual_value_boost_campaign.py','scripts/summarize_visual_value_boost.py',
    'evaluation/models.py','evaluation/protocols.py','scripts/run_visual_ig_ablation.py')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare_campaign(output):
    output.mkdir(parents=True,exist_ok=True)
    plan=PLAN_SOURCE.read_bytes()
    manifest=dict(protocol='ig-selected-cached-v-boost-split-prefill-v1',expected=2739,
        percentages=list(PERCENTS),targets=list(TARGETS),factor=2.0,budget=128,
        seed=20261103,model='Qwen3.5-9B',paper='https://arxiv.org/abs/2610.27341',
        adaptation='Existing IG masks, unchanged original prompt; prefix ends before final text token; scale cached V once, then resume standard greedy generation',
        layer_scope='all full_attention layers only; linear_attention recurrent and convolution states unchanged',
        intervention='V[selected] *= 2; K, unselected V, post-merger embeddings, sequence and positions unchanged',
        identity_gate='factor=1 split-prefill generation tokens exactly match standard full-prefill on four smoke rows',
        source_sha256={f:sha(ROOT/f) for f in SOURCES},
        model_config_sha256=sha(ROOT/'models/Qwen3.5-9B/config.json'),
        baseline_sha256=sha(BASELINE),dataset_sha256=sha(ROOT/'datasets/SpinBench/test.jsonl'),
        plan_sha256=hashlib.sha256(plan).hexdigest())
    config=output/'manifest.json'
    if config.exists():
        assert json.loads(config.read_text())==manifest
        assert sha(output/'selection_plan.jsonl')==manifest['plan_sha256']
    else:
        (output/'selection_plan.jsonl').write_bytes(plan)
        write_json(config,manifest)
        for f in SOURCES:
            path=output/'sources'/f;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/f).read_bytes())
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--num-shards',type=int,default=2)
    p.add_argument('--validate-before-full',action='store_true')
    p.add_argument('--smoke-only',action='store_true')
    args=p.parse_args()
    if args.prepare_only:print(json.dumps(prepare_campaign(args.output)));return
    manifest=json.loads((args.output/'manifest.json').read_text())
    for f,h in manifest['source_sha256'].items():assert sha(ROOT/f)==h,f
    assert sha(args.output/'selection_plan.jsonl')==manifest['plan_sha256']
    plan=[json.loads(x) for x in (args.output/'selection_plan.jsonl').read_text().splitlines()]
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows,sample,score
    torch.set_num_threads(4)
    worker=args.output/'workers'/f'{os.getpid()}.json'
    def progress(**kw):write_json(worker,dict(pid=os.getpid(),shard=args.shard,updated_at=time.strftime('%F %T'),**kw))
    progress(status='loading')
    adapter=Qwen();model=adapter.model;model.requires_grad_(False)
    rows=load_rows('spinbench');assert len(rows)==len(plan)==2739
    history={r['row_index']:r for r in map(json.loads,BASELINE.read_text().splitlines())}
    kinds=model.config.text_config.layer_types
    layers=[j for j,k in enumerate(kinds) if k=='full_attention']
    assert layers==[3,7,11,15,19,23,27,31]
    write_json(args.output/'workers'/f'{os.getpid()}_environment.json',dict(adapter.metadata,boosted_layers=layers))

    def run_row(index,validate=False):
        folder=args.output/'rows'/f'{index:05d}';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'row.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
            started=time.monotonic();progress(status='running',row_index=index,phase='prepare')
            item=plan[index];row=rows[index]
            fp=FEATURES/f'{index:05d}'/'tokens.pt';assert sha(fp)==item['features_sha256']
            saved=torch.load(fp,map_location='cpu',weights_only=True)
            features=tuple(x['original_features'].to(adapter.device) for x in saved)
            inputs=prepare(adapter,sample('spinbench',row));prompt_len=inputs.input_ids.shape[1]
            assert inputs.image_grid_thw.tolist()==[x['image_grid_thw'] for x in saved]
            assert inputs.input_ids[0,-1].item()!=model.config.image_token_id
            all_visual=torch.nonzero(inputs.input_ids[0]==model.config.image_token_id).flatten()
            assert len(all_visual)==sum(item['tokens_per_image']) and int(all_visual.max())<prompt_len-1
            attrs={}
            for target in ('model','gold'):
                path=CACHE/target/f'{index:05d}.json';assert sha(path)==item[f'{target}_ig_sha256']
                attrs[target]=json.loads(path.read_text())
                assert attrs[target]['tokens_per_image']==[len(x) for x in features]
            payload=BaseModelOutputWithPooling(pooler_output=features)
            with torch.inference_mode():
                pos,delta=model.model.get_rope_index(input_ids=inputs.input_ids,
                    mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,
                    attention_mask=inputs.attention_mask)
                model.model.rope_deltas=delta
                prefix=dict(input_ids=inputs.input_ids[:,:-1],attention_mask=inputs.attention_mask[:,:-1],
                    mm_token_type_ids=inputs.mm_token_type_ids[:,:-1],image_grid_thw=inputs.image_grid_thw,
                    position_ids=pos[...,:-1],mm_encoder_outputs={'image':payload},use_cache=True,return_dict=True)
                out=model.model(**prefix)
                pristine=out.past_key_values;del out
                assert pristine.get_seq_length()==prompt_len-1
            letters=attrs['model']['option_letters']
            ids=[adapter.processor.tokenizer.encode(c,add_special_tokens=False) for c in letters]
            assert all(len(x)==1 for x in ids);ids=[x[0] for x in ids]

            def generate(cache=None,full=False):
                first=[]
                def capture(module,args,output):
                    if not first:first.extend(float(output.logits[0,-1,j]) for j in ids)
                hook=model.register_forward_hook(capture)
                model.model.rope_deltas=delta.clone()
                kwargs=dict(input_ids=inputs.input_ids,attention_mask=inputs.attention_mask,
                    max_new_tokens=128,do_sample=False,use_cache=True)
                if full:kwargs.update(image_grid_thw=inputs.image_grid_thw,
                    mm_token_type_ids=inputs.mm_token_type_ids,mm_encoder_outputs={'image':payload})
                else:kwargs['past_key_values']=cache
                try:
                    with torch.inference_mode():outputs=model.generate(**kwargs)
                finally:hook.remove()
                tokens=outputs[0,prompt_len:].cpu().tolist()
                text=adapter.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
                logits=dict(zip(letters,first));v=torch.tensor(first,dtype=torch.float64).softmax(0).tolist()
                return dict(prediction=text,generated_token_ids=tokens,score=score('spinbench',row,text),
                    generation=dict(generated_tokens=len(tokens),budget_exhausted=len(tokens)>=128,input_tokens=prompt_len),
                    option_logits=logits,gold_probability=v[letters.index(item['gold'])],
                    candidate_correct=max(letters,key=lambda c:logits[c])==item['gold'])

            baseline_cache,identity_audit=clone_and_boost(pristine,kinds,[],1)
            progress(status='running',row_index=index,phase='identity')
            identity=generate(baseline_cache);del baseline_cache
            validation=None
            if validate:
                original=generate(full=True)
                validation=dict(full_prefill=original,exact_generated_tokens=original['generated_token_ids']==identity['generated_token_ids'],
                    historical_prediction_match=original['prediction']==history[index]['prediction'],
                    max_first_option_logit_difference=max(abs(original['option_logits'][c]-identity['option_logits'][c]) for c in letters))
                write_json(folder/'identity_validation.json',validation)
                assert validation['exact_generated_tokens'],'Split-prefill identity failed: full launch blocked'
                assert validation['historical_prediction_match'],'Cached features baseline differs from historical output'
            conditions=[]
            for target in TARGETS:
                attribution=attrs['gold' if target=='gold' else 'model']
                for percent in PERCENTS:
                    progress(status='running',row_index=index,phase='boost',target=target,percent=percent)
                    selected,checks=selected_positions(inputs.input_ids,model.config.image_token_id,
                        item['tokens_per_image'],attribution['scores'],percent,target,index)
                    with torch.inference_mode():boosted,audit=clone_and_boost(pristine,kinds,selected,manifest['factor'])
                    result=generate(boosted);del boosted
                    condition=dict(target=target,percent=percent,factor=manifest['factor'],selection=checks,
                        cache_audit=audit,**result)
                    write_json(folder/f'{target}_{percent:03d}.json',condition)
                    conditions.append(condition)
            record=dict(row_index=index,task=item['task'],gold=item['gold'],letters=letters,
                prompt_length=prompt_len,visual_sequence_positions=all_visual.cpu().tolist(),
                held_out_prompt_token_id=int(inputs.input_ids[0,-1]),
                features_sha256=item['features_sha256'],ig_sha256={t:item[f'{t}_ig_sha256'] for t in ('gold','model')},
                baseline_identity=identity,historical_correct=history[index]['score']['correct'],
                identity_validation=validation,conditions=conditions,seconds=time.monotonic()-started)
            write_json(folder/'result.json',record)
            print(f'row={index} completed seconds={record["seconds"]:.2f}',flush=True)
            return record

    if args.validate_before_full or args.smoke_only:
        records=[run_row(i,True) for i in SMOKE]
        assert all(r['identity_validation']['exact_generated_tokens'] for r in records)
        write_json(args.output/'smoke_validation.json',dict(passed=True,indices=list(SMOKE),
            checks='lambda1 exact generated-token identity, original historical output, exact K/V/state boundary checks'))
        if args.smoke_only:progress(status='smoke_complete');return
    for index in range(args.shard,len(rows),args.num_shards):run_row(index)
    progress(status='complete')


if __name__=='__main__':main()
