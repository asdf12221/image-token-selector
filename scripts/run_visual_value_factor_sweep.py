"""Stronger V-projection factors with the original frozen masks and protocol."""
import argparse
import contextlib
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
from evaluation.visual_value_boost import selected_positions
from evaluation.visual_value_projection import VisualValueProjection

CACHE=ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
FEATURES=ROOT/'results/object-region-spinbench-20261103/rows'
BASELINE=ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
PLAN_SOURCE=ROOT/'results/ig-gold-wrong-confidence-20261103/selection_plan.jsonl'
PERCENTS=(10,25,50,75)
FACTORS=(3.0,4.0,8.0)
TARGETS=('model','gold','random')
SMOKE=(0,20,238,2619)
SOURCES=('evaluation/visual_value_boost.py','evaluation/visual_value_projection.py','scripts/run_visual_value_factor_sweep.py',
    'scripts/run_visual_value_factor_sweep_campaign.py','scripts/summarize_visual_value_factor_sweep.py',
    'evaluation/models.py','evaluation/protocols.py','scripts/run_visual_ig_ablation.py')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare_campaign(output):
    output.mkdir(parents=True,exist_ok=True)
    plan=PLAN_SOURCE.read_bytes()
    manifest=dict(protocol='ig-selected-v-projection-factor-sweep-v1',expected=2739,
        percentages=list(PERCENTS),targets=list(TARGETS),factors=list(FACTORS),budget=128,
        seed=20261103,model='Qwen3.5-9B',paper='https://arxiv.org/abs/2610.27341',
        adaptation='Existing IG masks, unchanged original prompt; scale selected visual v_proj outputs during standard complete prefill, before attention and cache insertion',
        layer_scope='all 8 full_attention layers only; no direct intervention in 24 linear_attention layers; downstream activations can change naturally',
        intervention='Selected image positions in v_proj output *= factor (3,4,8); no direct Q/K or linear-state edits; original post-merger embeddings and complete standard prefill retained',
        identity_gate='factor=1 hooks produce exactly the unhooked generated tokens and option logits on four smoke rows',
        source_sha256={f:sha(ROOT/f) for f in SOURCES},
        model_config_sha256=sha(ROOT/'models/Qwen3.5-9B/config.json'),
        baseline_sha256=sha(BASELINE),dataset_sha256=sha(ROOT/'datasets/SpinBench/test.jsonl'),
        anchor_campaign='results/ig-selected-v-projection-20261103',
        anchor_summary_sha256=sha(ROOT/'results/ig-selected-v-projection-20261103/summary.json'),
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
            letters=attrs['model']['option_letters']
            ids=[adapter.processor.tokenizer.encode(c,add_special_tokens=False) for c in letters]
            assert all(len(x)==1 for x in ids);ids=[x[0] for x in ids]

            def generate(positions=None,factor=1,enabled=True):
                first=[]
                def capture(module,args,output):
                    if not first:first.extend(float(output.logits[0,-1,j]) for j in ids)
                hook=model.register_forward_hook(capture)
                kwargs={k:v for k,v in inputs.items() if k!='pixel_values'}
                kwargs.update(mm_encoder_outputs={'image':payload},max_new_tokens=128,do_sample=False,use_cache=True)
                model.model.rope_deltas=None
                context=VisualValueProjection(model,positions or [],prompt_len,factor) if enabled else contextlib.nullcontext()
                try:
                    with torch.inference_mode(),context as intervention:
                        outputs=model.generate(**kwargs)
                finally:hook.remove()
                audit=intervention.audit if enabled else []
                if enabled:assert [a['layer'] for a in audit]==layers
                tokens=outputs[0,prompt_len:].cpu().tolist()
                text=adapter.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
                logits=dict(zip(letters,first));v=torch.tensor(first,dtype=torch.float64).softmax(0).tolist()
                return dict(prediction=text,generated_token_ids=tokens,score=score('spinbench',row,text),
                    generation=dict(generated_tokens=len(tokens),budget_exhausted=len(tokens)>=128,input_tokens=prompt_len),
                    option_logits=logits,gold_probability=v[letters.index(item['gold'])],
                    candidate_correct=max(letters,key=lambda c:logits[c])==item['gold'],projection_audit=audit)

            progress(status='running',row_index=index,phase='identity')
            identity=generate(all_visual.cpu().tolist(),1)
            validation=None
            if validate:
                original=generate(enabled=False)
                validation=dict(full_prefill=original,exact_generated_tokens=original['generated_token_ids']==identity['generated_token_ids'],
                    historical_prediction_match=original['prediction']==history[index]['prediction'],
                    max_first_option_logit_difference=max(abs(original['option_logits'][c]-identity['option_logits'][c]) for c in letters))
                write_json(folder/'identity_validation.json',validation)
                assert validation['exact_generated_tokens'],'Projection factor=1 identity failed: full launch blocked'
                assert validation['max_first_option_logit_difference']==0,'Factor=1 changed first logits'
                assert validation['historical_prediction_match'],'Cached features baseline differs from historical output'
            conditions=[]
            for factor in FACTORS:
                for target in TARGETS:
                    attribution=attrs['gold' if target=='gold' else 'model']
                    for percent in PERCENTS:
                        progress(status='running',row_index=index,phase='boost',target=target,percent=percent,factor=factor)
                        selected,checks=selected_positions(inputs.input_ids,model.config.image_token_id,
                            item['tokens_per_image'],attribution['scores'],percent,target,index)
                        result=generate(selected,factor)
                        audit=result.pop('projection_audit')
                        condition=dict(target=target,percent=percent,factor=factor,selection=checks,
                            projection_audit=audit,**result)
                        write_json(folder/f'factor_{factor:g}_{target}_{percent:03d}.json',condition)
                        conditions.append(condition)
            record=dict(row_index=index,task=item['task'],gold=item['gold'],letters=letters,
                prompt_length=prompt_len,visual_sequence_positions=all_visual.cpu().tolist(),
                features_sha256=item['features_sha256'],ig_sha256={t:item[f'{t}_ig_sha256'] for t in ('gold','model')},
                baseline_identity=identity,historical_correct=history[index]['score']['correct'],
                identity_validation=validation,conditions=conditions,seconds=time.monotonic()-started)
            write_json(folder/'result.json',record)
            print(f'row={index} completed seconds={record["seconds"]:.2f}',flush=True)
            return record

    if args.validate_before_full or args.smoke_only:
        records=[run_row(i,True) for i in SMOKE]
        assert all(r['identity_validation']['exact_generated_tokens'] and len(r['conditions'])==36 for r in records)
        write_json(args.output/'smoke_validation.json',dict(passed=True,indices=list(SMOKE),
            checks='factor1 exact tokens and first option logits, historical baseline, exact v_proj selected/unselected outputs, decode text bypass'))
        if args.smoke_only:progress(status='smoke_complete');return
    for index in range(args.shard,len(rows),args.num_shards):run_row(index)
    progress(status='complete')


if __name__=='__main__':main()
