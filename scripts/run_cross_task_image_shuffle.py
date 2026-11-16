"""Stratified local benchmark screening with three paired image-token shuffles."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
RESOURCE=Path('/home/jingyue/icml2027')
sys.path.insert(0,str(ROOT))
from evaluation.image_shuffle_tasks import TASKS,stratum,question_key,normalized_metrics,scene_hints,seed_for
from scripts.run_visual_ig_ablation import prepare,write_json

SOURCES=['scripts/run_cross_task_image_shuffle.py','scripts/launch_cross_task_image_shuffle.py','evaluation/image_shuffle_tasks.py',
         'evaluation/models.py','evaluation/protocols.py','scripts/run_visual_ig_ablation.py']
SEEDS=[20261117,20261118,20261119]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def setup(args):
    import evaluation.protocols as p
    p.ROOT=RESOURCE
    groups=[];plan=[];pools={};expected=0
    for task in TASKS:
        rows=p.load_rows(task);buckets=defaultdict(list);seen=set()
        for i,row in enumerate(rows):
            group=stratum(task,row)
            # One canonical circular prompt per 3DSR qid; report as per-prompt accuracy, not circular score.
            key=question_key(task,row,i)
            if task=='3dsrbench'and key in seen:continue
            seen.add(key);buckets[group].append(i)
        for group,indices in sorted(buckets.items()):
            rng=random.Random(seed_for(task,group,0,20261116));rng.shuffle(indices)
            # MMVP is sampled as complete adjacent question pairs.
            if task=='mmvp':
                pairs=sorted({(int(rows[i]['Index'])-1)//2 for i in indices})
                rng.shuffle(pairs)
                lookup=defaultdict(list)
                for i in indices:lookup[(int(rows[i]['Index'])-1)//2].append(i)
                indices=[i for pair in pairs for i in sorted(lookup[pair])]
            gid=task+'::'+group
            n=min(args.per_group,len(indices));chosen=indices[:n]
            pools[gid]=indices
            groups.append(dict(group_id=gid,task=task,stratum=group,available=len(indices),screen_count=n))
            plan.extend(dict(task=task,row_index=i,group_id=gid,stratum=group,phase='screen')for i in chosen)
            expected+=n
        print(task,len(rows),'strata',len(buckets),'selected',sum(g['screen_count']for g in groups if g['task']==task),flush=True)
        del rows;gc.collect()
    args.output.mkdir(parents=True,exist_ok=True)
    sources={s:sha(ROOT/s)for s in SOURCES}
    # Include every reference scorer/prompt Python source used through the shared protocol.
    for path in sorted((ROOT/'evaluation/reference').rglob('*.py')):
        sources[str(path.relative_to(ROOT))]=sha(path)
    for sub in ['third_party/SpaceCast-Bench/spacecast_eval','third_party/MindCube/src/evaluation','third_party/SSI-Bench/vlmeval/dataset/ssi_bench_assets']:
        for path in sorted((ROOT/sub).rglob('*.py')):sources[str(path.relative_to(ROOT))]=sha(path)
    manifests={}
    for path in sorted((RESOURCE/'datasets').glob('*/download_manifest.json')):manifests[str(path)]=sha(path)
    manifest=dict(protocol='paired-post-encoder-image-shuffle-v1',model='Qwen3.5-9B',max_simultaneous_gpus=4,
        created_at=time.strftime('%F %T'),tasks=TASKS,groups=groups,expected_screen_questions=expected,
        sampling_seed=20261116,shuffle_seeds=SEEDS,per_group=args.per_group,
        selection='Deterministic task-stratified random sample without outcome filtering; canonical first row per 3DSR qid; MMVP complete question pairs',
        intervention='Independently permute complete post-vision-merger feature vectors within each image; preserve feature values and each original LLM image-position slot; do not shuffle text, raw patches, image ordering, or position IDs',
        permutation_rng='SHA256(task,row_index,image_index,seed) -> CPU torch.Generator; independent of worker order',
        generation=dict(enable_thinking=False,do_sample=False,budgets=[512,2048],
                        spinbench_suffix='Give your final answer as <answer>X</answer>, with X the chosen option letter. Do not include explanations.'),
        image_max_pixels=1048576,reference_prompt_policy='Native local prompts except explicit tagged direct-answer suffix for SpinBench to prevent prose-letter ambiguity',
        scoring='Native local scorers; within-stratum per-question exact accuracy, SSI additionally pairwise, Multihop additionally Acc@50IoU. No full-benchmark leaderboard score is claimed.',
        three_d_sr_policy='One canonical prompt per qid; not circular/flip-circular benchmark score',
        excluded=dict(perceptionbench='External judge required; no local official judge score',spatialqa='External judge required; no local official judge score',vsibench='Video benchmark; this experiment targets still-image tokens',vsr='No installed scorer in the current shared protocol'),
        followup_policy='After screening, select eight highest positive-loss task strata with at least eight remaining questions, plus CV-Bench Count if absent. Use up to 96 previously unused questions per selected stratum; keep confirmation results separate from screening.',
        sources=sources,data_download_manifests=manifests,model_config_sha256=sha(RESOURCE/'models/Qwen3.5-9B/config.json'))
    write_json(args.output/'manifest.json',manifest)
    write_json(args.output/'screen_plan.json',plan)
    write_json(args.output/'sampling_pools.json',pools)
    for s in sources:
        dest=args.output/'sources'/s;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/s).read_bytes())
    print('TOTAL',expected,'questions',len(groups),'strata',flush=True)


def worker(args):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as p
    models.ROOT=p.ROOT=RESOURCE
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(3)
    manifest=json.loads((args.output/'manifest.json').read_text())
    for s,digest in manifest['sources'].items():assert sha(ROOT/s)==digest,s
    plan=json.loads((args.output/f'{args.phase}_plan.json').read_text())
    assigned=[r for r in plan if seed_for(r['task'],r['row_index'],0,0)%args.workers==args.worker]
    status_path=args.output/f'{args.phase}_worker_{args.worker}.json'
    def status(**kw):write_json(status_path,dict(pid=os.getpid(),worker=args.worker,expected=len(assigned),updated_at=time.strftime('%F %T'),**kw))
    pending=[r for r in assigned if not(args.output/'rows'/r['task']/f'{r["row_index"]:06d}.json').exists()]
    if not pending:status(status='complete',completed=len(assigned));return
    status(status='loading',completed=len(assigned)-len(pending))
    adapter=models.Qwen();adapter.model.requires_grad_(False)
    write_json(args.output/f'{args.phase}_environment_{args.worker}.json',adapter.metadata)
    completed=len(assigned)-len(pending)
    try:
        for task in TASKS:
            selected=[r for r in pending if r['task']==task]
            if not selected:continue
            rows=p.load_rows(task);native_checked=False
            for item in selected:
                i=item['row_index'];row=rows[i];started=time.monotonic()
                status(status='running',task=task,row_index=i,completed=completed)
                spec=p.sample(task,row)
                for part in spec['content']:
                    if part['type']=='image':part['max_pixels']=1048576
                if task=='spinbench':spec['content'].append(dict(type='text',text='\n'+manifest['generation']['spinbench_suffix']))
                inputs=prepare(adapter,spec);n=inputs.input_ids.shape[1]
                image_hashes=[]
                # Hash decoded supplied pixels to cluster shared-image questions in analysis.
                for part in spec['content']:
                    if part['type']=='image':
                        image=p.image(part['image']);digest=hashlib.sha256()
                        digest.update(str(image.size).encode());digest.update(image.tobytes());image_hashes.append(digest.hexdigest())
                with torch.inference_mode():
                    encoded=adapter.model.model.get_image_features(inputs.pixel_values,image_grid_thw=inputs.image_grid_thw,return_dict=True)
                original=tuple(encoded.pooler_output)
                assert len(original)==len(image_hashes)
                feed={k:v for k,v in inputs.items()if k!='pixel_values'}
                def generate(features,native=False):
                    attempts=[]
                    for budget in manifest['generation']['budgets']:
                        kwargs=dict(inputs)if native else dict(feed,mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)})
                        adapter.model.model.rope_deltas=None
                        with torch.inference_mode():
                            output=adapter.model.generate(**kwargs,max_new_tokens=budget,do_sample=False,use_cache=True)
                        ids=output[0,n:].tolist();prediction=adapter.processor.tokenizer.decode(ids,skip_special_tokens=True).strip()
                        eos=adapter.model.generation_config.eos_token_id;eos=[eos]if isinstance(eos,int)else(eos or [])
                        exhausted=len(ids)>=budget and(not ids or ids[-1]not in eos)
                        attempts.append(dict(prediction=prediction,generated_token_ids=ids,budget=budget,budget_exhausted=exhausted,ended_with_eos=bool(ids and ids[-1]in eos)))
                        del output,kwargs
                        if not exhausted:break
                    score=p.score(task,row,prediction)
                    return dict(prediction=prediction,score=score,metrics=normalized_metrics(task,score),
                                generation=dict(generated_tokens=len(ids),input_tokens=n,budget=budget,budget_exhausted=exhausted),attempts=attempts)
                full=generate(original)
                parity=None
                if not native_checked:
                    native=generate(original,native=True)
                    equal=native['attempts'][-1]['generated_token_ids']==full['attempts'][-1]['generated_token_ids']
                    assert equal,'Native raw-image and cached full-feature generation differ'
                    parity=dict(passed=equal,prediction=native['prediction'],generation=native['generation'])
                    native_checked=True
                record=dict(**item,question_id=question_key(task,row,i),image_hashes=image_hashes,
                    scene_hints=scene_hints(task,row),image_grid_thw=inputs.image_grid_thw.tolist(),
                    tokens_per_image=[len(x)for x in original],native_vs_full_feature_parity=parity,
                    prompt_text='\n'.join(x['text']for x in spec['content']if x['type']=='text'),
                    conditions={'baseline':full})
                for seed in manifest['shuffle_seeds']:
                    permuted=[];checks=[]
                    for j,features in enumerate(original):
                        gen=torch.Generator(device='cpu');gen.manual_seed(seed_for(task,i,j,seed))
                        permutation=torch.randperm(len(features),generator=gen)
                        visual=features.index_select(0,permutation.to(features.device))
                        inverse=permutation.argsort().to(features.device)
                        assert torch.equal(visual.index_select(0,inverse),features)
                        checks.append(dict(tokens=len(features),fixed_positions=int((permutation==torch.arange(len(features))).sum()),
                            permutation_sha256=hashlib.sha256(permutation.numpy().tobytes()).hexdigest(),inverse_recovers_original_exactly=True))
                        permuted.append(visual)
                    result=generate(tuple(permuted));result['permutation_checks']=checks
                    record['conditions'][f'shuffle_{seed}']=result
                    del permuted,result
                record['seconds']=time.monotonic()-started
                dest=args.output/'rows'/task/f'{i:06d}.json';write_json(dest,record)
                completed+=1;status(status='running',completed=completed,task=task,row_index=i)
                print(f'{args.phase} worker={args.worker} {completed}/{len(assigned)} {task} row={i} seconds={record["seconds"]:.2f} '+str({c:v['metrics']for c,v in record['conditions'].items()}),flush=True)
                del inputs,encoded,original,feed,record,full,spec
            del rows;gc.collect()
        status(status='complete',completed=completed)
    except Exception as exc:
        status(status='failed',completed=completed,error=repr(exc));traceback.print_exc();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['setup','worker']);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--per-group',type=int,default=32)
    parser.add_argument('--worker',type=int,default=0);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--phase',choices=['screen','confirm'],default='screen')
    a=parser.parse_args()
    if not 1<=a.workers<=4:parser.error('At most four workers/GPUs are allowed.')
    if a.mode=='setup':setup(a)
    else:worker(a)
