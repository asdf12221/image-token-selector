"""V2: per-image grounding, absence-aware fallback and retried token interventions."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.visual_regions_v2 import (PROTOCOL,CONDITIONS,sha256,write_json,grounded_objects,
    region_token_map,mean_fill,random_indices,ranked_indices)

BASELINE = ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
IG_CACHE = ROOT/'results/visual-ig-spinbench-50steps-20261102/attributions'
SOURCE_FILES = [Path(__file__),ROOT/'evaluation/visual_regions_v2.py',ROOT/'evaluation/visual_regions.py',ROOT/'evaluation/models.py',
                ROOT/'evaluation/protocols.py',ROOT/'scripts/run_visual_ig_ablation.py']


def prepare_campaign(output, indices, max_reviews):
    """Export a label-free selection input file and immutable provenance."""
    from evaluation.protocols import load_rows
    rows=load_rows('spinbench')
    assert indices and len(set(indices))==len(indices) and all(0<=i<len(rows) for i in indices)
    output.mkdir(parents=True,exist_ok=True)
    public=[dict(row_index=i,question=rows[i]['problem'],
                 images=[str(ROOT/'datasets/SpinBench'/p) for p in rows[i]['images']]) for i in indices]
    encoded=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in public)
    manifest=dict(protocol=PROTOCOL,model='Qwen3.5-9B',indices=indices,count=len(indices),
        max_reviews=max_reviews,conditions=list(CONDITIONS),seed=20261103,
        budget=128,do_sample=False,enable_thinking=False,dtype='bfloat16',
        selection_budget=dict(extract_locate=768,review=768,absence=384,technical_attempts=3,retry_max_budget=1536),
        label_policy='selection functions receive only question and images; gold IG loaded after selection is frozen',
        fallback='visually confirmed absence uses original full inference; exhausted technical failures use full inference and are reported separately',
        confirmed_selection_reuse='previous v1 confirmed selections may be imported with SHA256 provenance; all v2 predictions freshly generated',
        warm_start_sha256=sha256(output/'warm_start.json') if (output/'warm_start.json').exists() else None,
        mapping='positive-area box intersection with original-image inverse-resized merged grid',
        baseline=str(BASELINE),baseline_sha256=sha256(BASELINE),
        dataset_sha256=sha256(ROOT/'datasets/SpinBench/test.jsonl'),
        selection_inputs_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in SOURCE_FILES},
        ig_config_sha256={t:sha256(IG_CACHE/t/'config.json') for t in ['model','gold']})
    with (output/'manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest_path=output/'manifest.json'
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text())==manifest,'Campaign provenance changed'
            assert (output/'selection_inputs.jsonl').read_text()==encoded
        else:
            (output/'selection_inputs.jsonl').write_text(encoded)
            sources=output/'sources';sources.mkdir(exist_ok=True)
            for source in SOURCE_FILES:
                (sources/source.name).write_bytes(source.read_bytes())
            write_json(manifest_path,manifest)
    return public


def load_adapter(device,threads):
    import torch
    from transformers import AutoProcessor,Qwen3_5ForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    from evaluation.models import Qwen
    torch.set_num_threads(threads)
    adapter=Qwen.__new__(Qwen)
    adapter.torch=torch
    adapter.process_vision_info=process_vision_info
    adapter.processor=AutoProcessor.from_pretrained(str(ROOT/'models/Qwen3.5-9B'),local_files_only=True)
    adapter.model=Qwen3_5ForConditionalGeneration.from_pretrained(
        str(ROOT/'models/Qwen3.5-9B'),dtype=torch.bfloat16,device_map=device,
        attn_implementation='sdpa',local_files_only=True).eval()
    adapter.device=adapter.model.get_input_embeddings().weight.device
    return adapter


def draw_map(path,audit,output):
    from PIL import Image,ImageDraw
    im=Image.open(path).convert('RGB')
    scale=600/max(im.size)
    im=im.resize((round(im.width*scale),round(im.height*scale)))
    draw=ImageDraw.Draw(im)
    for i,box in zip(audit['kept_indices'],audit.get('token_boxes_xyxy',[])):
        b=[v*scale for v in box]
        draw.rectangle(b,outline='lime',width=1)
        draw.text((b[0]+2,b[1]+2),str(i),fill='lime')
    for obj in audit.get('objects',[]):
        b=[v*scale for v in obj['box_xyxy']]
        draw.rectangle(b,outline='red',width=2)
        draw.text((b[0],max(0,b[1]-12)),obj['name'],fill='red')
    im.save(output)


def evaluate_row(adapter,public,selection,folder,baseline):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.protocols import sample,score,load_rows
    from scripts.run_visual_ig_ablation import prepare
    index=public['row_index']
    # Construct generation input from public fields. Answer labels are accessed
    # only below, for scoring, after immutable selection.json was committed.
    row=dict(problem=public['question'],images=public['images'])
    spec=sample('spinbench',row)
    inputs=prepare(adapter,spec)
    with torch.inference_mode():
        output=adapter.model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
        features=tuple(x.detach() for x in output.pooler_output)
    assert len(features)==len(public['images'])
    merge=int(adapter.model.config.vision_config.spatial_merge_size)
    assert merge==adapter.processor.image_processor.merge_size
    positions=(inputs.input_ids[0]==adapter.model.config.image_token_id).nonzero().flatten()
    assert len(positions)==sum(len(x) for x in features)
    confirmed=selection['status']=='confirmed'
    mappings=[];offset=0
    for j,(path,x,grid) in enumerate(zip(public['images'],features,inputs.image_grid_thw.tolist())):
        if confirmed:
            image_selection=selection['images'][j]
            assert image_selection['sha256']==sha256(path)
            audit=region_token_map(grid,merge,image_selection['original_size'],image_selection['objects'])
        else:
            audit=dict(tokens=len(x),retained=len(x),kept_indices=list(range(len(x))),objects=[],
                       image_grid_thw=grid,fallback=True)
        assert audit['tokens']==len(x)
        audit.update(image_index=j,input_positions=positions[offset:offset+len(x)].tolist())
        audit['kept_input_positions']=[audit['input_positions'][i] for i in audit['kept_indices']]
        for obj in audit['objects']:
            obj['input_positions']=[audit['input_positions'][i] for i in obj['token_indices']]
        mappings.append(audit)
        draw_map(path,audit,folder/f'image_{j:02d}_token_map.png')
        offset+=len(x)
    write_json(folder/'mapping.json',dict(row_index=index,confirmed=confirmed,images=mappings))
    # Read existing IG only after selection is frozen; exactly match the object's
    # per-image token budget. Gold remains a clearly labeled oracle control.
    ig={}
    for target in ['model','gold']:
        path=IG_CACHE/target/f'{index:05d}.json'
        cached=json.loads(path.read_text())
        assert cached['row_index']==index and cached['steps']==50
        assert cached['target_mode']==target
        assert cached['tokens_per_image']==[len(x) for x in features]
        assert len(cached['scores'])==len(features)
        ig[target]=cached
    artifacts=[]
    for x,mapping in zip(features,mappings):
        kept=torch.tensor(mapping['kept_indices'],device=x.device,dtype=torch.long)
        artifacts.append(dict(original_features=x.cpu(),kept_features=x[kept].cpu(),
            kept_indices=kept.cpu(),mean=x.float().mean(0).to(x.dtype).cpu(),
            input_positions=torch.tensor(mapping['input_positions']),
            kept_input_positions=torch.tensor(mapping['kept_input_positions']),
            image_grid_thw=mapping['image_grid_thw']))
    artifact=folder/'tokens.pt'
    tmp=folder/f'.tokens.{os.getpid()}.tmp';torch.save(artifacts,tmp);tmp.replace(artifact)
    original_get=adapter.model.model.get_image_features
    records=[]
    label=load_rows('spinbench')[index]
    existing_path=folder/'partial_predictions.json'
    if existing_path.exists():
        records=json.loads(existing_path.read_text())
    done={r['condition'] for r in records}
    assert len(done)==len(records)
    for condition in CONDITIONS:
        if condition in done:
            continue
        changed=[];checks=[]
        for j,(x,mapping) in enumerate(zip(features,mappings)):
            n,k=len(x),mapping['retained']
            if condition=='full' or not confirmed:
                ids=list(range(n))
            elif condition=='region':
                ids=mapping['kept_indices']
            elif condition=='random_matched':
                ids=random_indices(n,k,index,j)
            else:
                target=condition.split('_')[0]
                assert len(ig[target]['scores'][j])==n
                ids=ranked_indices(ig[target]['scores'][j],k)
            z,mean,check=mean_fill(x,ids)
            changed.append(z);checks.append(check)
        # Exact full masks can safely share the already generated full output,
        # avoiding redundant generation for failed localizations.
        identical_to_full=all(c['retained']==c['tokens'] for c in checks)
        if condition!='full' and identical_to_full:
            full=next(r for r in records if r['condition']=='full')
            prediction,generation=full['prediction'],full['generation']
            seconds=0;reused=True
        else:
            calls=[0]
            def replaced(pixel_values,image_grid_thw=None,**kwargs):
                assert image_grid_thw.tolist()==inputs.image_grid_thw.tolist()
                calls[0]+=1
                return BaseModelOutputWithPooling(pooler_output=tuple(changed))
            adapter.model.model.get_image_features=replaced
            write_json(folder/'progress.json',dict(phase='evaluation',condition=condition))
            started=time.monotonic()
            try:
                prediction,generation=adapter.generate(spec,128)
            finally:
                adapter.model.model.get_image_features=original_get
            assert calls[0]==1
            seconds=time.monotonic()-started;reused=False
        record=dict(condition=condition,prediction=prediction,generation=generation,
            score=score('spinbench',label,prediction),checks=checks,seconds=seconds,
            reused_identical_full_output=reused,label_informed_control=condition=='gold_ig_matched')
        records.append(record);write_json(existing_path,records)
        print(f'row={index} condition={condition} prediction={prediction[:80]!r} correct={record["score"]["correct"]}',flush=True)
    assert {r['condition'] for r in records}==set(CONDITIONS)
    result=dict(row_index=index,localization_status=selection['status'],
        fallback_kind=selection['status'] if selection['status']!='confirmed' else None,
        selection_sha256=sha256(folder/'selection.json'),mapping_sha256=sha256(folder/'mapping.json'),
        tokens_sha256=sha256(artifact),ig_sha256={t:sha256(IG_CACHE/t/f'{index:05d}.json') for t in ig},
        historical_baseline=baseline[index],predictions=records,
        visual_tokens=sum(len(x) for x in features),retained_tokens=sum(m['retained'] for m in mappings))
    write_json(folder/'result.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--indices',type=int,nargs='+')
    p.add_argument('--device',choices=['cpu','cuda:0'],default='cuda:0')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-reviews',type=int,default=3)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    assert 1<=args.max_reviews<=10
    os.environ.update(TOKENIZERS_PARALLELISM='false',SHUFFLE_LLM_INPUT_TOKENS='0',
                      SHUFFLE_IMAGE_PATCH_TOKENS='0',HF_HUB_OFFLINE='1')
    indices=args.indices or list(range(2739))
    public=prepare_campaign(args.output,indices,args.max_reviews)
    if args.prepare_only:
        print(f'Prepared {len(public)} label-free inputs at {args.output}',flush=True);return
    worker=args.output/'workers'/f'{os.getpid()}.json'
    def progress(**kwargs):
        write_json(worker,dict(pid=os.getpid(),device=args.device,updated_at=time.strftime('%F %T'),**kwargs))
    if all((args.output/'rows'/f'{r["row_index"]:05d}'/'result.json').exists() for r in public):
        progress(status='complete');return
    progress(status='loading')
    adapter=load_adapter(args.device,args.threads)
    import torch,transformers
    write_json(args.output/'workers'/f'{os.getpid()}_environment.json',dict(
        torch=torch.__version__,transformers=transformers.__version__,device=str(adapter.device),
        dtype='bfloat16',threads=args.threads,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    baseline={r['row_index']:r for r in map(json.loads,BASELINE.read_text().splitlines())}
    for item in public:
        index=item['row_index'];folder=args.output/'rows'/f'{index:05d}';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'row.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (folder/'result.json').exists():
                continue
            progress(status='running',row_index=index,phase='selection')
            selection_path=folder/'selection.json'
            if selection_path.exists():
                selection=json.loads(selection_path.read_text())
                expected=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()
                assert selection['public_sample_sha256']==expected
            else:
                selection=grounded_objects(adapter,item,folder,args.max_reviews,
                    lambda phase:progress(status='running',row_index=index,phase=phase))
            progress(status='running',row_index=index,phase='evaluation',localization_status=selection['status'])
            evaluate_row(adapter,item,selection,folder,baseline)
            progress(status='running',row_index=index,phase='row_complete')
    progress(status='worker_finished')


if __name__=='__main__':
    main()
