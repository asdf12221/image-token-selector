"""Finite, task-stratified hidden-token mean retention aligned to projector Gold-IG."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import prepare, write_json

OUT = ROOT / 'results/layer-token-mean-spinbench-20261105'
PLAN = ROOT / 'results/ig-selected-v-projection-20261103/selection_plan.jsonl'
FEATURES = ROOT / 'results/object-region-spinbench-20261103/rows'
CACHE = ROOT / 'results/visual-ig-spinbench-50steps-20261102/attributions/gold'
HISTORY = ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
LAYERS = [0, 3, 7, 11, 15, 19, 23, 27, 31]
KEEPS = [10, 25, 50, 75, 90]
SEED = 20261105
PYTHON = ROOT / '.venv-vsibench/bin/python'
SOURCES = ['scripts/run_layer_token_mean.py', 'evaluation/visual_layer_mean.py',
           'evaluation/visual_ig.py', 'evaluation/visual_value_boost.py',
           'evaluation/models.py', 'evaluation/protocols.py', 'scripts/run_visual_ig_ablation.py']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    plan = [json.loads(s) for s in PLAN.read_text().splitlines()]
    grouped = {}
    for r in plan:
        grouped.setdefault(r['task'], []).append(r['row_index'])
    ids = []
    for task, indices in sorted(grouped.items()):
        ids.extend(sorted(indices, key=lambda i: hashlib.sha256(f'{SEED}:{task}:{i}'.encode()).digest())[:2])
    ids = sorted(ids)
    manifest = dict(protocol='single-decoder-output-visual-token-mean-v1', model='Qwen3.5-9B',
        selection='Reuse frozen projector-input 50-step signed Gold-IG scores; no layerwise IG recomputation',
        layers=LAYERS, layer_numbering='zero-based decoder block output after MLP residual',
        keep_percentages=KEEPS, targets=['gold', 'random'], seed=SEED, budget=128,
        mean='FP32 average over ALL original current-layer visual hidden vectors in the SAME image; cast BF16',
        intervention='One decoder block per independent generation, full prefill only; keep selected visual hidden vectors, mean-replace others. Text unchanged at hook; no direct V/cache edits.',
        cache_semantics='Target block cache is written before output replacement. Only downstream blocks consume changed visual states; decode passes through. Last block output is a negative control.',
        sampling='Two deterministic hash-ranked rows per task, independent of labels and correctness',
        expected=len(ids), tasks=len(grouped), row_indices=ids, smoke_rows=[0, 238],
        projector_reference=True, conditions_per_row=1+(len(LAYERS)+1)*len(KEEPS)*2,
        source_sha256={p:sha(ROOT/p) for p in SOURCES}, plan_sha256=sha(PLAN),
        dataset_sha256=sha(ROOT/'datasets/SpinBench/test.jsonl'), baseline_sha256=sha(HISTORY))
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'manifest.json').exists():
        assert json.loads((OUT/'manifest.json').read_text()) == manifest
    else:
        write_json(OUT/'manifest.json', manifest)
        for p in SOURCES:
            dest=OUT/'sources'/p; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes((ROOT/p).read_bytes())
    return manifest


def summarize():
    manifest=json.loads((OUT/'manifest.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))]
    assert len({r['row_index'] for r in records}) == len(records)
    groups={}
    for r in records:
        base=bool(r['baseline']['score']['correct'])
        for c in r['conditions']:
            key=(c['stage'],c['target'],c['keep_percent'])
            g=groups.setdefault(key,dict(stage=key[0],target=key[1],keep_percent=key[2],count=0,correct=0,baseline_correct=0,gained=0,lost=0))
            correct=bool(c['score']['correct'])
            g['count']+=1;g['correct']+=correct;g['baseline_correct']+=base
            g['gained']+=correct and not base;g['lost']+=base and not correct
    for g in groups.values():
        g['accuracy']=g['correct']/g['count'];g['baseline_accuracy']=g['baseline_correct']/g['count']
        g['delta_pp']=100*(g['accuracy']-g['baseline_accuracy'])
    result=dict(updated_at=time.strftime('%F %T'),completed=len(records),expected=manifest['expected'],
        complete=len(records)==manifest['expected'],sampling=manifest['sampling'],
        baseline_accuracy=sum(bool(r['baseline']['score']['correct']) for r in records)/len(records) if records else None,
        groups=list(groups.values()))
    write_json(OUT/'summary.json',result)
    lines=['# 中间层 token 均值保留试验','',f"快照：{result['updated_at']}。完成 {len(records)}/{manifest['expected']} 题。",'',
        '沿用 projector Gold-IG 排名，每次仅替换一个 block 输出的视觉 hidden tokens。各组与同题基线配对。',
        '层编号从 0 起；projector 为原输入特征替换参照。随机组同预算、同图均值。',
        '这是每任务两题的探索性子集，不代表全量准确率；未完成时样本构成还会改变。','',
        '|位置|选区|保留比例|题数|准确率|同题基线|差值/百分点|纠错|损失|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups.values():
        lines.append(f"|{g['stage']}|{g['target']}|{g['keep_percent']}%|{g['count']}|{g['accuracy']:.2%}|{g['baseline_accuracy']:.2%}|{g['delta_pp']:+.2f}|{g['gained']}|{g['lost']}|")
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')
    return result


def worker(shard=0,num_shards=1,smoke=False):
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows,sample,score
    from evaluation.visual_ig import retain_top_tokens
    from evaluation.visual_value_boost import selected_positions
    from evaluation.visual_layer_mean import VisualLayerMean
    m=json.loads((OUT/'manifest.json').read_text())
    assert {p:sha(ROOT/p) for p in SOURCES}==m['source_sha256']
    assert sha(PLAN)==m['plan_sha256'] and sha(HISTORY)==m['baseline_sha256']
    torch.set_num_threads(4)
    progress_path=OUT/'workers'/f'{os.getpid()}.json'
    def progress(**kw):write_json(progress_path,dict(pid=os.getpid(),shard=shard,smoke=smoke,updated_at=time.strftime('%F %T'),**kw))
    progress(status='loading')
    adapter=Qwen();model=adapter.model;model.requires_grad_(False)
    write_json(OUT/'workers'/f'{os.getpid()}-model.json',adapter.metadata)
    data=load_rows('spinbench');plan=[json.loads(s) for s in PLAN.read_text().splitlines()]
    history={x['row_index']:x for x in map(json.loads,HISTORY.read_text().splitlines())}
    old_gold={}
    for keep in KEEPS:
        name='visual-ig-spinbench-keep90-20261102' if keep==90 else 'visual-ig-spinbench-50steps-20261102'
        p=ROOT/'results'/name/'experiments'/f'gold_keep_{keep:03d}'/'predictions.jsonl'
        old_gold[keep]={r['row_index']:r for r in map(json.loads,p.read_text().splitlines())}
    ids=m['smoke_rows'] if smoke else m['row_indices'][shard::num_shards]
    gates=[]
    for index in ids:
        path=OUT/('smoke' if smoke else 'rows')/f'{index:05d}.json'
        if path.exists():
            if smoke:gates.append(json.loads(path.read_text()))
            continue
        started=time.monotonic();item=plan[index]
        progress(status='running',row_index=index,phase='prepare')
        fp=FEATURES/f'{index:05d}'/'tokens.pt';assert sha(fp)==item['features_sha256']
        saved=torch.load(fp,map_location='cpu',weights_only=True)
        features=tuple(v['original_features'].to(adapter.device) for v in saved)
        inputs=prepare(adapter,sample('spinbench',data[index]));length=inputs.input_ids.shape[1]
        assert inputs.image_grid_thw.tolist()==[v['image_grid_thw'] for v in saved]
        attr_path=CACHE/f'{index:05d}.json';assert sha(attr_path)==item['gold_ig_sha256']
        attr=json.loads(attr_path.read_text());assert attr['tokens_per_image']==[len(v) for v in features]
        scores=tuple(torch.tensor(s,dtype=torch.float32) for s in attr['scores'])
        visual=torch.nonzero(inputs.input_ids[0]==model.config.image_token_id).flatten().tolist()
        assert len(visual)==sum(map(len,features)) and max(visual)<length-1
        image_positions=[];offset=0
        for f in features:
            image_positions.append(visual[offset:offset+len(f)]);offset+=len(f)
        def generate(stage=None,selected=None,changed=None):
            payload=BaseModelOutputWithPooling(pooler_output=features if changed is None else changed)
            feed={k:v for k,v in inputs.items() if k!='pixel_values'}
            feed.update(mm_encoder_outputs={'image':payload},max_new_tokens=128,do_sample=False,use_cache=True)
            model.model.rope_deltas=None
            context=VisualLayerMean(model,stage,image_positions,selected,length) if isinstance(stage,int) else contextlib.nullcontext()
            first=[]
            token_id=attr['target_token_id']
            def capture(module,args,output):
                if not first:first.append(float(output.logits[0,-1,token_id]))
            handle=model.register_forward_hook(capture)
            try:
                with torch.inference_mode(),context as intervention:
                    output=model.generate(**feed)
            finally:handle.remove()
            token_ids=output[0,length:].cpu().tolist()
            prediction=adapter.processor.tokenizer.decode(token_ids,skip_special_tokens=True).strip()
            audit=intervention.audit if isinstance(stage,int) else []
            return dict(prediction=prediction,generated_token_ids=token_ids,score=score('spinbench',data[index],prediction),
                first_gold_logit=first[0],budget_exhausted=len(token_ids)>=128,audit=audit)
        baseline=generate();assert baseline['prediction']==history[index]['prediction'],(index,'historical baseline mismatch')
        validation=[]
        if smoke:
            for layer in LAYERS:
                progress(status='running',row_index=index,phase='keep100_identity',layer=layer)
                identity=generate(layer,visual)
                assert identity['generated_token_ids']==baseline['generated_token_ids'] and identity['first_gold_logit']==baseline['first_gold_logit']
                validation.append(dict(layer=layer,keep100_exact_tokens=True,keep100_exact_first_logit=True))
            native,_=adapter.generate(sample('spinbench',data[index]),128)
            assert native==baseline['prediction']
        conditions=[]
        percents=[50] if smoke else KEEPS
        targets=['gold'] if smoke else ['gold','random']
        for target in targets:
            for keep in percents:
                selected,checks=selected_positions(inputs.input_ids,model.config.image_token_id,attr['tokens_per_image'],attr['scores'],keep,target,index,seed=SEED)
                for stage in ['projector']+LAYERS:
                    progress(status='running',row_index=index,phase='generate',stage=stage,target=target,keep_percent=keep)
                    if stage=='projector':
                        if target=='gold':changed,mean_checks=retain_top_tokens(features,scores,keep)
                        else:
                            selected_set=set(selected)
                            ranks=tuple(torch.tensor([1. if p in selected_set else 0. for p in ps]) for ps in image_positions)
                            changed,mean_checks=retain_top_tokens(features,ranks,keep)
                        result=generate(changed=changed);del changed
                        if target=='gold':assert result['prediction']==old_gold[keep][index]['prediction'],(index,keep,'projector reference mismatch')
                    else:
                        result=generate(stage,selected)
                        if stage==31:
                            assert result['generated_token_ids']==baseline['generated_token_ids'] and result['first_gold_logit']==baseline['first_gold_logit'],'Last block negative control changed output'
                    conditions.append(dict(stage=stage,target=target,keep_percent=keep,selection=checks,**result))
        record=dict(row_index=index,task=item['task'],gold=item['gold'],baseline=baseline,conditions=conditions,
            identity_validation=validation,seconds=time.monotonic()-started)
        write_json(path,record)
        if smoke:gates.append(record)
        print(f'row={index} task={item["task"]} seconds={record["seconds"]:.1f} complete',flush=True)
    if smoke:
        write_json(OUT/'smoke_validation.json',dict(passed=True,rows=ids,completed_at=time.strftime('%F %T'),
            checks='Native/historical baseline, projector Gold50 reproduction, all nine keep100 identity, same-image means and selected/text exact preservation, last-block negative control',
            results=[dict(row_index=r['row_index'],baseline=r['baseline']['score']['correct'],gold50={str(c['stage']):c['score']['correct'] for c in r['conditions']}) for r in gates]))
    progress(status='complete')


def controller(logs):
    m=json.loads((OUT/'manifest.json').read_text());logs.mkdir(parents=True,exist_ok=True);(logs/'.active').touch()
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[];pending=list(range(4));gate_started=False
    def state(status):
        write_json(OUT/'run_status.json',dict(status=status,updated_at=time.strftime('%F %T'),controller_pid=os.getpid(),
            completed=len(list((OUT/'rows').glob('*.json'))),expected=m['expected'],pending_shards=pending,
            jobs=[dict(info,exit_code=p.poll()) for p,info in jobs],logs=str(logs)))
    def start(gpu,smoke=False,shard=0):
        name='smoke' if smoke else f'shard{shard}'
        log=logs/f'{name}-gpu{gpu}.log'
        cmd=[str(PYTHON),str(Path(__file__).resolve()),'worker','--shard',str(shard),'--num-shards','4']
        if smoke:cmd.append('--smoke')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',TMPDIR=str(logs),PYTORCH_ALLOC_CONF='expandable_segments:True')
        with log.open('a') as f:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append((p,dict(pid=p.pid,gpu=gpu,smoke=smoke,shard=shard,log=str(log))))
    def stop(sig,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    last_summary=0
    try:
        while True:
            if any(p.poll() is not None and p.returncode!=0 for p,_ in jobs):
                state('failed');raise RuntimeError('worker failed; see logs')
            passed=(OUT/'smoke_validation.json').exists() and json.loads((OUT/'smoke_validation.json').read_text())['passed']
            info=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            busy={d['gpu'] for p,d in jobs if p.poll() is None}
            idle=[int(v[0]) for line in info.splitlines() if len(v:=line.split(','))==3 and int(v[0]) in [4,5,6,7] and int(v[1])<512 and int(v[2])<5 and int(v[0]) not in busy]
            if not passed and not gate_started and idle:
                start(idle[0],smoke=True);gate_started=True
            if passed:
                for gpu in idle:
                    if pending:start(gpu,shard=pending.pop(0))
            state('pilot' if passed else 'smoke')
            if time.monotonic()-last_summary>60:
                summarize();last_summary=time.monotonic()
            if passed and not pending and all(p.poll() is not None for p,_ in jobs):
                result=summarize();assert result['complete'];state('complete');break
            time.sleep(5)
    except KeyboardInterrupt:
        state('stopped_by_user')
    except BaseException:
        state('failed');raise
    finally:
        for p,_ in jobs:
            if p.poll() is None:p.terminate()
        for p,_ in jobs:
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        (logs/'.active').unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['setup','launch','controller','worker','summarize'])
    p.add_argument('--logs',type=Path);p.add_argument('--shard',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.action=='setup':print(json.dumps(setup(),ensure_ascii=False))
    elif a.action=='summarize':print(json.dumps(summarize(),ensure_ascii=False))
    elif a.action=='worker':worker(a.shard,a.num_shards,a.smoke)
    elif a.action=='controller':controller(a.logs)
    else:
        import tempfile
        setup();logs=Path(tempfile.mkdtemp(prefix='codex-icml2027-layer-token-mean-',dir='/tmp'));(logs/'.active').touch()
        with (logs/'controller.log').open('a') as f:
            proc=subprocess.Popen([str(PYTHON),str(Path(__file__).resolve()),'controller','--logs',str(logs)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        launch=dict(controller_pid=proc.pid,logs=str(logs),launched_at=time.strftime('%F %T'))
        write_json(OUT/'launch.json',launch);print(json.dumps(launch))


if __name__=='__main__':main()
