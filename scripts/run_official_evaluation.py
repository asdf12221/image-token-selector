"""Resumable reference-protocol inference, with explicit failure and coverage."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.protocols import TASKS,BUDGETS,PROTOCOL_VERSION,load_rows,sample,score,aggregate


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str)+'\n'); tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['cambrians','qwen3_5'],required=True)
    p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--indices',help='Comma-separated indices, for protocol validation only')
    p.add_argument('--summarize',action='store_true')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=load_rows(args.task)
    indices=list(range(len(rows)))
    if args.indices: indices=[int(x) for x in args.indices.split(',')]
    if args.limit: indices=indices[:args.limit]
    path=args.output/'predictions.jsonl'
    existing=[]
    if path.exists():
        # A crash can leave an incomplete final line; repair only that line.
        with path.open('rb+') as f:
            offset=0
            for line in f:
                try: existing.append(json.loads(line))
                except json.JSONDecodeError:
                    if f.read(): raise RuntimeError('Corrupt non-final checkpoint line')
                    f.truncate(offset); break
                offset=f.tell()
    done={x['row_index'] for x in existing}
    if len(done)!=len(existing): raise RuntimeError('Duplicate predictions in checkpoint')
    digest=hashlib.sha256()
    sources=list((ROOT/'evaluation').rglob('*.py'))+[Path(__file__).resolve()]
    for src in sorted(sources):
        digest.update(str(src.relative_to(ROOT)).encode()); digest.update(src.read_bytes())
    config={'protocol':PROTOCOL_VERSION,'protocol_source_sha256':digest.hexdigest(),
            'reference_manifest_sha256':hashlib.sha256((ROOT/'evaluation/source_manifest.json').read_bytes()).hexdigest(),
            'task':args.task,'model':args.model,'budget':BUDGETS[args.task],
            'expected':len(rows),'indices_count':len(indices),'indices_sha256':hashlib.sha256(json.dumps(indices).encode()).hexdigest(),'sampled':len(indices)!=len(rows),
            'enable_thinking':False if args.model=='qwen3_5' else None}
    config_path=args.output/'config.json'
    if config_path.exists():
        old=json.loads(config_path.read_text())
        for key in ['protocol','protocol_source_sha256','reference_manifest_sha256','task','model','budget','indices_count','indices_sha256']:
            if old.get(key)!=config.get(key): raise RuntimeError(f'Checkpoint configuration mismatch: {key}')
    else: atomic_json(config_path,config)
    def summarize(records):
        complete=len(records)==len(rows) and len(indices)==len(rows)
        result={**config,'completed':len(records),'complete':complete,
                'budget_exhausted_count':sum(x['generation'].get('budget_exhausted',False) for x in records),
                'status':('predictions_complete_judge_pending' if args.task in ['perceptionbench','spatialqa'] else 'complete') if complete else 'partial'}
        if complete:
            result['metrics']=aggregate(args.task,records)
            if args.task in ['perceptionbench','spatialqa']:
                from evaluation.judge_exports import export_judge_inputs
                export_judge_inputs(args.task,rows,records,args.output)
        atomic_json(args.output/'summary.json',result)
        return result
    if args.summarize:
        print(json.dumps(summarize(existing),indent=2,default=str)); return
    pending=[i for i in indices if i not in done]
    if not pending:
        print(json.dumps(summarize(existing),indent=2,default=str)); return
    import torch
    torch.set_num_threads(4)
    from evaluation.models import Cambrian,Qwen
    records=existing
    try:
        adapter=Cambrian() if args.model=='cambrians' else Qwen()
        atomic_json(args.output/'model_config.json',adapter.metadata)
        with path.open('a',buffering=1) as f:
            for index in pending:
                start=time.monotonic(); row=rows[index]
                spec=sample(args.task,row)
                prediction,info=adapter.generate(spec,BUDGETS[args.task])
                metric=score(args.task,row,prediction)
                if args.task=='spacecast':
                    attempts=[{'prediction':prediction,**info}]
                    for retry in range(2):
                        if metric['parsed'] is not None: break
                        time.sleep(2*(2**retry))
                        prediction,info=adapter.generate(spec,BUDGETS[args.task])
                        metric=score(args.task,row,prediction)
                        attempts.append({'prediction':prediction,**info})
                    info['attempts']=attempts
                    info['invalid_direct_response']=metric['parsed'] is None
                record={'row_index':index,'id':str(row.get('id',row.get('index',index))),
                        'prediction':prediction,'score':metric,'generation':info,'seconds':time.monotonic()-start}
                f.write(json.dumps(record,ensure_ascii=False,default=lambda x:x.item())+'\n')
                f.flush(); os.fsync(f.fileno()); records.append(record)
                atomic_json(args.output/'progress.json',{'completed':len(records),'expected':len(rows),
                            'last_row':index,'updated_at':time.strftime('%F %T'),'status':'running'})
                print(f'[{len(records)}/{len(rows)}] row={index} tokens={info["generated_tokens"]} {record["seconds"]:.2f}s {prediction[:200]!r}',flush=True)
                del spec,metric
        print(json.dumps(summarize(records),indent=2,default=str),flush=True)
    except torch.OutOfMemoryError as exc:
        atomic_json(args.output/'progress.json',{'completed':len(records),'expected':len(rows),
                    'status':'oom','next_row':index if 'index' in locals() else None,'error':str(exc),
                    'updated_at':time.strftime('%F %T'),'visible_gpus':os.getenv('CUDA_VISIBLE_DEVICES')})
        traceback.print_exc(); sys.exit(42)
    except Exception as exc:
        atomic_json(args.output/'progress.json',{'completed':len(records),'expected':len(rows),
                    'status':'failed','error_type':type(exc).__name__,'error':str(exc),
                    'updated_at':time.strftime('%F %T')})
        traceback.print_exc(); sys.exit(1)


if __name__=='__main__': main()
