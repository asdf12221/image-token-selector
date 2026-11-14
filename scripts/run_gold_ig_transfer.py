"""Cross-benchmark Gold-IG oracle intervention; frozen SpinBench method and ratios."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import prepare, write_json

OUTPUT = ROOT / 'results/gold-ig-transfer-20261105'
TASKS = ['mmvp', 'embspatial', 'blink']
KEEPS = [10, 25, 50, 75, 90]
SEED = 20261105
PYTHON = ROOT / '.venv-vsibench/bin/python'


def feature_override(changed, calls):
    # GenerationMixin inspects these explicit names to pre-encode and remove
    # raw pixels before forward; a generic *args wrapper breaks that contract.
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    def replaced(pixel_values, image_grid_thw=None, **kwargs):
        calls[0] += 1
        return BaseModelOutputWithPooling(pooler_output=changed)
    return replaced


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sources():
    paths = [Path(__file__), ROOT/'scripts/run_visual_ig_ablation.py',
             ROOT/'evaluation/visual_ig.py', ROOT/'evaluation/models.py',
             ROOT/'evaluation/protocols.py']
    for task in TASKS:
        paths.extend((ROOT/'evaluation/reference/lmms'/task).glob('*'))
    return {str(p.relative_to(ROOT)): digest(p) for p in paths if p.is_file()}


def choices_and_gold(task, row):
    from evaluation.protocols import module
    if task == 'mmvp':
        options = row['Options']
        n = len(module(task)._parse_options(options)) if isinstance(options, str) else len(options)
        gold = module(task).mmvp_doc_to_target(row)
    elif task == 'embspatial':
        n = len(row['answer_options'])
        gold = chr(65 + int(row['answer']))
    elif task == 'blink':
        n = len(row['choices'])
        gold = row['answer'].strip('()')
    else:
        raise ValueError(task)
    letters = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'[:n])
    assert 2 <= n <= 26 and gold in letters, (task, gold, n)
    return letters, gold


def setup():
    from evaluation.protocols import BUDGETS, load_rows, sample, score, aggregate
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B', local_files_only=True)
    counts, audit = {}, {}
    data_paths = [ROOT/'datasets/MMVP/evaluation.jsonl', ROOT/'datasets/MMVP/download_manifest.json',
                  ROOT/'datasets/EmbSpatial-Bench/embspatial_bench.json',
                  ROOT/'datasets/EmbSpatial-Bench/download_manifest.json', ROOT/'datasets/BLINK/download_manifest.json']
    data_paths += sorted((ROOT/'datasets/BLINK').rglob('val-*.parquet'))
    # MMVP labels reference external files, so hash the actual image bytes too.
    data_paths += sorted((ROOT/'datasets/MMVP/MMVP Images').glob('*'))
    for task in TASKS:
        rows = load_rows(task)
        counts[task] = len(rows)
        target_counts = {}
        for row in rows:
            letters, gold = choices_and_gold(task, row)
            assert all(len(tokenizer.encode(x, add_special_tokens=False)) == 1 for x in letters)
            target_counts[gold] = target_counts.get(gold, 0) + 1
            result = score(task, row, gold)
            assert next(iter(result.values()))['is_correct']
        spec = sample(task, rows[0])
        assert any(x['type'] == 'image' for x in spec['content'])
        audit[task] = dict(count=len(rows), gold_counts=target_counts, budget=BUDGETS[task],
                           first_prompt=[x['text'] for x in spec['content'] if x['type']=='text'])
        del rows
    config = dict(protocol='gold-ig-transfer-v1', model='Qwen3.5-9B', tasks=TASKS,
        counts=counts, keep_percentages=KEEPS, steps=50, random_seed=SEED,
        ranking='signed IG descending, stable ties, floor(N*p/100) independently per image',
        replacement='original per-image FP32 mean cast to BF16; original vectors at retained positions',
        ig_path='50 right-endpoint samples from same-image mean to original features',
        target='single literal gold option next-token logit, oracle label-informed intervention',
        controls='fresh native baseline; nested seeded random retention at all five ratios',
        budgets={t:BUDGETS[t] for t in TASKS}, thinking=False, do_sample=False,
        source_sha256=sources(), data_sha256={str(p.relative_to(ROOT)):digest(p) for p in data_paths},
        automatic_gpu_release=True, gpus=[4,5,6,7])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    p = OUTPUT/'manifest.json'
    if p.exists():
        assert json.loads(p.read_text()) == config, 'Cannot mix changed sources or data with a previous run'
    else:
        write_json(p, config)
    for name in config['source_sha256']:
        dest = OUTPUT/'sources'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT/name).read_bytes())
    write_json(OUTPUT/'setup_audit.json', dict(passed=True, tasks=audit))
    print(json.dumps(dict(output=str(OUTPUT), counts=counts, keep_percentages=KEEPS), ensure_ascii=False))


def worker(task, start, end, smoke=False):
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import BUDGETS, load_rows, sample, score
    from evaluation.visual_ig import activation_offload, checkpoint_decoder_for_attribution, integrated_gradients, retain_top_tokens
    manifest = json.loads((OUTPUT/'manifest.json').read_text())
    assert sources() == manifest['source_sha256'], 'Source changed since setup'
    torch.set_num_threads(4)
    adapter = Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    label = f'{task}-{start:05d}-{end:05d}' + ('-smoke' if smoke else '')
    progress_path = OUTPUT/'workers'/f'{label}.json'
    write_json(OUTPUT/'workers'/f'{label}-model.json', adapter.metadata)
    rows = load_rows(task)
    assert len(rows) == manifest['counts'][task]
    completed = 0
    state = dict(task=task, start=start, end=end, pid=os.getpid(), status='running')

    def progress(**kw):
        state.update(kw, completed=completed, updated_at=time.strftime('%F %T'))
        write_json(progress_path, state)

    progress(phase='ready')
    for index in range(start, end):
        row_path = OUTPUT/'rows'/task/f'{index:05d}.json'
        if row_path.exists():
            completed += 1
            continue
        started = time.monotonic()
        progress(row_index=index, phase='preparing', integration_step=0)
        row = rows[index]
        spec = sample(task, row)
        letters, gold = choices_and_gold(task, row)
        token_id = adapter.processor.tokenizer.encode(gold, add_special_tokens=False)
        assert len(token_id) == 1
        token_id = token_id[0]
        # Native fresh baseline before attribution touches any model state.
        progress(row_index=index, phase='native_baseline')
        baseline, baseline_info = adapter.generate(spec, BUDGETS[task])
        inputs = prepare(adapter, spec)
        with torch.no_grad():
            encoded = model.model.get_image_features(inputs.pixel_values, inputs.image_grid_thw, return_dict=True)
            features = tuple(x.detach() for x in encoded.pooler_output)
            del encoded
        original_get = model.model.get_image_features

        def generate_features(changed):
            calls = [0]
            model.model.get_image_features = feature_override(changed, calls)
            try:
                result = adapter.generate(spec, BUDGETS[task])
            finally:
                model.model.get_image_features = original_get
            assert calls[0] == 1, calls
            return result

        identity = None
        if smoke:
            progress(phase='keep100_identity')
            unchanged, identity_checks = retain_top_tokens(features, tuple(torch.zeros(len(x)) for x in features), 100)
            assert all(torch.equal(x,y) for x,y in zip(features, unchanged))
            cached_prediction, cached_info = generate_features(unchanged)
            assert baseline == cached_prediction, (task, index, baseline, cached_prediction)
            identity = dict(native_equals_cached_keep100=True, prediction=baseline, checks=identity_checks)
            del unchanged
        feed = {k:v for k,v in inputs.items() if k != 'pixel_values'}
        with torch.no_grad():
            feed['position_ids'], _ = model.model.get_rope_index(input_ids=inputs.input_ids,
                mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=inputs.image_grid_thw,
                attention_mask=inputs.attention_mask)

        def evaluate(points):
            payload = BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
            output = model.model(**feed, mm_encoder_outputs={'image':payload}, use_cache=False, return_dict=True)
            bias = model.lm_head.bias
            return torch.nn.functional.linear(output.last_hidden_state[:,-1:,:],
                model.lm_head.weight[token_id:token_id+1],
                bias[token_id:token_id+1] if bias is not None else None).float().reshape(())

        cache_path = OUTPUT/'attributions'/task/f'{index:05d}.json'
        if cache_path.exists():
            attribution = json.loads(cache_path.read_text())
            assert attribution['target_option'] == gold and attribution['tokens_per_image'] == [len(x) for x in features]
            importance = tuple(torch.tensor(x, dtype=torch.float32) for x in attribution['scores'])
            diagnostics = attribution['diagnostics']
        else:
            progress(phase='attribution')
            with activation_offload():
                importance, diagnostics = integrated_gradients(features, evaluate, 50,
                    lambda k,n,v: progress(phase='attribution', integration_step=k, target_logit=v))
            write_json(cache_path, dict(task=task, row_index=index, target_option=gold, target_token_id=token_id,
                tokens_per_image=[len(x) for x in features], diagnostics=diagnostics,
                scores=[x.cpu().tolist() for x in importance]))
        # One random permutation per image; its prefixes are shared across retention ratios.
        random_scores = []
        for j, x in enumerate(features):
            generator = torch.Generator().manual_seed(SEED + index * 1009 + j * 10000019 + TASKS.index(task)*1000000007)
            order = torch.randperm(len(x), generator=generator)
            ranks = torch.empty(len(x)); ranks[order] = torch.arange(len(x), dtype=torch.float32)
            random_scores.append(-ranks)
        records = [dict(method='baseline', keep_percent=100, prediction=baseline,
                        generation=baseline_info, score=score(task,row,baseline))]
        for method, scores in [('gold_ig',importance), ('random',tuple(random_scores))]:
            for keep in KEEPS:
                progress(phase='generating', method=method, keep_percent=keep)
                with torch.no_grad():
                    changed, checks = retain_top_tokens(features, scores, keep)
                prediction, info = generate_features(changed)
                records.append(dict(method=method, keep_percent=keep, prediction=prediction,
                    generation=info, score=score(task,row,prediction), checks=checks))
                del changed
        write_json(row_path, dict(task=task, row_index=index, target_option=gold, target_token_id=token_id,
            candidates=letters, tokens_per_image=[len(x) for x in features], ig_diagnostics=diagnostics,
            attribution_sha256=digest(cache_path), results=records, identity=identity,
            seconds=time.monotonic()-started))
        completed += 1
        progress(phase='row_complete')
        print(f'{task} row={index} seconds={time.monotonic()-started:.1f} baseline={baseline!r}', flush=True)
        del inputs, feed, features, importance, random_scores, records
        torch.cuda.empty_cache()
    progress(status='complete', phase='complete')


def summarize():
    from evaluation.protocols import aggregate
    manifest = json.loads((OUTPUT/'manifest.json').read_text())
    report = dict(updated_at=time.strftime('%F %T'), tasks={})
    for task in TASKS:
        rows = [json.loads(p.read_text()) for p in sorted((OUTPUT/'rows'/task).glob('*.json'))]
        ids = [r['row_index'] for r in rows]
        assert len(set(ids)) == len(ids) and all(0<=i<manifest['counts'][task] for i in ids)
        complete = ids == list(range(manifest['counts'][task]))
        groups = {}
        for method, keep in [('baseline',100)]+[(m,k) for m in ['gold_ig','random'] for k in KEEPS]:
            records = [next(x for x in r['results'] if x['method']==method and x['keep_percent']==keep) for r in rows]
            assert len(records) == len(rows)
            if records:
                groups[f'{method}_{keep}'] = aggregate(task, records)
        report['tasks'][task] = dict(completed=len(rows), expected=manifest['counts'][task],
            complete=complete, metrics=groups, metrics_status='final' if complete else 'partial_not_final')
    write_json(OUTPUT/'summary.json', report)
    return report


def controller(logs):
    lock = (OUTPUT/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((OUTPUT/'manifest.json').read_text())
    assert sources() == manifest['source_sha256']
    gpus = manifest['gpus']
    running, history = {}, []
    smoke_done = (OUTPUT/'smoke_passed.json').exists()
    # Paired MMVP plus representative single/multi-image samples before the full run.
    pending = [(t,0,2,True) for t in TASKS] if not smoke_done else []
    full_jobs = [(t,s,min(s+128,manifest['counts'][t]),False)
                 for s in range(0,max(manifest['counts'].values()),128)
                 for t in TASKS if s < manifest['counts'][t]]
    if smoke_done:
        pending = full_jobs
    failed = False

    def stop(sig, frame):
        for proc, info in running.values():
            proc.terminate()
        for proc, info in running.values():
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        write_json(OUTPUT/'run_status.json', dict(status='stopped', controller_pid=os.getpid()))
        (logs/'.active').unlink(missing_ok=True)
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while pending or running or not smoke_done:
        for gpu, (proc,info) in list(running.items()):
            code = proc.poll()
            if code is None: continue
            history.append(dict(info, exit_code=code))
            del running[gpu]
            if code != 0: failed = True
        if failed:
            # Finish existing finite workers, but do not start any new expensive work.
            pending = []
            if not running: break
        if not smoke_done and not pending and not running and not failed:
            write_json(OUTPUT/'smoke_passed.json', dict(passed=True, samples_per_task=2,
                native_vs_cached_keep100=True, mean_replacement_assertions=True, timestamp=time.strftime('%F %T')))
            smoke_done = True
            pending = full_jobs
        gpu_info = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        idle = {int(parts[0]) for line in gpu_info.splitlines()
                if len(parts := line.split(',')) == 3 and int(parts[1]) < 512 and int(parts[2]) < 5}
        for gpu in gpus:
            if gpu in running or gpu not in idle or not pending: continue
            task,start,end,smoke = pending.pop(0)
            if all((OUTPUT/'rows'/task/f'{i:05d}.json').exists() for i in range(start,end)): continue
            label=f'{task}-{start:05d}-{end:05d}' + ('-smoke' if smoke else '')
            logfile=logs/f'{label}.log'
            cmd=[str(PYTHON),str(Path(__file__).resolve()),'worker','--task',task,'--start',str(start),'--end',str(end)]
            if smoke: cmd.append('--smoke')
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                     OMP_NUM_THREADS='4', PYTORCH_ALLOC_CONF='expandable_segments:True', TMPDIR=str(logs))
            with logfile.open('a') as f:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
            running[gpu]=(proc,dict(gpu=gpu,task=task,start=start,end=end,smoke=smoke,pid=proc.pid,log=str(logfile)))
        write_json(OUTPUT/'run_status.json', dict(status='draining_after_failure' if failed else ('running' if smoke_done else 'smoke'),
            updated_at=time.strftime('%F %T'),controller_pid=os.getpid(), pending_jobs=len(pending),
            completed_rows={t:len(list((OUTPUT/'rows'/t).glob('*.json'))) for t in TASKS},
            running=[info for proc,info in running.values()], history=history, logs=str(logs)))
        if pending or running: time.sleep(10)
    report=summarize()
    complete=all(t['complete'] for t in report['tasks'].values())
    write_json(OUTPUT/'run_status.json',dict(status='complete' if complete and not failed else 'failed',
        updated_at=time.strftime('%F %T'),controller_pid=os.getpid(),history=history,logs=str(logs),automatic_gpu_release=True))
    (logs/'.active').unlink(missing_ok=True)
    if failed or not complete: raise SystemExit(1)


def launch():
    # Fixed launcher, narrow GPU pool; no changes to other processes or jobs.
    assert json.loads((OUTPUT/'setup_audit.json').read_text())['passed']
    assert sources() == json.loads((OUTPUT/'manifest.json').read_text())['source_sha256']
    if (OUTPUT/'launch.json').exists():
        previous=json.loads((OUTPUT/'launch.json').read_text())
        try: os.kill(previous['controller_pid'],0)
        except ProcessLookupError: pass
        else:
            print(json.dumps(dict(already_running=True,**previous))); return
    subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],check=True)
    logs=Path(tempfile.mkdtemp(prefix='codex-icml2027-gold-ig-transfer-',dir='/tmp'))
    (logs/'.active').touch()
    cmd=[str(PYTHON),str(Path(__file__).resolve()),'controller','--logs',str(logs)]
    with (logs/'controller.log').open('a') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,PYTHONUNBUFFERED='1'),
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(controller_pid=proc.pid, logs=str(logs), gpus=[4,5,6,7],automatic_gpu_release=True)
    write_json(OUTPUT/'launch.json',record)
    print(json.dumps(record))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['setup','worker','controller','launch','summarize'])
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--logs',type=Path)
    args=p.parse_args()
    if args.mode=='setup': setup()
    elif args.mode=='worker':
        try:
            worker(args.task,args.start,args.end,args.smoke)
        except Exception as error:
            label=f'{args.task}-{args.start:05d}-{args.end:05d}' + ('-smoke' if args.smoke else '')
            path=OUTPUT/'workers'/f'{label}.json'
            state=json.loads(path.read_text()) if path.exists() else {}
            state.update(status='failed',error=repr(error),updated_at=time.strftime('%F %T'))
            write_json(path,state)
            raise
    elif args.mode=='controller': controller(args.logs)
    elif args.mode=='launch': launch()
    else: print(json.dumps(summarize(),ensure_ascii=False))
