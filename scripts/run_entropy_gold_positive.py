"""Independent single-GPU Entropy-IG top50 or Gold-IG positive-only campaigns."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import option_letters, prepare, write_json
from evaluation.entropy_ig_retention import retained_indices, matched_random_indices

RESOURCE_ROOT = Path('/home/jingyue/icml2027')
PYTHON = RESOURCE_ROOT / '.venv-vsibench/bin/python'
DATASET = RESOURCE_ROOT / 'datasets/SpinBench/test.jsonl'
FEATURES = ROOT / 'results/object-region-spinbench-20261103/rows'
OLD_PLAN = ROOT / 'results/ig-gold-wrong-confidence-20261103/selection_plan.jsonl'
CACHE = ROOT / 'results/visual-ig-spinbench-50steps-20261102/attributions/gold'
BASE = ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
OLD_GOLD = ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/gold_keep_050/predictions.jsonl'
OLD_MODEL = ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/model_keep_050/predictions.jsonl'
SMOKE = (0, 20, 238, 2619)
SOURCES = ('scripts/run_entropy_gold_positive.py', 'evaluation/entropy_ig_retention.py',
           'evaluation/visual_ig.py', 'scripts/run_visual_ig_ablation.py',
           'evaluation/models.py', 'evaluation/protocols.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def setup(args):
    rows, old_plan = jsonl(DATASET), jsonl(OLD_PLAN)
    assert len(rows) == len(old_plan) == 2739
    plan = []
    counts = Counter()
    retained = total = 0
    for index, (row, item) in enumerate(zip(rows, old_plan)):
        assert item['row_index'] == index
        letters = option_letters(row['problem'])
        entry = dict(row_index=index, task=row['metadata']['task_type'], option_letters=letters,
            tokens_per_image=item['tokens_per_image'], features_sha256=item['features_sha256'])
        counts[len(letters)] += 1
        if args.experiment == 'gold-positive':
            path = CACHE/f'{index:05d}.json'
            assert sha(path) == item['gold_ig_sha256']
            attr = json.loads(path.read_text())
            assert attr['row_index'] == index and attr['steps'] == 50
            assert attr['target_option'] == row['answer'].strip()
            assert attr['tokens_per_image'] == entry['tokens_per_image']
            entry['gold_ig_sha256'] = item['gold_ig_sha256']
            entry['positive_counts'] = [sum(x > 0 for x in values) for values in attr['scores']]
            retained += sum(entry['positive_counts'])
        total += sum(entry['tokens_per_image'])
        plan.append(entry)
    encoded = ''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in plan).encode()
    inputs = (DATASET, OLD_PLAN, BASE, OLD_GOLD, OLD_MODEL,
              RESOURCE_ROOT/'models/Qwen3.5-9B/config.json')
    manifest = dict(protocol='entropy-gold-positive-retention-v1', experiment=args.experiment,
        expected=2739, gpu=args.gpu, steps=50, budget=128, seed=20261115,
        model='Qwen3.5-9B', dtype='BF16 model; FP32 entropy, interpolation, IG accumulation',
        objective='candidate-letter entropy; natural log, temperature 1' if args.experiment == 'entropy-top50' else 'cached gold-letter next-token logit IG',
        label_policy='No labels used for entropy objective or its mask; labels only in downstream scoring' if args.experiment == 'entropy-top50' else 'Gold labels determine positive-IG mask and matched random counts: oracle analysis',
        retention='per-image signed entropy IG descending top floor(N/2)' if args.experiment == 'entropy-top50' else 'per-image Gold-IG strictly positive; zero and negative mean-filled',
        replacement='same-image ORIGINAL all-token mean, FP32 reduced then BF16; no V boost; no deletion',
        decoding='original prompt, non-thinking, greedy, max_new_tokens=128',
        conditions=['main', 'matched_random'], candidate_counts=dict(counts),
        sources={name: sha(ROOT/name) for name in SOURCES},
        inputs={str(p): sha(p) for p in inputs}, plan_sha256=hashlib.sha256(encoded).hexdigest(),
        total_visual_tokens=total, cached_positive_tokens=retained if args.experiment == 'gold-positive' else None)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(manifest)), 'Manifest mismatch'
        assert (args.output/'plan.jsonl').read_bytes() == encoded
    else:
        (args.output/'plan.jsonl').write_bytes(encoded)
        write_json(path, manifest)
        for name in SOURCES:
            dest = args.output/'sources'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT/name).read_bytes())
    return manifest


def verify_manifest(output):
    manifest = json.loads((output/'manifest.json').read_text())
    for name, digest in manifest['sources'].items():
        assert sha(ROOT/name) == digest, name
    for path, digest in manifest['inputs'].items():
        assert sha(Path(path)) == digest, path
    assert sha(output/'plan.jsonl') == manifest['plan_sha256']
    return manifest


def summarize(output, final=False):
    import evaluation.protocols as protocols
    protocols.ROOT = RESOURCE_ROOT
    manifest = verify_manifest(output)
    dataset, plan = protocols.load_rows('spinbench'), jsonl(output/'plan.jsonl')
    history = {r['row_index']: r for r in jsonl(BASE)}
    old_gold = {r['row_index']: r for r in jsonl(OLD_GOLD)}
    old_model = {r['row_index']: r for r in jsonl(OLD_MODEL)}
    records = [json.loads(p.read_text()) for p in sorted((output/'rows').glob('*.json'))]
    indices = [r['row_index'] for r in records]
    assert len(indices) == len(set(indices)) and all(0 <= i < 2739 for i in indices)
    if final:
        assert indices == list(range(2739)), 'Incomplete coverage'
    for r in records:
        index = r['row_index']
        assert r['features_sha256'] == plan[index]['features_sha256']
        if manifest['experiment'] == 'gold-positive':
            assert r['attribution_sha256'] == plan[index]['gold_ig_sha256']
            assert [a['retained'] for a in r['conditions']['main']['retention']] == plan[index]['positive_counts']
        else:
            assert r['attribution_sha256'] == sha(output/'attributions'/f'{index:05d}.json')
        for name, c in r['conditions'].items():
            assert c['score'] == protocols.score('spinbench', dataset[index], c['prediction'])
            assert len(c['retention']) == len(plan[index]['tokens_per_image'])
            for image, (a, n) in enumerate(zip(c['retention'], plan[index]['tokens_per_image'])):
                assert a['tokens'] == n and a['retained_unchanged'] and a['others_equal_original_mean']
                assert a['retained'] == len(a['kept_indices']) == len(set(a['kept_indices']))
                assert all(0 <= i < n for i in a['kept_indices'])
                k = n//2 if manifest['experiment'] == 'entropy-top50' else plan[index]['positive_counts'][image]
                assert a['retained'] == k
                if name == 'matched_random':
                    assert a['kept_indices'] == matched_random_indices(n, k, index, image)
    n = len(records)
    groups = []
    for name in manifest['conditions']:
        if not n:
            break
        correct = sum(r['conditions'][name]['score']['correct'] for r in records)
        kept = sum(a['retained'] for r in records for a in r['conditions'][name]['retention'])
        total = sum(a['tokens'] for r in records for a in r['conditions'][name]['retention'])
        groups.append(dict(condition=name, count=n, correct=correct, accuracy=correct/n,
            versus_baseline_delta_pp=100*(correct-sum(history[i]['score']['correct'] for i in indices))/n,
            versus_gold50_delta_pp=100*(correct-sum(old_gold[i]['score']['correct'] for i in indices))/n,
            gained=sum(r['conditions'][name]['score']['correct'] and not history[r['row_index']]['score']['correct'] for r in records),
            lost=sum(history[r['row_index']]['score']['correct'] and not r['conditions'][name]['score']['correct'] for r in records),
            kept_tokens=kept, total_tokens=total, actual_retained_fraction=kept/total,
            budget_exhausted=sum(r['conditions'][name]['generation']['budget_exhausted'] for r in records),
            mean_candidate_entropy=sum(r['conditions'][name]['measure']['entropy'] for r in records)/n,
            mean_normalized_entropy=sum(r['conditions'][name]['measure']['normalized_entropy'] for r in records)/n,
            candidate_accuracy=sum(r['conditions'][name]['measure']['candidate_correct'] for r in records)/n,
            mean_gold_probability=sum(r['conditions'][name]['measure']['gold_probability'] for r in records)/n))
    report = dict(updated_at=time.strftime('%F %T'), experiment=manifest['experiment'], complete=n == 2739,
        completed=n, expected=2739, groups=groups,
        historical_same_rows={name: sum(data[i]['score']['correct'] for i in indices) for name, data in
            [('baseline', history), ('gold50', old_gold), ('model50', old_model)]},
        label_policy=manifest['label_policy'])
    write_json(output/'summary.json', report)
    lines = [f'# {manifest["experiment"]}', '', f'完成 {n}/2739 题。'+('全量结果。' if report['complete'] else '部分结果存在任务顺序偏差，不能作为全量结论。'), '',
        manifest['label_policy'], '', '| 条件 | 正确数 | 准确率 | 相对完整视觉 / pp | 实际保留率 |', '|---|---:|---:|---:|---:|']
    for g in groups:
        lines.append(f'| {g["condition"]} | {g["correct"]} | {100*g["accuracy"]:.2f}% | {g["versus_baseline_delta_pp"]:+.2f} | {100*g["actual_retained_fraction"]:.2f}% |')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    return report


def worker(args):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.entropy_ig_retention import candidate_entropy, retain_indices
    from evaluation.visual_ig import integrated_gradients, checkpoint_decoder_for_attribution, activation_offload, retain_top_tokens
    models.ROOT = protocols.ROOT = RESOURCE_ROOT
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(4)
    manifest = verify_manifest(args.output)
    plan, rows = jsonl(args.output/'plan.jsonl'), protocols.load_rows('spinbench')
    history = {r['row_index']: r for r in jsonl(BASE)}
    old_gold = {r['row_index']: r for r in jsonl(OLD_GOLD)}
    def progress(**kwargs):
        write_json(args.output/'progress.json', dict(pid=os.getpid(), experiment=args.experiment,
            updated_at=time.strftime('%F %T'), completed=len(list((args.output/'rows').glob('*.json'))), expected=2739, **kwargs))
    progress(status='loading')
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    if args.experiment == 'entropy-top50':
        checkpoint_decoder_for_attribution(model)
    write_json(args.output/'model_environment.json', adapter.metadata)
    for item in plan:
        ids = [adapter.processor.tokenizer.encode(c, add_special_tokens=False) for c in item['option_letters']]
        assert len(ids) >= 2 and all(len(x) == 1 for x in ids) and len({x[0] for x in ids}) == len(ids)

    def run(index, validate=False):
        dest = args.output/'rows'/f'{index:05d}.json'
        if dest.exists():
            record = json.loads(dest.read_text())
            if validate:
                assert record['validation'] and record['validation']['passed']
            return record
        started = time.monotonic()
        progress(status='running', phase='prepare', row_index=index, integration_step=0)
        item, row = plan[index], rows[index]
        fp = FEATURES/f'{index:05d}/tokens.pt'
        assert sha(fp) == item['features_sha256']
        saved = torch.load(fp, map_location='cpu', weights_only=True)
        features = tuple(x['original_features'].to(adapter.device) for x in saved)
        assert [len(x) for x in features] == item['tokens_per_image']
        inputs = prepare(adapter, protocols.sample('spinbench', row))
        assert inputs.image_grid_thw.tolist() == [x['image_grid_thw'] for x in saved]
        prompt_len = inputs.input_ids.shape[1]
        letters = option_letters(row['problem'])
        assert letters == item['option_letters']
        ids = [adapter.processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in letters]
        feed = {k: v for k, v in inputs.items() if k != 'pixel_values'}
        with torch.no_grad():
            position_ids, _ = model.model.get_rope_index(input_ids=inputs.input_ids,
                mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=inputs.image_grid_thw,
                attention_mask=inputs.attention_mask)
        attr_feed = dict(feed, position_ids=position_ids)
        def option_logits(points):
            payload = BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
            logits = model(**attr_feed, mm_encoder_outputs={'image': payload}, use_cache=False,
                logits_to_keep=1, return_dict=True).logits[0, -1].float()
            return logits[ids]
        def entropy_objective(points):
            return candidate_entropy(option_logits(points))
        if args.experiment == 'entropy-top50':
            attr_path = args.output/'attributions'/f'{index:05d}.json'
            if attr_path.exists():
                attr = json.loads(attr_path.read_text())
                assert attr['features_sha256'] == item['features_sha256'] and attr['option_letters'] == letters
            else:
                def step(k, total, value):
                    progress(status='running', phase='integrating', row_index=index, integration_step=k,
                        total_steps=total, candidate_entropy=value)
                    if k == 1 or k % 10 == 0:
                        print(f'IG row={index} step={k}/{total} entropy={value:.7f}', flush=True)
                with activation_offload():
                    scores, diagnostics = integrated_gradients(features, entropy_objective, 50, step)
                attr = dict(diagnostics, row_index=index, target_mode='candidate_entropy', option_letters=letters,
                    option_token_ids=ids, features_sha256=item['features_sha256'], tokens_per_image=[len(x) for x in features],
                    scores=[x.cpu().tolist() for x in scores])
                write_json(attr_path, attr)
        else:
            attr_path = CACHE/f'{index:05d}.json'
            assert sha(attr_path) == item['gold_ig_sha256']
            attr = json.loads(attr_path.read_text())
            assert attr['target_option'] == row['answer'].strip()
        assert attr['row_index'] == index and attr['steps'] == 50 and attr['tokens_per_image'] == item['tokens_per_image']
        chosen = [retained_indices(values, args.experiment) for values in attr['scores']]
        if args.experiment == 'gold-positive':
            assert [len(x) for x in chosen] == item['positive_counts']
        changed, retention = retain_indices(features, chosen)
        random_chosen = [matched_random_indices(len(x), len(c), index, j) for j, (x, c) in enumerate(zip(features, chosen))]
        random_features, random_retention = retain_indices(features, random_chosen)

        def generate(visual, native=False):
            kwargs = dict(inputs) if native else dict(feed, mm_encoder_outputs={'image': BaseModelOutputWithPooling(pooler_output=visual)})
            model.model.rope_deltas = None
            with torch.inference_mode():
                output = model.generate(**kwargs, max_new_tokens=128, do_sample=False, use_cache=True)
            tokens = output[0, prompt_len:].cpu().tolist()
            prediction = adapter.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            return dict(prediction=prediction, generated_token_ids=tokens,
                generation=dict(generated_tokens=len(tokens), budget_exhausted=len(tokens) >= 128, input_tokens=prompt_len),
                score=protocols.score('spinbench', row, prediction))

        def measure(visual):
            with torch.no_grad():
                logits = option_logits(visual)
                log_p = logits.log_softmax(-1)
                p = log_p.exp()
                entropy = float(-(p*log_p).sum())
            gold = row['answer'].strip()
            return dict(option_letters=letters, option_logits=logits.cpu().tolist(), option_probabilities=p.cpu().tolist(),
                entropy=entropy, normalized_entropy=entropy/math.log(len(letters)),
                max_probability=float(p.max()), gold_probability=float(p[letters.index(gold)]),
                candidate_prediction=letters[int(logits.argmax())], candidate_correct=letters[int(logits.argmax())] == gold)

        validation = None
        if validate:
            progress(status='smoke', phase='identity', row_index=index)
            native, cached = generate(features, native=True), generate(features)
            assert native['generated_token_ids'] == cached['generated_token_ids'], 'Native/cached identity failed'
            assert cached['prediction'] == history[index]['prediction'], 'Historical baseline changed'
            if args.experiment == 'gold-positive':
                prior_features, _ = retain_top_tokens(features, [torch.tensor(x) for x in attr['scores']], 50)
                prior = generate(prior_features)
                assert prior['prediction'] == old_gold[index]['prediction'], 'Historical Gold-IG 50% changed'
            validation = dict(passed=True, native_cached_tokens_exact=True, historical_baseline_prediction_exact=True,
                gold50_historical_prediction_exact=args.experiment == 'gold-positive')
            write_json(args.output/'smoke'/f'{index:05d}.json', validation)
        progress(status='running', phase='generating', row_index=index, integration_step=50)
        conditions = {}
        for name, visual, audit in [('main', changed, retention), ('matched_random', random_features, random_retention)]:
            result = generate(visual)
            result.update(retention=audit, measure=measure(visual))
            conditions[name] = result
        record = dict(row_index=index, task=item['task'], features_sha256=item['features_sha256'],
            attribution_sha256=sha(attr_path), validation=validation, conditions=conditions,
            original_measure=measure(features), seconds=time.monotonic()-started)
        write_json(dest, record)
        progress(status='running', phase='row_complete', row_index=index, integration_step=50)
        print(f'row={index} experiment={args.experiment} main={conditions["main"]["score"]["correct"]} random={conditions["matched_random"]["score"]["correct"]} seconds={record["seconds"]:.2f}', flush=True)
        return record

    for index in SMOKE:
        run(index, True)
    write_json(args.output/'smoke_validation.json', dict(passed=True, indices=SMOKE, experiment=args.experiment))
    progress(status='running', phase='full')
    for index in range(2739):
        run(index)
    progress(status='complete', phase='complete')


def controller(args):
    setup(args)
    lock = (args.output/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    process = None
    def status(value):
        write_json(args.output/'status.json', dict(status=value, updated_at=time.strftime('%F %T'),
            experiment=args.experiment, gpu=args.gpu, controller_pid=os.getpid(),
            worker_pid=process.pid if process else None, worker_exit_code=process.poll() if process else None,
            completed=len(list((args.output/'rows').glob('*.json'))), expected=2739))
    def stop(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        status('waiting_for_gpu')
        while True:
            memory, utilization = subprocess.check_output(['nvidia-smi', f'--id={args.gpu}',
                '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
            if int(memory) < 512 and int(utilization) < 5:
                break
            status('waiting_for_gpu')
            time.sleep(10)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True')
        cmd = [str(PYTHON), str(Path(__file__).resolve()), '--mode', 'worker', '--experiment', args.experiment,
            '--gpu', str(args.gpu), '--output', str(args.output)]
        with (args.output/'worker.log').open('a') as stream:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        last_summary = time.monotonic()
        while process.poll() is None:
            status('full' if (args.output/'smoke_validation.json').exists() else 'smoke')
            if time.monotonic()-last_summary >= 120:
                summarize(args.output)
                last_summary = time.monotonic()
            time.sleep(10)
        if process.returncode:
            raise RuntimeError(f'Worker failed with exit {process.returncode}; see worker.log')
        status('validating')
        summarize(args.output, final=True)
        status('complete')
    except BaseException:
        status('stopped_by_user' if sys.exc_info()[0] is SystemExit else 'failed')
        raise
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def launch(args):
    setup(args)
    path = args.output/'status.json'
    if path.exists():
        prior = json.loads(path.read_text())
        pid = prior.get('controller_pid')
        proc_cmd = Path(f'/proc/{pid}/cmdline') if pid else None
        if proc_cmd and proc_cmd.exists() and str(args.output).encode() in proc_cmd.read_bytes():
            print(json.dumps(dict(already_running=True, **prior)))
            return
        if prior['status'] == 'complete':
            print(json.dumps(prior))
            return
    cmd = [str(PYTHON), str(Path(__file__).resolve()), '--mode', 'controller', '--experiment', args.experiment,
        '--gpu', str(args.gpu), '--output', str(args.output)]
    with (args.output/'controller.log').open('a') as stream:
        process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, PYTHONUNBUFFERED='1'))
    print(json.dumps(dict(controller_pid=process.pid, output=str(args.output), experiment=args.experiment, gpu=args.gpu)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=['entropy-top50', 'gold-positive'], required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['setup', 'launch', 'controller', 'worker', 'summarize'], default='launch')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.mode == 'setup':
        print(json.dumps(setup(args)))
    elif args.mode == 'summarize':
        print(json.dumps(summarize(args.output), ensure_ascii=False))
    elif args.mode == 'worker':
        worker(args)
    elif args.mode == 'controller':
        controller(args)
    else:
        launch(args)
