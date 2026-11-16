"""Gold-IG 50% mean retention followed by selected visual V projection x2."""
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

RESOURCE_ROOT = Path('/home/jingyue/icml2027')
PYTHON = RESOURCE_ROOT / '.venv-vsibench/bin/python'
CACHE = ROOT / 'results/visual-ig-spinbench-50steps-20261102/attributions/gold'
FEATURES = ROOT / 'results/object-region-spinbench-20261103/rows'
PLAN = ROOT / 'results/ig-gold-wrong-confidence-20261103/selection_plan.jsonl'
BASE = ROOT / 'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl'
GOLD = ROOT / 'results/visual-ig-spinbench-50steps-20261102/experiments/gold_keep_050/predictions.jsonl'
V_ONLY = ROOT / 'results/ig-selected-v-projection-20261103/rows'
SMOKE = (0, 20, 238, 2619)
LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
SOURCES = ('scripts/run_gold_ig_v_projection_combo.py', 'evaluation/visual_ig.py',
           'evaluation/visual_value_boost.py', 'evaluation/visual_value_projection.py',
           'evaluation/models.py', 'evaluation/protocols.py', 'scripts/run_visual_ig_ablation.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def setup(output):
    manifest = dict(protocol='gold-ig50-mean-plus-selected-v2-v1', expected=2739,
        model='Qwen3.5-9B', resource_root=str(RESOURCE_ROOT), keep_percent=50,
        ig_steps=50, target='gold', factor=2.0, layers=LAYERS, budget=128,
        intervention='Retain per-image signed Gold-IG top 50%; mean-fill all other visual positions; scale retained positions v_proj output x2 in full-attention prefill only',
        conditions=['gold_ig50', 'gold_ig50_v2'], gpus=[4, 5],
        warning='Gold labels select the visual mask: oracle analysis.',
        sources={name: sha(ROOT / name) for name in SOURCES},
        inputs={str(p): sha(p) for p in (PLAN, BASE, GOLD,
            RESOURCE_ROOT / 'datasets/SpinBench/test.jsonl', RESOURCE_ROOT / 'models/Qwen3.5-9B/config.json')})
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'manifest.json'
    if path.exists():
        assert json.loads(path.read_text()) == manifest, 'Manifest changed; use a new output directory'
    else:
        write_json(path, manifest)
        for name in SOURCES:
            dest = output / 'sources' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((ROOT / name).read_bytes())
    return manifest


def summarize(output, final=False):
    import evaluation.protocols as protocols
    protocols.ROOT = RESOURCE_ROOT
    dataset = protocols.load_rows('spinbench')
    manifest = json.loads((output / 'manifest.json').read_text())
    for name, digest in manifest['sources'].items():
        assert sha(ROOT / name) == digest, name
    for path, digest in manifest['inputs'].items():
        assert sha(Path(path)) == digest, path
    base = {r['row_index']: r for r in read_jsonl(BASE)}
    gold = {r['row_index']: r for r in read_jsonl(GOLD)}
    records = [json.loads(p.read_text()) for p in sorted((output / 'rows').glob('*.json'))]
    indices = [r['row_index'] for r in records]
    assert len(indices) == len(set(indices))
    if final:
        assert sorted(indices) == list(range(manifest['expected']))
    n = len(records)
    groups = []
    if n:
        for condition in manifest['conditions']:
            correct = gained = lost = versus_gold_gained = versus_gold_lost = 0
            for r in records:
                index = r['row_index']
                c = r['conditions'][condition]
                assert c['score'] == protocols.score('spinbench', dataset[index], c['prediction'])
                assert r['conditions']['gold_ig50']['prediction'] == gold[index]['prediction']
                assert r['conditions']['gold_ig50']['score'] == gold[index]['score']
                assert all(x['retained_unchanged'] and x['others_equal_original_mean'] for x in r['retention'])
                if condition.endswith('_v2'):
                    assert [x['layer'] for x in c['projection_audit']] == LAYERS
                    assert all(x['selected'] == sum(y['retained'] for y in r['retention'])
                        and x['selected_values_exact'] and x['unselected_values_unchanged']
                        for x in c['projection_audit'])
                b, g, current = base[index]['score']['correct'], gold[index]['score']['correct'], c['score']['correct']
                correct += current
                gained += current and not b
                lost += b and not current
                versus_gold_gained += current and not g
                versus_gold_lost += g and not current
            groups.append(dict(condition=condition, count=n, correct=correct, accuracy=correct/n,
                versus_baseline_delta_pp=100*(correct-sum(base[i]['score']['correct'] for i in indices))/n,
                versus_gold_ig50_delta_pp=100*(correct-sum(gold[i]['score']['correct'] for i in indices))/n,
                gained_vs_baseline=gained, lost_vs_baseline=lost,
                gained_vs_gold_ig50=versus_gold_gained, lost_vs_gold_ig50=versus_gold_lost))
    result = dict(updated_at=time.strftime('%F %T'), complete=n == 2739, completed=n,
        expected=2739, baseline_correct=sum(base[i]['score']['correct'] for i in indices),
        historical_v2_only_correct=sum(json.loads((V_ONLY/f'{i:05d}/gold_050.json').read_text())['score']['correct'] for i in indices),
        groups=groups, warning=manifest['warning'])
    write_json(output / 'summary.json', result)
    lines = ['# Gold-IG 50% 与 V 投影 ×2 组合实验', '',
        f'完成 {n}/2739 题。' + ('全量结果。' if result['complete'] else '部分结果存在任务顺序偏差，不作全量结论。'), '',
        'Qwen3.5-9B；原始 SpinBench 提示词；BF16 / SDPA；非思考、贪心解码，最多 128 token。',
        '复用原始 50 步 signed Gold-IG 排名；逐图保留前 50%，其余填该图原始特征均值。',
        '组合条件在 8 层 full attention 的 prefill 中将保留位置 V 投影输出乘以 2。Gold 使用标签，为 oracle 分析。', '',
        '| 条件 | 正确数 | 准确率 | 相对完整视觉 / pp | 相对 Gold-IG 50% / pp |',
        '|---|---:|---:|---:|---:|']
    if n:
        lines += [f'| 完整视觉（历史同题） | {result["baseline_correct"]} | {100*result["baseline_correct"]/n:.2f}% | — | — |',
            f'| 单独 V ×2（历史同题） | {result["historical_v2_only_correct"]} | {100*result["historical_v2_only_correct"]/n:.2f}% | — | — |']
    for g in groups:
        lines.append(f'| {g["condition"]} | {g["correct"]} | {100*g["accuracy"]:.2f}% | {g["versus_baseline_delta_pp"]:+.2f} | {g["versus_gold_ig50_delta_pp"]:+.2f} |')
    (output / 'comparison.md').write_text('\n'.join(lines)+'\n')
    return result


def worker(args):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.visual_ig import retain_top_tokens
    from evaluation.visual_value_boost import selected_positions
    from evaluation.visual_value_projection import VisualValueProjection
    models.ROOT = protocols.ROOT = RESOURCE_ROOT
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(4)
    manifest = json.loads((args.output/'manifest.json').read_text())
    for name, digest in manifest['sources'].items():
        assert sha(ROOT/name) == digest
    plan = read_jsonl(PLAN)
    history = {r['row_index']: r for r in read_jsonl(BASE)}
    gold_history = {r['row_index']: r for r in read_jsonl(GOLD)}
    rows = protocols.load_rows('spinbench')
    assert len(rows) == len(plan) == 2739
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    assert [i for i, kind in enumerate(model.config.text_config.layer_types) if kind == 'full_attention'] == LAYERS
    write_json(args.output/'workers'/f'{os.getpid()}_environment.json', adapter.metadata)

    def run(index, validate=False):
        dest = args.output/'rows'/f'{index:05d}.json'
        if dest.exists():
            return json.loads(dest.read_text())
        start = time.monotonic()
        item = plan[index]
        assert item['row_index'] == index
        fp, ap = FEATURES/f'{index:05d}/tokens.pt', CACHE/f'{index:05d}.json'
        assert sha(fp) == item['features_sha256']
        assert sha(ap) == item['gold_ig_sha256']
        saved = torch.load(fp, map_location='cpu', weights_only=True)
        features = tuple(x['original_features'].to(adapter.device) for x in saved)
        attr = json.loads(ap.read_text())
        assert attr['steps'] == 50 and attr['target_option'] == item['gold']
        assert attr['tokens_per_image'] == item['tokens_per_image'] == [len(x) for x in features]
        inputs = prepare(adapter, protocols.sample('spinbench', rows[index]))
        assert inputs.image_grid_thw.tolist() == [x['image_grid_thw'] for x in saved]
        prompt_length = inputs.input_ids.shape[1]
        positions, checks = selected_positions(inputs.input_ids, model.config.image_token_id,
            item['tokens_per_image'], attr['scores'], 50, 'gold', index)
        retained, retention = retain_top_tokens(features, [torch.tensor(x) for x in attr['scores']], 50)
        assert all(a['selected_indices'] == b['kept_indices'] for a, b in zip(checks, retention))

        def generate(visual, factor=None, native=False):
            kwargs = dict(inputs) if native else {k: v for k, v in inputs.items() if k != 'pixel_values'}
            if not native:
                kwargs['mm_encoder_outputs'] = {'image': BaseModelOutputWithPooling(pooler_output=visual)}
            kwargs.update(max_new_tokens=128, do_sample=False, use_cache=True)
            model.model.rope_deltas = None
            ctx = VisualValueProjection(model, positions, prompt_length, factor) if factor is not None else contextlib.nullcontext()
            with torch.inference_mode(), ctx as intervention:
                output = model.generate(**kwargs)
            tokens = output[0, prompt_length:].cpu().tolist()
            text = adapter.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            return dict(prediction=text, generated_token_ids=tokens,
                score=protocols.score('spinbench', rows[index], text),
                generation=dict(generated_tokens=len(tokens), budget_exhausted=len(tokens) >= 128),
                projection_audit=intervention.audit if factor is not None else [])

        gold_result = generate(retained)
        assert gold_result['prediction'] == gold_history[index]['prediction'], f'Gold-only historical mismatch row {index}'
        assert gold_result['score'] == gold_history[index]['score']
        validation = None
        if validate:
            native = generate(features, native=True)
            cached = generate(features)
            identity = generate(retained, 1.0)
            v_only = generate(features, 2.0)
            v_old = json.loads((V_ONLY/f'{index:05d}/gold_050.json').read_text())
            assert native['generated_token_ids'] == cached['generated_token_ids'], 'Native/cached identity failed'
            assert native['prediction'] == history[index]['prediction'], 'Full baseline changed'
            assert identity['generated_token_ids'] == gold_result['generated_token_ids'], 'Factor-one identity failed'
            assert v_only['generated_token_ids'] == v_old['generated_token_ids'], 'V-only historical mismatch'
            validation = dict(native_cached_tokens_exact=True, original_baseline_prediction_exact=True,
                gold_factor1_tokens_exact=True, v2_only_historical_tokens_exact=True,
                gold_only_historical_prediction_exact=True)
            write_json(args.output/'smoke'/f'{index:05d}.json', validation)
        combo = generate(retained, 2.0)
        record = dict(row_index=index, task=item['task'], gold=item['gold'],
            features_sha256=item['features_sha256'], gold_ig_sha256=item['gold_ig_sha256'],
            selection=checks, retention=retention, validation=validation,
            conditions=dict(gold_ig50=gold_result, gold_ig50_v2=combo), seconds=time.monotonic()-start)
        write_json(dest, record)
        write_json(args.output/'workers'/f'{os.getpid()}.json', dict(status='running', row_index=index, shard=args.shard, updated_at=time.strftime('%F %T')))
        print(f'row={index} gold={gold_result["score"]["correct"]} combo={combo["score"]["correct"]} seconds={record["seconds"]:.2f}', flush=True)
        return record

    if args.validate:
        for index in SMOKE:
            run(index, True)
        write_json(args.output/'smoke_validation.json', dict(passed=True, indices=SMOKE))
    for index in range(args.shard, len(rows), 2):
        run(index)
    write_json(args.output/'workers'/f'{os.getpid()}.json', dict(status='complete', shard=args.shard))


def controller(args):
    setup(args.output)
    lock = (args.output/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = []
    pending = [0, 1]
    logs = args.output/'logs'
    logs.mkdir(exist_ok=True)
    def status(value):
        write_json(args.output/'status.json', dict(status=value, updated_at=time.strftime('%F %T'),
            controller_pid=os.getpid(), completed=len(list((args.output/'rows').glob('*.json'))), expected=2739,
            jobs=[dict(info, exit_code=proc.poll()) for proc, info in jobs]))
    def stop(signum, frame):
        status('stopped_by_user')
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    last_summary = time.monotonic()
    try:
        while pending or any(proc.poll() is None for proc, _ in jobs):
            if any(proc.poll() not in (None, 0) for proc, _ in jobs):
                raise RuntimeError('Worker failed; see logs')
            gate = args.output/'smoke_validation.json'
            passed = gate.exists() and json.loads(gate.read_text())['passed']
            if pending and (not jobs or passed):
                shard = pending[0]
                gpu = (4, 5)[shard]
                memory, utilization = subprocess.check_output(['nvidia-smi', f'--id={gpu}',
                    '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
                if int(memory) < 512 and int(utilization) < 5:
                    pending.pop(0)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                        OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True')
                    cmd = [str(PYTHON), str(Path(__file__).resolve()), '--mode', 'worker', '--output', str(args.output), '--shard', str(shard)]
                    if shard == 0:
                        cmd.append('--validate')
                    logfile = logs/f'gpu{gpu}_shard{shard}.log'
                    with logfile.open('a') as stream:
                        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    jobs.append((proc, dict(pid=proc.pid, gpu=gpu, shard=shard, log=str(logfile))))
            status('full' if passed else 'smoke' if jobs else 'waiting_for_gpu')
            if time.monotonic()-last_summary >= 120:
                summarize(args.output)
                last_summary = time.monotonic()
            if pending or any(proc.poll() is None for proc, _ in jobs):
                time.sleep(10)
        summarize(args.output, final=True)
        status('complete')
    except BaseException:
        status('failed' if sys.exc_info()[0] is not SystemExit else 'stopped_by_user')
        raise
    finally:
        for proc, _ in jobs:
            if proc.poll() is None:
                proc.terminate()
        for proc, _ in jobs:
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['setup', 'controller', 'worker', 'summarize'], default='controller')
    parser.add_argument('--shard', type=int, choices=[0, 1], default=0)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    if args.mode == 'setup':
        print(json.dumps(setup(args.output)))
    elif args.mode == 'worker':
        worker(args)
    elif args.mode == 'summarize':
        print(json.dumps(summarize(args.output), ensure_ascii=False))
    else:
        controller(args)
