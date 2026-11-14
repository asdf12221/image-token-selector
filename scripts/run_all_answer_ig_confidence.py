"""Enumerate every answer target, then select its own post-intervention probability."""
import argparse
import collections
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import write_json
from scripts.run_ig_answer_confidence import sha, FEATURES, PERCENTS

PAIRED = ROOT / 'results/ig-gold-wrong-confidence-20261103'
DEFAULT_OUT = ROOT / 'results/all-answer-ig-confidence-20261106'
PYTHON = ROOT / '.venv-vsibench/bin/python'
SCRIPT = Path(__file__).resolve()
DEPENDENCIES = [str(SCRIPT.relative_to(ROOT)), 'scripts/run_ig_answer_confidence.py',
                'scripts/run_visual_ig_ablation.py', 'evaluation/visual_ig.py',
                'evaluation/models.py', 'evaluation/protocols.py']


def read(path):
    return json.loads(path.read_text())


def choose(letters, scores):
    """Selection has no access to labels; ties follow the original option order."""
    assert set(letters) == set(scores) and all(math.isfinite(v) for v in scores.values())
    return max(letters, key=lambda c: scores[c])


def verify_sources(out):
    manifest = read(out / 'manifest.json')
    for path, digest in manifest['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    assert sha(out / 'plan.jsonl') == manifest['plan_sha256']
    assert sha(ROOT / 'datasets/SpinBench/test.jsonl') == manifest['dataset_sha256']
    return manifest


def extract_cached(row, target, condition, source_path, source_sha):
    probs = condition['option_probabilities']
    assert set(probs) == set(row['letters']) and abs(sum(probs.values()) - 1) < 1e-10
    assert all(c['retained_unchanged'] and c['others_equal_original_mean'] and
               c['retained'] == c['tokens'] * condition['keep_percent'] // 100
               for c in condition['checks'])
    return dict(target_option=target, keep_percent=condition['keep_percent'],
                target_probability=probs[target],
                target_full_vocabulary_probability=probs[target] * condition['candidate_probability_mass'],
                option_probabilities=probs, candidate_probability_mass=condition['candidate_probability_mass'],
                checks=condition['checks'], source='paired_cache',
                source_path=str(source_path), source_sha256=source_sha)


def prepare(out):
    if (out / 'manifest.json').exists():
        verify_sources(out)
        return
    assert read(PAIRED / 'run_status.json')['status'] == 'complete'
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for item in map(json.loads, (PAIRED / 'selection_plan.jsonl').read_text().splitlines()):
        index = item['row_index']
        path = PAIRED / 'rows' / f'{index:05d}' / 'result.json'
        row = read(path)
        assert row['row_index'] == index and row['letters'] == item['letters']
        assert row['gold'] == item['gold'] and row['features_sha256'] == item['features_sha256']
        digest = sha(path)
        cached = [extract_cached(row, c['target_option'], c, path, digest) for c in row['conditions']]
        assert len(cached) == 2 * len(PERCENTS)
        targets = {c['target_option'] for c in cached}
        missing = [c for c in item['letters'] if c not in targets]
        plan.append(dict(row_index=index, letters=item['letters'], task=item['task'],
                         missing_targets=missing, paired_sha256=digest,
                         features_sha256=item['features_sha256'], tokens_per_image=item['tokens_per_image']))
        seed = dict(row_index=index, letters=item['letters'], gold=item['gold'], task=item['task'],
                    baseline_full=row['baseline_full'], conditions=cached,
                    features_sha256=item['features_sha256'], paired_sha256=digest,
                    complete=not missing)
        write_json(out / 'rows' / f'{index:05d}' / 'result.json', seed)
    assert len(plan) == 2739
    encoded = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in plan)
    (out / 'plan.jsonl').write_text(encoded)
    manifest = dict(protocol='all-candidate-self-confidence-ig-v1', expected=len(plan),
                    percentages=list(PERCENTS), steps=50, model='Qwen3.5-9B',
                    selection='For each candidate c, compute signed 50-step IG of its next-token logit; retain top tokens independently per image; score c by its option-normalized probability under that intervention. Argmax across candidates; ties follow original option order.',
                    label_policy='All prompt candidates receive identical treatment. Gold labels are used only for scoring; historical gold/wrong names identify reusable caches, never select the answer.',
                    replacement='Original same-image FP32 mean cast to BF16; unchanged retained vectors and original positions.',
                    secondary_selection='Argmax target probability over full vocabulary, also reported separately.',
                    warning='Candidate scores come from different interventions and are not a single normalized distribution across targets.',
                    cached_target_attributions=2 * len(plan),
                    missing_target_attributions=sum(len(x['missing_targets']) for x in plan),
                    expected_by_option_count=dict(collections.Counter(str(len(x['letters'])) for x in plan)),
                    paired_source=str(PAIRED), dataset_sha256=sha(ROOT / 'datasets/SpinBench/test.jsonl'),
                    plan_sha256=__import__('hashlib').sha256(encoded.encode()).hexdigest(),
                    source_sha256={p: sha(ROOT / p) for p in DEPENDENCIES})
    for path in DEPENDENCIES:
        dest = out / 'sources' / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / path).read_bytes())
    write_json(out / 'manifest.json', manifest)
    (out / 'README.md').write_text(
        '# 全候选答案 IG 自置信度选择\n\n'
        '对提示中的每个候选答案分别计算 50 步 signed IG，每图保留前 10%、25%、50%、75% token，'
        '其余替换为同图原始视觉特征均值。对候选 c，以其自身选区干预后的 P(c) 为分数，'
        '跨候选取最大值；同分按原始选项顺序。标准答案只用于最终评分。\n\n'
        '主指标使用候选选项内 softmax；完整词表概率作为次指标单独报告。各候选分数来自不同干预，'
        '不能把这些分数解释成同一个归一化概率分布。固定每档保留比例分别评估，不按标签挑比例。\n\n'
        '复用已有正确/固定错误目标的逐题结果，补算剩余所有候选；源码、计划、输入特征和复用结果均记录摘要。'
        '只有全部候选、全部比例齐备的题目才进入汇总。二选一题先完成，早期总体有题型偏差；'
        'comparison.md 单独标注完整二选一子集与未完成全量结果。\n')
    summarize(out)


def summarize(out, require_complete=False):
    manifest = verify_sources(out)
    rows = []
    for item in map(json.loads, (out / 'plan.jsonl').read_text().splitlines()):
        r = read(out / 'rows' / f'{item["row_index"]:05d}' / 'result.json')
        if not r['complete']:
            continue
        assert r['letters'] == item['letters'] and r['row_index'] == item['row_index']
        assert r['paired_sha256'] == item['paired_sha256']
        assert r['features_sha256'] == item['features_sha256']
        assert len(r['conditions']) == len(r['letters']) * len(PERCENTS)
        keys = {(c['target_option'], c['keep_percent']) for c in r['conditions']}
        assert keys == {(c, p) for c in r['letters'] for p in PERCENTS}
        for c in r['conditions']:
            assert math.isclose(c['target_probability'], c['option_probabilities'][c['target_option']], abs_tol=1e-12)
            assert 0 <= c['target_full_vocabulary_probability'] <= 1
            assert abs(sum(c['option_probabilities'].values()) - 1) < 1e-10
        rows.append(r)
    def metrics(subset, full_vocab=False):
        result = []
        for percent in PERCENTS:
            correct = gains = losses = ties = 0
            for r in subset:
                field = 'target_full_vocabulary_probability' if full_vocab else 'target_probability'
                scores = {c['target_option']: c[field] for c in r['conditions'] if c['keep_percent'] == percent}
                prediction = choose(r['letters'], scores)
                yes = prediction == r['gold']
                base = r['baseline_full']['predicted_option'] == r['gold']
                correct += yes
                gains += yes and not base
                losses += base and not yes
                ties += sum(v == max(scores.values()) for v in scores.values()) > 1
            base_correct = sum(r['baseline_full']['predicted_option'] == r['gold'] for r in subset)
            result.append(dict(keep_percent=percent, count=len(subset), correct=correct,
                               accuracy=correct / len(subset) if subset else None,
                               baseline_correct=base_correct,
                               baseline_accuracy=base_correct / len(subset) if subset else None,
                               delta_pp=100 * (correct - base_correct) / len(subset) if subset else None,
                               gains=gains, losses=losses, ties=ties))
        return result
    summary = dict(updated_at=time.strftime('%F %T'), completed=len(rows), expected=manifest['expected'],
                   complete=len(rows) == manifest['expected'], primary=metrics(rows),
                   full_vocabulary=metrics(rows, True),
                   by_option_count={str(n): dict(expected=int(manifest['expected_by_option_count'][str(n)]),
                                                primary=metrics([r for r in rows if len(r['letters']) == n]))
                                    for n in [2, 3, 4]})
    if require_complete:
        assert summary['complete'], (len(rows), manifest['expected'])
    write_json(out / 'summary.json', summary)
    lines = ['# 对每个候选答案做 IG 后，按自身置信度选答案', '',
             f'更新时间：{summary["updated_at"]}。完整题目 {len(rows)}/{manifest["expected"]}。', '',
             '各比例独立评估；标准答案仅用于评分。主指标为候选选项内 softmax 概率。', '',
             '未全量完成时，已完成题目偏向二选一，不能当作全量结论。', '']
    groups = [('当前完整题目', summary['primary'], manifest['expected'])]
    groups += [(f'{n} 选一子集', summary['by_option_count'][str(n)]['primary'],
                summary['by_option_count'][str(n)]['expected']) for n in [2, 3, 4]]
    groups += [('完整词表概率选择（次指标，当前完整题目）', summary['full_vocabulary'], manifest['expected'])]
    for label, group, expected in groups:
        lines += [f'## {label}', '', f'完成 {group[0]["count"]}/{expected}。', '',
                  '|保留比例|准确率|同题原图基线|差值/百分点|纠错|退化|最高分同分题数|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for g in group:
            if g['count']:
                lines.append(f'|{g["keep_percent"]}%|{g["accuracy"]:.2%} ({g["correct"]}/{g["count"]})|{g["baseline_accuracy"]:.2%}|{g["delta_pp"]:+.2f}|{g["gains"]}|{g["losses"]}|{g["ties"]}|')
        lines.append('')
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    csv_path = out / 'predictions.csv'
    with csv_path.with_suffix('.tmp').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['row_index', 'task', 'option_count', 'gold', 'baseline', 'keep_percent', 'prediction', 'correct', 'full_vocab_prediction', 'scores'])
        writer.writeheader()
        for r in rows:
            for p in PERCENTS:
                cs = [c for c in r['conditions'] if c['keep_percent'] == p]
                scores = {c['target_option']: c['target_probability'] for c in cs}
                prediction = choose(r['letters'], scores)
                writer.writerow(dict(row_index=r['row_index'], task=r['task'], option_count=len(r['letters']),
                                     gold=r['gold'], baseline=r['baseline_full']['predicted_option'], keep_percent=p,
                                     prediction=prediction, correct=prediction == r['gold'],
                                     full_vocab_prediction=choose(r['letters'], {c['target_option']: c['target_full_vocabulary_probability'] for c in cs}),
                                     scores=json.dumps(scores)))
    csv_path.with_suffix('.tmp').replace(csv_path)
    return summary


def worker(out, shard, num_shards):
    verify_sources(out)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample
    from evaluation.visual_ig import integrated_gradients, activation_offload, checkpoint_decoder_for_attribution, retain_top_tokens
    from scripts.run_visual_ig_ablation import prepare as prepare_inputs, option_letters
    torch.set_num_threads(4)
    adapter = Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    write_json(out / 'workers' / f'{os.getpid()}_environment.json', adapter.metadata)
    data = load_rows('spinbench')
    plan = list(map(json.loads, (out / 'plan.jsonl').read_text().splitlines()))
    def progress(**kw):
        write_json(out / 'workers' / f'{os.getpid()}.json', dict(pid=os.getpid(), shard=shard, updated_at=time.strftime('%F %T'), **kw))
    def run_row(item):
        index = item['row_index']
        folder = out / 'rows' / f'{index:05d}'
        with (folder / 'row.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            row = read(folder / 'result.json')
            if row['complete']:
                return row
            assert sha(PAIRED / 'rows' / f'{index:05d}' / 'result.json') == item['paired_sha256']
            started = time.monotonic()
            fp = FEATURES / f'{index:05d}' / 'tokens.pt'
            assert sha(fp) == item['features_sha256']
            saved = torch.load(fp, map_location='cpu', weights_only=True)
            features = tuple(t['original_features'].to(adapter.device) for t in saved)
            assert [len(x) for x in features] == item['tokens_per_image']
            spec = sample('spinbench', data[index])
            assert option_letters(data[index]['problem']) == item['letters']
            inputs = prepare_inputs(adapter, spec)
            assert inputs.image_grid_thw.tolist() == [t['image_grid_thw'] for t in saved]
            feed = {k: v for k, v in inputs.items() if k != 'pixel_values'}
            with torch.no_grad():
                feed['position_ids'], _ = model.model.get_rope_index(input_ids=inputs.input_ids,
                    mm_token_type_ids=inputs.mm_token_type_ids, image_grid_thw=inputs.image_grid_thw,
                    attention_mask=inputs.attention_mask)
            letters = item['letters']
            encoded = [adapter.processor.tokenizer.encode(c, add_special_tokens=False) for c in letters]
            assert all(len(v) == 1 for v in encoded)
            ids = [v[0] for v in encoded]
            assert len(set(ids)) == len(ids)
            def logits(points):
                payload = BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
                return model(**feed, mm_encoder_outputs={'image': payload}, use_cache=False,
                             logits_to_keep=1, return_dict=True).logits[0, -1].float()
            with torch.no_grad():
                full = logits(features)
                baseline_error = max(abs(float(full[t]) - row['baseline_full']['option_logits'][c]) for c, t in zip(letters, ids))
            assert baseline_error <= 1e-6, baseline_error
            for target in item['missing_targets']:
                ap = out / 'attributions' / f'{index:05d}' / f'{target}.json'
                if ap.exists():
                    attr = read(ap)
                    assert attr['features_sha256'] == item['features_sha256']
                    scores = tuple(torch.tensor(s, dtype=torch.float32) for s in attr['scores'])
                else:
                    token = ids[letters.index(target)]
                    def evaluate(points):
                        payload = BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
                        result = model.model(**feed, mm_encoder_outputs={'image': payload}, use_cache=False, return_dict=True)
                        bias = model.lm_head.bias
                        if bias is not None:
                            bias = bias[token:token + 1]
                        return torch.nn.functional.linear(result.last_hidden_state[:, -1:, :], model.lm_head.weight[token:token + 1], bias).float().reshape(())
                    def step(k, total, value):
                        progress(status='running', row_index=index, phase='attribution', target=target, step=k)
                        if k in (1, 25, 50):
                            print(f'row={index} target={target} IG={k}/{total}', flush=True)
                    with activation_offload():
                        scores, diagnostics = integrated_gradients(features, evaluate, 50, step)
                    attr = dict(diagnostics, row_index=index, target_option=target, target_token_id=token,
                                option_letters=letters, features_sha256=item['features_sha256'],
                                scores=[s.cpu().tolist() for s in scores])
                    write_json(ap, attr)
                assert attr['row_index'] == index and attr['target_option'] == target and attr['steps'] == 50
                for percent in PERCENTS:
                    key = (target, percent)
                    if any((c['target_option'], c['keep_percent']) == key for c in row['conditions']):
                        continue
                    progress(status='running', row_index=index, phase='confidence', target=target, keep_percent=percent)
                    with torch.no_grad():
                        changed, checks = retain_top_tokens(features, scores, percent)
                        v = logits(changed)
                        option_values = v[ids]
                        probs = torch.softmax(option_values.double(), dim=0).cpu().tolist()
                        vocab_lse = float(torch.logsumexp(v, dim=0))
                        options_lse = float(torch.logsumexp(option_values.double(), dim=0))
                        ti = letters.index(target)
                        c = dict(target_option=target, keep_percent=percent, target_probability=probs[ti],
                                 target_full_vocabulary_probability=math.exp(float(v[ids[ti]]) - vocab_lse),
                                 option_probabilities=dict(zip(letters, probs)), checks=checks,
                                 candidate_probability_mass=math.exp(options_lse - vocab_lse),
                                 source='new_attribution', source_path=str(ap), source_sha256=sha(ap))
                    row['conditions'].append(c)
                    write_json(folder / 'result.json', row)
                    del changed
            with torch.no_grad():
                repeat = logits(features)
                error = float((repeat - full).abs().max())
            assert error <= 1e-6, error
            row.update(complete=True, baseline_cache_max_logit_error=baseline_error,
                       full_repeat_max_logit_error=error, seconds=time.monotonic() - started)
            assert len(row['conditions']) == len(letters) * len(PERCENTS)
            write_json(folder / 'result.json', row)
            print(f'row={index} complete seconds={row["seconds"]:.1f}', flush=True)
            return row
    if shard == 0 and not (out / 'smoke_validation.json').exists():
        smoke = [next(x for x in plan if len(x['letters']) == n) for n in (3, 4)]
        for item in smoke:
            run_row(item)
        write_json(out / 'smoke_validation.json', dict(passed=True, indices=[x['row_index'] for x in smoke],
            checked=['all candidates covered', 'prompt-derived options', 'baseline matches cached original',
                     'retention and mean replacement assertions', 'all-vocabulary logits restored'], updated_at=time.strftime('%F %T')))
    for item in plan:
        if item['missing_targets'] and item['row_index'] % num_shards == shard:
            run_row(item)
    progress(status='complete')


def controller(out, logs):
    lock = (out / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_sources(out)
    jobs = []
    pending = list(range(4))
    last_summary = time.monotonic()
    logs.mkdir(parents=True, exist_ok=True)
    (logs / '.active').touch()
    def state(status, error=None):
        done = sum(read(p)['complete'] for p in (out / 'rows').glob('*/result.json'))
        write_json(out / 'run_status.json', dict(status=status, controller_pid=os.getpid(), updated_at=time.strftime('%F %T'),
                   completed=done, expected=2739, pending_shards=pending, error=error, logs=str(logs),
                   jobs=[dict(info, exit_code=p.poll()) for p, info in jobs]))
    def stop(sig, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while True:
            if any(p.poll() not in (None, 0) for p, _ in jobs):
                raise RuntimeError('Worker failed; inspect logs')
            passed = (out / 'smoke_validation.json').exists() and read(out / 'smoke_validation.json')['passed']
            used = {j['gpu'] for p, j in jobs if p.poll() is None}
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
            for line in raw.splitlines():
                gpu, memory, util = map(int, line.split(','))
                if gpu not in [4, 5, 6, 7] or gpu in used or memory >= 1000 or util >= 5:
                    continue
                if not pending or (jobs and not passed):
                    break
                shard = pending.pop(0)
                log = logs / f'gpu{gpu}-shard{shard}.log'
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
                           TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True', TMPDIR=str(logs))
                with log.open('a') as f:
                    proc = subprocess.Popen([str(PYTHON), str(SCRIPT), 'worker', '--output', str(out), '--shard', str(shard)],
                        cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
                jobs.append((proc, dict(pid=proc.pid, gpu=gpu, shard=shard, log=str(log))))
                if not passed:
                    break
            state('full' if passed else 'smoke' if jobs else 'waiting_for_gpu')
            if time.monotonic() - last_summary >= 300:
                summarize(out)
                last_summary = time.monotonic()
            if not pending and all(p.poll() is not None for p, _ in jobs):
                summarize(out, require_complete=True)
                state('complete')
                break
            time.sleep(10)
    except KeyboardInterrupt:
        state('stopped')
    except BaseException as e:
        state('failed', str(e))
        raise
    finally:
        for p, _ in jobs:
            if p.poll() is None:
                p.terminate()
        for p, _ in jobs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        (logs / '.active').unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'launch', 'controller', 'worker', 'summarize'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--logs', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.output)
    elif args.action == 'summarize':
        print(json.dumps(summarize(args.output), ensure_ascii=False))
    elif args.action == 'worker':
        worker(args.output, args.shard, 4)
    elif args.action == 'controller':
        controller(args.output, args.logs)
    else:
        prepare(args.output)
        launch = args.output / 'launch.json'
        if launch.exists():
            pid = read(launch)['controller_pid']
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f'Controller {pid} already exists')
        logs = Path(tempfile.mkdtemp(prefix='codex-icml2027-all-answer-confidence-', dir='/tmp'))
        (logs / '.active').touch()
        with (logs / 'controller.log').open('a') as f:
            proc = subprocess.Popen([str(PYTHON), str(SCRIPT), 'controller', '--output', str(args.output), '--logs', str(logs)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        info = dict(controller_pid=proc.pid, launched_at=time.strftime('%F %T'), logs=str(logs), gpus=[4, 5, 6, 7])
        write_json(launch, info)
        print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
