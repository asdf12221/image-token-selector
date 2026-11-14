"""One full SpinBench experiment per GPU: 50-step signed IG and mean replacement."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def prepare(adapter, spec):
    messages = []
    if spec.get('system'):
        messages.append({'role': 'system', 'content': spec['system']})
    messages.append({'role': 'user', 'content': spec['content']})
    prompt = adapter.processor.apply_chat_template(messages, tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    imgs, vids, kwargs = adapter.process_vision_info(messages, image_patch_size=16,
        return_video_kwargs=True, return_video_metadata=True)
    assert vids is None, 'This protocol uses SpinBench still images'
    return adapter.processor(text=[prompt], images=imgs, videos=None, video_metadata=None,
        do_resize=False, return_tensors='pt', **kwargs).to(adapter.device)


def option_letters(problem):
    # Derive the candidate set from the prompt, never from the gold label.
    matches = re.findall(r'\(([A-Z](?:\s*,\s*[A-Z])*(?:\s*,?\s*or\s+[A-Z])?)\)', problem)
    if matches:
        choices = re.findall(r'\b[A-Z]\b', matches[-1])
    else:
        choices = sorted(set(re.findall(r'(?:^|\n)\s*([A-Z])\s*[:.)]', problem)))
    assert len(choices) >= 2, 'Cannot derive answer choices from prompt'
    return choices


def available_work(start, end, done, cache_root, on_wait=None):
    """Claim an unprocessed row without waiting behind another experiment's IG."""
    while len(done) < end - start:
        for index in range(start, end):
            if index in done:
                continue
            lock = (cache_root/f'{index:05d}.lock').open('a')
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            try:
                yield index, lock
            finally:
                lock.close()
            break
        else:
            if on_wait:
                on_wait()
            time.sleep(.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--target', choices=['model', 'gold'], required=True)
    parser.add_argument('--keep-percent', type=int, choices=[10, 25, 50, 75, 90], required=True)
    parser.add_argument('--cache-producer-runner-sha256',
                        help='Explicitly pin a prior runner when reusing its complete IG cache')
    parser.add_argument('--replacement', choices=['mean', 'random-top10'], default='mean')
    parser.add_argument('--replacement-seed', type=int, default=20261102)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=2739)
    args = parser.parse_args()
    assert args.steps == 50, 'User requested exactly 50 integration steps'
    assert args.replacement == 'mean' or args.cache_producer_runner_sha256, 'Random replacement requires a pinned, complete IG cache'
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0',
                      TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score
    from evaluation.visual_ig import (activation_offload, checkpoint_decoder_for_attribution,
        integrated_gradients, retain_top_tokens)
    torch.set_num_threads(4)
    rows = load_rows('spinbench')
    assert 0 <= args.start < args.end <= len(rows)
    source_paths = [Path(__file__).resolve(), ROOT/'evaluation/visual_ig.py',
        ROOT/'evaluation/models.py', ROOT/'evaluation/protocols.py', ROOT/'datasets/SpinBench/test.jsonl']
    shared = {'protocol': 'signed-ig-per-image-mean-v1', 'task': 'spinbench',
        'model': 'Qwen3.5-9B', 'steps': args.steps, 'target': args.target,
        'target_definition': 'fixed original-image argmax option next-token logit' if args.target == 'model' else 'gold option next-token logit (oracle; label-informed)',
        'quadrature': 'right-endpoint k/K, k=1..50',
        'mean': 'per-image original post-merger token mean, FP32 reduced then BF16 baseline',
        'ranking': 'signed IG descending per image, stable ties by original index',
        'retention': 'floor(N * keep_percent / 100) per image; retain original vectors and positions',
        'candidate_tokens': 'single-token literal option letters from prompt, next-token logits',
        'dtype': 'BF16 model; FP32 interpolation, gradients accumulation and IG reduction',
        'gradient_policy': 'frozen weights, no KV cache, eval mode, decoder recomputation, saved activations on CPU',
        'budget': 128, 'enable_thinking': False, 'do_sample': False,
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    config = dict(shared, keep_percent=args.keep_percent, start=args.start, end=args.end,
                  expected_full_count=len(rows))
    if args.replacement == 'random-top10':
        config.update(replacement=args.replacement, replacement_seed=args.replacement_seed,
            donor_pool='same-image signed-IG top floor(N * 10 / 100) original vectors',
            replacement_sampling='uniform with replacement; stateless per-row per-image RNG; shared draws across ratios and targets',
            source_sha256=dict(shared['source_sha256']))
        helper = ROOT/'evaluation/visual_token_replacement.py'
        config['source_sha256'][str(helper.relative_to(ROOT))] = hashlib.sha256(helper.read_bytes()).hexdigest()
    if args.cache_producer_runner_sha256:
        config['cache_producer_runner_sha256'] = args.cache_producer_runner_sha256
        config['cache_only'] = True
    args.output.mkdir(parents=True, exist_ok=True)
    p = args.output/'config.json'
    if p.exists():
        assert json.loads(p.read_text()) == config, 'Checkpoint config mismatch'
    else:
        write_json(p, config)
    cache_root = args.cache/args.target
    cache_root.mkdir(parents=True, exist_ok=True)
    with (cache_root/'config.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = cache_root/'config.json'
        if p.exists():
            expected_cache = dict(shared, source_sha256=dict(shared['source_sha256']))
            if args.cache_producer_runner_sha256:
                expected_cache['source_sha256']['scripts/run_visual_ig_ablation.py'] = args.cache_producer_runner_sha256
            assert json.loads(p.read_text()) == expected_cache, 'Attribution cache config mismatch'
        else:
            assert not args.cache_producer_runner_sha256, 'Requested producer cache does not exist'
            write_json(p, shared)
    if args.cache_producer_runner_sha256:
        assert all((cache_root/f'{i:05d}.json').is_file() for i in range(args.start, args.end)), 'Incomplete producer cache'
    predictions = args.output/'predictions.jsonl'
    previous = [json.loads(s) for s in predictions.read_text().splitlines()] if predictions.exists() else []
    done = {r['row_index'] for r in previous}
    assert len(done) == len(previous)
    assert all(args.start <= i < args.end for i in done)
    adapter = Qwen()
    model = adapter.model
    model.requires_grad_(False)
    checkpoint_decoder_for_attribution(model)
    write_json(args.output/'model_config.json', adapter.metadata)
    correct = sum(r['score']['correct'] for r in previous)
    phase = {'status': 'running', 'target': args.target, 'keep_percent': args.keep_percent,
             'steps': args.steps, 'start': args.start, 'end': args.end}

    def progress(**kwargs):
        phase.update(kwargs, completed=len(done), correct=correct, updated_at=time.strftime('%F %T'))
        write_json(args.output/'progress.json', phase)

    progress(phase='ready')
    with predictions.open('a', buffering=1) as handle:
        for index, row_lock in available_work(args.start, args.end, done, cache_root,
                lambda: progress(phase='waiting_for_attribution', integration_step=0)):
            started = time.monotonic()
            progress(phase='preparing', row_index=index, integration_step=0)
            row = rows[index]
            spec = sample('spinbench', row)
            inputs = prepare(adapter, spec)
            with torch.no_grad():
                encoded = model.model.get_image_features(inputs.pixel_values, inputs.image_grid_thw,
                                                         return_dict=True)
                features = tuple(x.detach() for x in encoded.pooler_output)
                del encoded
            feed = {k: v for k, v in inputs.items() if k != 'pixel_values'}
            # Fix multimodal RoPE before bypassing the vision encoder.
            with torch.no_grad():
                feed['position_ids'], _ = model.model.get_rope_index(
                    input_ids=inputs.input_ids, mm_token_type_ids=inputs.mm_token_type_ids,
                    image_grid_thw=inputs.image_grid_thw, attention_mask=inputs.attention_mask)

            def all_logits(points):
                payload = BaseModelOutputWithPooling(pooler_output=tuple(
                    x.to(features[0].dtype) for x in points))
                out = model(**feed, mm_encoder_outputs={'image': payload}, use_cache=False,
                            logits_to_keep=1, return_dict=True)
                return out.logits[0, -1].float()

            cached = cache_root/f'{index:05d}.json'
            with row_lock:
                if cached.exists():
                    attribution = json.loads(cached.read_text())
                    assert attribution['row_index'] == index
                    assert attribution['steps'] == args.steps
                else:
                    assert not args.cache_producer_runner_sha256, 'Cache-only run cannot recompute attribution'
                    letters = option_letters(row['problem'])
                    ids = [adapter.processor.tokenizer.encode(letter, add_special_tokens=False) for letter in letters]
                    assert all(len(v) == 1 for v in ids), 'Option letter must be one token'
                    ids = [v[0] for v in ids]
                    with torch.no_grad():
                        logits = all_logits(features)
                        option_logits = [float(logits[i]) for i in ids]
                    if args.target == 'model':
                        target = letters[max(range(len(letters)), key=lambda j: option_logits[j])]
                    else:
                        target = row['answer'].strip()
                        assert target in letters
                    token_id = ids[letters.index(target)]
                    del logits

                    def evaluate(points):
                        payload = BaseModelOutputWithPooling(pooler_output=tuple(
                            x.to(features[0].dtype) for x in points))
                        out = model.model(**feed, mm_encoder_outputs={'image': payload},
                                          use_cache=False, return_dict=True)
                        # Only the selected output row is needed for this scalar logit.
                        # Avoid retaining the entire vocabulary projection for backward.
                        weight = model.lm_head.weight[token_id:token_id+1]
                        bias = model.lm_head.bias
                        if bias is not None:
                            bias = bias[token_id:token_id+1]
                        return torch.nn.functional.linear(out.last_hidden_state[:, -1:, :],
                                                          weight, bias).float().reshape(())

                    def step(k, total, value):
                        progress(phase='integrating', integration_step=k, target_option=target,
                                 target_score=value)
                        if k == 1 or k % 10 == 0:
                            print(f'IG row={index} target={args.target}:{target} step={k}/{total} score={value:.5f}', flush=True)

                    with activation_offload():
                        importance, diagnostics = integrated_gradients(features, evaluate, args.steps, step)
                    attribution = dict(diagnostics, row_index=index, target_mode=args.target,
                        target_option=target, target_token_id=token_id, option_letters=letters,
                        original_option_logits=option_logits, tokens_per_image=[len(x) for x in features],
                        scores=[s.cpu().tolist() for s in importance])
                    write_json(cached, attribution)
            assert attribution['tokens_per_image'] == [len(x) for x in features]
            scores = tuple(torch.tensor(s, dtype=torch.float32) for s in attribution['scores'])
            with torch.no_grad():
                if args.replacement == 'random-top10':
                    from evaluation.visual_token_replacement import retain_with_random_top10
                    changed, checks = retain_with_random_top10(features, scores,
                        args.keep_percent, index, args.replacement_seed)
                else:
                    changed, checks = retain_top_tokens(features, scores, args.keep_percent)
            original_get = model.model.get_image_features
            calls = [0]

            def replaced(pixel_values, image_grid_thw=None, **kwargs):
                calls[0] += 1
                return BaseModelOutputWithPooling(pooler_output=changed)

            model.model.get_image_features = replaced
            progress(phase='generating', integration_step=args.steps)
            try:
                prediction, generation = adapter.generate(spec, 128)
            finally:
                model.model.get_image_features = original_get
            assert calls[0] == 1, 'Unexpected vision prefills'
            record = {'row_index': index, 'target': args.target, 'target_option': attribution['target_option'],
                'keep_percent': args.keep_percent, 'steps': args.steps, 'prediction': prediction,
                'score': score('spinbench', row, prediction), 'generation': generation,
                'visual_tokens': sum(c['tokens'] for c in checks),
                'retained_tokens': sum(c['retained'] for c in checks),
                'checks': checks, 'ig_diagnostics': {k: attribution[k] for k in
                    ['score_original', 'score_mean_baseline', 'ig_sum', 'completeness_residual']},
                'attribution_sha256': hashlib.sha256(cached.read_bytes()).hexdigest(),
                'seconds': time.monotonic()-started}
            if args.replacement == 'random-top10':
                record.update(replacement=args.replacement, replacement_seed=args.replacement_seed)
            handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            handle.flush()
            os.fsync(handle.fileno())
            done.add(index)
            correct += record['score']['correct']
            progress(phase='row_complete')
            print(f'row={index} target={args.target} keep={args.keep_percent} correct={record["score"]["correct"]} seconds={record["seconds"]:.2f} prediction={prediction[:100]!r}', flush=True)
            del inputs, feed, features, changed, scores
    progress(status='complete', phase='complete')


if __name__ == '__main__':
    main()
