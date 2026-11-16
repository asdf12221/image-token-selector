"""Five fixed open-answer prompts, full vision vs Gold-IG50 mean and deletion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import prepare, write_json
from scripts.run_gold_ig_v_projection_combo import RESOURCE_ROOT, FEATURES, CACHE, PLAN, BASE, GOLD, sha, read_jsonl

INDICES = (158, 413, 1052, 1706, 2490)


def no_options_prompt(index, row):
    problem = row['problem']
    problem = re.sub(r'^Only answer with[^\n]*(?:\n|$)', '', problem, flags=re.MULTILINE)
    choices = row['metadata'].get('choices')
    if choices:
        assert choices in problem
        problem = problem.replace(choices, '')
    elif index in (1052, 1706):
        problem = re.sub(r'^\s*A\. left, B\. right\s*$', '', problem, flags=re.MULTILINE)
    else:
        raise ValueError(index)
    if index == 1052:
        problem = problem.replace(
            "From the viewer's perspective, is mustard bottle on the left or right of rubiks cube in the image?",
            "From the viewer's perspective, where is mustard bottle relative to rubiks cube in the image?")
    problem = problem.strip()
    assert problem.count('<image>') == len(row['images'])
    assert not re.search(r'\b[A-D]\.', problem) and 'capital letter' not in problem
    return problem


def parse_direction(prediction, expected):
    text = prediction.lower().replace('counter-clockwise', 'counterclockwise').replace('counter clockwise', 'counterclockwise')
    text = text.replace('anti-clockwise', 'counterclockwise').replace('anticlockwise', 'counterclockwise')
    pattern = r'\b(counterclockwise|clockwise)\b' if expected in ('clockwise', 'counterclockwise') else r'\b(left|right)\b'
    matches = set(re.findall(pattern, text))
    return next(iter(matches)) if len(matches) == 1 else None


def main(args):
    memory, utilization = subprocess.check_output(['nvidia-smi', f'--id={args.gpu}',
        '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
    assert int(memory) < 512 and int(utilization) < 5, 'Requested pilot GPU is busy'
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), SHUFFLE_LLM_INPUT_TOKENS='0',
        SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.visual_ig import retain_top_tokens
    models.ROOT = protocols.ROOT = RESOURCE_ROOT
    torch.set_num_threads(4)
    rows = protocols.load_rows('spinbench')
    feature_plan = read_jsonl(PLAN)
    baseline = {r['row_index']: r for r in read_jsonl(BASE)}
    gold_history = {r['row_index']: r for r in read_jsonl(GOLD)}
    expected = {158: 'counterclockwise', 413: 'right', 1052: 'left', 1706: 'right', 2490: 'clockwise'}
    plan = [dict(row_index=i, task=rows[i]['metadata']['task_type'], original_prompt=rows[i]['problem'],
        open_prompt=no_options_prompt(i, rows[i]), expected_semantic_answer=expected[i], original_gold_letter=rows[i]['answer'],
        images=rows[i]['images']) for i in INDICES]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol='five-fixed-no-options-original-gold50-v1', gpu=args.gpu, expected=5, indices=INDICES,
        selection='first row in each of five prechosen tasks; fixed before seeing new outputs',
        model='Qwen3.5-9B', budget=args.max_new_tokens, greedy=True, enable_thinking=False,
        masks='original multiple-choice prompt 50-step signed Gold-IG top floor(N/2), reused unchanged; no attribution recomputation on open prompt',
        conditions=['full', 'gold50_mean', 'gold50_delete'],
        deletion='remove only unselected image positions; preserve original open-prompt MRoPE coordinates and generation offsets',
        warning='Gold masks use original labels. Five illustrative manually adapted prompts are not an official benchmark score.',
        sources={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), ROOT/'evaluation/models.py',
            ROOT/'evaluation/protocols.py', ROOT/'evaluation/visual_ig.py', ROOT/'scripts/run_visual_ig_ablation.py',
            ROOT/'scripts/run_gold_ig_v_projection_combo.py')})
    write_json(args.output/'manifest.json', manifest)
    write_json(args.output/'plan.json', plan)
    write_json(args.output/'status.json', dict(status='loading', pid=os.getpid(), gpu=args.gpu))
    adapter = models.Qwen()
    model = adapter.model
    model.requires_grad_(False)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    results = []
    for item in plan:
        index = item['row_index']
        fp, ap = FEATURES/f'{index:05d}/tokens.pt', CACHE/f'{index:05d}.json'
        assert sha(fp) == feature_plan[index]['features_sha256']
        assert sha(ap) == feature_plan[index]['gold_ig_sha256']
        attr = json.loads(ap.read_text())
        saved = torch.load(fp, map_location='cpu', weights_only=True)
        features = tuple(x['original_features'].to(adapter.device) for x in saved)
        modified = dict(rows[index], problem=item['open_prompt'])
        inputs = prepare(adapter, protocols.sample('spinbench', modified))
        length = inputs.input_ids.shape[1]
        assert inputs.image_grid_thw.tolist() == [x['image_grid_thw'] for x in saved]
        assert attr['steps'] == 50 and attr['tokens_per_image'] == [len(x) for x in features]
        mean_features, retention = retain_top_tokens(features, [torch.tensor(x) for x in attr['scores']], 50)

        def result(tokens, **extra):
            prediction = adapter.processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            parsed = parse_direction(prediction, expected[index])
            return dict(prediction=prediction, generated_token_ids=tokens, generated_tokens=len(tokens),
                budget_exhausted=len(tokens) >= args.max_new_tokens, parsed_answer=parsed,
                heuristic_correct=parsed == expected[index] if parsed is not None else None, **extra)

        def generate(visual=None):
            kwargs = dict(inputs) if visual is None else {k: v for k, v in inputs.items() if k != 'pixel_values'}
            if visual is not None:
                kwargs['mm_encoder_outputs'] = {'image': BaseModelOutputWithPooling(pooler_output=visual)}
            model.model.rope_deltas = None
            with torch.inference_mode():
                output = model.generate(**kwargs, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
            return result(output[0, length:].cpu().tolist(), input_tokens=length)

        full = generate(features)
        native = generate()
        assert full['generated_token_ids'] == native['generated_token_ids'], 'Open-prompt native/cached mismatch'
        mean = generate(mean_features)
        with torch.inference_mode():
            visual = torch.nonzero(inputs.input_ids[0] == model.config.image_token_id).flatten()
            assert len(visual) == sum(len(x) for x in features)
            embeds = model.get_input_embeddings()(inputs.input_ids).clone()
            embeds[0, visual] = torch.cat(features, dim=0).to(embeds.dtype)
            positions, delta = model.model.get_rope_index(input_ids=inputs.input_ids, mm_token_type_ids=inputs.mm_token_type_ids,
                image_grid_thw=inputs.image_grid_thw, attention_mask=inputs.attention_mask)
        chosen, offset = [], 0
        for audit in retention:
            chosen.extend(offset+i for i in audit['kept_indices'])
            offset += audit['tokens']

        def generate_deleted(selected):
            keep = torch.ones(length, dtype=torch.bool, device=embeds.device)
            keep[visual] = False
            if selected:
                keep[visual[torch.tensor(selected, device=visual.device)]] = True
            assert bool(keep[-1])
            x, pos = embeds[:, keep], positions[:, :, keep]
            with torch.inference_mode():
                output = model.model.language_model(inputs_embeds=x, position_ids=pos,
                    attention_mask=torch.ones((1, x.shape[1]), dtype=torch.long, device=x.device), use_cache=True)
                cache = output.past_key_values
                token = int(model.lm_head(output.last_hidden_state[:, -1:, :]).argmax(-1).item())
                tokens = [token]
                while token not in eos and len(tokens) < args.max_new_tokens:
                    pos2 = torch.full((3, 1, 1), length+int(delta.item())+len(tokens)-1,
                        dtype=positions.dtype, device=x.device)
                    output = model.model.language_model(input_ids=torch.tensor([[token]], device=x.device),
                        position_ids=pos2, attention_mask=torch.ones((1, x.shape[1]+len(tokens)), dtype=torch.long, device=x.device),
                        past_key_values=cache, use_cache=True)
                    cache = output.past_key_values
                    token = int(model.lm_head(output.last_hidden_state[:, -1:, :]).argmax(-1).item())
                    tokens.append(token)
            return result(tokens, input_tokens=int(keep.sum()), retained_visual_tokens=len(selected))

        identity = generate_deleted(list(range(len(visual))))
        assert identity['generated_token_ids'] == full['generated_token_ids'], 'Deletion keep100 identity failed'
        deleted = generate_deleted(chosen)
        record = dict(item, features_sha256=sha(fp), gold_ig_sha256=sha(ap), retention=retention,
            native_cached_exact=True, manual_keep100_exact=True,
            original_multiple_choice=dict(full=baseline[index]['prediction'], gold50=gold_history[index]['prediction']),
            conditions=dict(full=full, gold50_mean=mean, gold50_delete=deleted))
        write_json(args.output/'rows'/f'{index:05d}.json', record)
        results.append(record)
        write_json(args.output/'status.json', dict(status='running', completed=len(results), expected=5, pid=os.getpid(), gpu=args.gpu))
        print(json.dumps(dict(row_index=index, outputs={k: v['prediction'] for k, v in record['conditions'].items()}), ensure_ascii=False), flush=True)
    summary = dict(complete=True, count=5,
        exact_text_changes_vs_full={k: sum(r['conditions'][k]['prediction'] != r['conditions']['full']['prediction'] for r in results) for k in ('gold50_mean', 'gold50_delete')},
        heuristic_correct={k: sum(r['conditions'][k]['heuristic_correct'] is True for r in results) for k in ('full', 'gold50_mean', 'gold50_delete')},
        ambiguous={k: sum(r['conditions'][k]['parsed_answer'] is None for r in results) for k in ('full', 'gold50_mean', 'gold50_delete')},
        budget_exhausted={k: sum(r['conditions'][k]['budget_exhausted'] for r in results) for k in ('full', 'gold50_mean', 'gold50_delete')})
    write_json(args.output/'summary.json', summary)
    lines = ['# 五题无选项输出对照', '', '固定五个任务各取首题，去掉选项枚举与强制字母回答要求；Gold-IG 排名复用原选择题缓存。',
        '主对照为完整视觉、Gold-IG 50% 均值填充及真正删除未选位置。原生／缓存与删除 keep100 的生成逐 token 一致检查均通过。',
        '这五题仅作案例检查，标准答案仅用于结果解读；选区仍使用原选择题 gold，不能解释为无标签开放问答性能。', '']
    for r in results:
        lines += [f'## row {r["row_index"]}: {r["task"]}', '', f'语义参考答案：**{r["expected_semantic_answer"]}**', '',
            '无选项问题：', '', '```text', r['open_prompt'], '```', '']
        for name, c in r['conditions'].items():
            lines += [f'**{name}**（{c["generated_tokens"]} token，预算耗尽：{c["budget_exhausted"]}）：', '', '```text', c['prediction'], '```', '']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    write_json(args.output/'status.json', dict(status='complete', completed=5, expected=5, pid=os.getpid(), gpu=args.gpu))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    main(parser.parse_args())
