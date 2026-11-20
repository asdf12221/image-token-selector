"""Run the SpinBench one-step pre-projector Gold-IG comparison from raw inputs."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import models, protocols
from evaluation.entropy_ig_retention import retain_indices
from evaluation.visual_ig import (
    activation_offload, checkpoint_decoder_for_attribution, integrated_gradients, top_token_indices,
)
from scripts.run_pre_ig_option_reorder import reorder, balanced_permutations, explicit_terminal_letter
from scripts.run_visual_ig_ablation import prepare, write_json
from scripts.report_full_preprojector_gold_ig_recovery import paired

BUDGETS = (8192, 16384, 32768)
KEYS = ('original_full', 'original_mean', 'reordered_full', 'reordered_mean')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def row_plan(rows):
    result = []
    for i, row in enumerate(rows):
        identity, order, *_ = balanced_permutations(row, i)
        assert reorder(row, identity)['problem'] == row['problem']
        spec = reorder(row, order)
        assert row['answer'].strip() in spec['letters']
        result.append(dict(row_index=i, new_to_original=order, image_order=spec['image_order'], kind=spec['kind']))
    return result


def measure(adapter, row, item):
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    model = adapter.model
    original = prepare(adapter, protocols.sample('spinbench', row))
    spec = reorder(row, item['new_to_original'])
    reordered = prepare(adapter, protocols.sample('spinbench', spec))
    order = spec['image_order']
    assert order == item['image_order']
    grids = original.image_grid_thw.tolist()
    patch_counts = original.image_grid_thw.prod(-1).tolist()
    assert reordered.image_grid_thw.tolist() == [grids[j] for j in order]
    chunks = original.pixel_values.split(patch_counts)
    assert all(torch.equal(chunks[j], x) for j, x in zip(
        order, reordered.pop('pixel_values').split([patch_counts[j] for j in order]), strict=True))
    gold = row['answer'].strip()
    tok = adapter.processor.tokenizer
    target, = tok.encode(gold, add_special_tokens=False)
    vision = model.model.visual
    with torch.no_grad():
        out = model.model.get_image_features(original.pop('pixel_values'), original.image_grid_thw, return_dict=True)
        full = tuple(out.pooler_output)
        sizes = [len(x) for x in full]
        merge = model.config.vision_config.spatial_merge_size ** 2
        points = tuple(out.last_hidden_state.split([s * merge for s in sizes]))
        aff = dict(original)
        aff['position_ids'], _ = model.model.get_rope_index(input_ids=aff["input_ids"], mm_token_type_ids=aff["mm_token_type_ids"], image_grid_thw=aff["image_grid_thw"], attention_mask=aff["attention_mask"])

    def project(xs):
        return vision.merger(torch.cat([x.to(full[0].dtype) for x in xs])).split(sizes)

    def payload(xs):
        return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

    def value(xs):
        h = model.model(**aff, mm_encoder_outputs=payload(project(xs)),
                        use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        head = model.lm_head
        return torch.nn.functional.linear(h, head.weight[target:target+1],
                None if head.bias is None else head.bias[target:target+1]).float().reshape(())

    with activation_offload():
        scores, attribution = integrated_gradients(points, value, steps=1)
    kept = [top_token_indices(x, 50).tolist() for x in scores]
    eos_ids = model.generation_config.eos_token_id
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
    conditions = {}
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(full, project(points), strict=True))
        changed, retention = retain_indices(points, kept)
        masked = project(changed)
        for k, features in zip(KEYS, (full, masked, full, masked), strict=True):
            moved = k.startswith('reordered')
            feed = reordered if moved else original
            xs = [features[j] for j in order] if moved else features
            assert int(feed.mm_token_type_ids.eq(1).sum()) == sum(map(len, xs))
            n = feed.input_ids.shape[1]
            attempts = []
            for budget in BUDGETS:
                assert n + budget <= model.config.text_config.max_position_embeddings
                model.model.rope_deltas = None
                ids = model.generate(**feed, mm_encoder_outputs=payload(xs), do_sample=False,
                    use_cache=True, max_new_tokens=budget)[0, n:].tolist()
                ended = bool(ids and ids[-1] in eos)
                assert ended or len(ids) == budget
                prediction = tok.decode(ids, skip_special_tokens=True).strip()
                attempts.append(dict(prediction=prediction, generated_token_ids=ids, budget=budget,
                                     ended_with_eos=ended, budget_exhausted=not ended))
                if ended:
                    break
            letter, rule = explicit_terminal_letter(prediction)
            mapped = letter if letter in tuple(spec['letters']) else None
            if mapped and moved:
                mapped = spec['letters'][item['new_to_original'][spec['letters'].index(mapped)]]
            conditions[k] = dict(prediction=prediction, attempts=attempts, terminal_letter=letter,
                terminal_rule=rule, mapped_original_letter=mapped, terminal_correct=mapped == gold,
                generation=dict(input_tokens=n, generated_tokens=len(ids), budget=budget, budget_exhausted=not ended))
    return dict(**item, gold=gold, task=row['metadata']['task_type'], image_hashes=row['images'],
                scene_hints=[], original_prompt=row['problem'], reordered_prompt=spec['problem'],
                kept_indices=kept, retention=retention, diagnostics=attribution, conditions=conditions)


def report(out, plan):
    rows = [read(p) for i in plan if (p := out/'rows'/f'{i["row_index"]:05d}.json').exists()]
    if not rows:
        return
    assert len({r['row_index'] for r in rows}) == len(rows)
    write_json(out/'summary.json', dict(n=len(rows), expected=len(plan),
        conditions={k:dict(correct=sum(r['conditions'][k]['terminal_correct'] for r in rows),
                           truncated=sum(r['conditions'][k]['generation']['budget_exhausted'] for r in rows))
                    for k in KEYS},
        comparisons=[paired(rows, KEYS[i+1], KEYS[i]) for i in (0, 2)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=('plan', 'run', 'report'))
    ap.add_argument('--resources', type=Path, default=ROOT, help='Root containing datasets/ and models/.')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--limit', type=int, help='Run a prefix as a smoke test in a separate output directory.')
    args = ap.parse_args()
    out = args.output.resolve()
    target = out/'manifest.json'
    if args.mode == 'report':
        report(out, read(target)['plan'])
        return
    import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
    resources = args.resources.resolve()
    protocols.ROOT = models.ROOT = resources
    data = resources/'datasets/SpinBench/test.jsonl'
    rows = protocols.load_rows('spinbench')
    plan = row_plan(rows)
    if args.limit is not None:
        assert 0 < args.limit <= len(plan)
        plan = plan[:args.limit]
    sources = (Path(__file__), Path(inspect.getfile(reorder)), Path(inspect.getfile(prepare)),
               Path(inspect.getfile(integrated_gradients)), Path(inspect.getfile(retain_indices)),
               Path(inspect.getfile(explicit_terminal_letter)), Path(inspect.getfile(balanced_permutations)),
               Path(models.__file__), Path(protocols.__file__))
    manifest = dict(plan=plan, resources=str(resources), dataset_sha256=sha(data), budgets=BUDGETS,
        model='Qwen3.5-9B', modeling_sha256=sha(modeling.__file__),
        sources={str(p.relative_to(ROOT)):sha(p) for p in sources})
    manifest = json.loads(json.dumps(manifest))
    if target.exists():
        assert read(target) == manifest, 'Run configuration changed; choose a fresh output directory.'
    else:
        write_json(target, manifest)
    if args.mode == 'plan':
        print(f'Planned {len(plan)} questions.')
        return
    import fcntl
    import torch
    assert torch.cuda.device_count() == 1, 'Expose one GPU using CUDA_VISIBLE_DEVICES.'
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(3)
    with (out/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adapter = models.Qwen()
        checkpoint_decoder_for_attribution(adapter.model.requires_grad_(False))
        env = json.loads(json.dumps(adapter.metadata))
        ep = out/'environment.json'
        if ep.exists():
            assert read(ep) == env
        else:
            write_json(ep, env)
        for j, item in enumerate(plan, 1):
            i = item['row_index']
            path = out/'rows'/f'{i:05d}.json'
            if not path.exists():
                write_json(path, measure(adapter, rows[i], item))
                print(f'{j}/{len(plan)}', flush=True)
        report(out, plan)


if __name__ == '__main__':
    main()
