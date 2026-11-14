"""Run a full benchmark with the existing post-vision feature shuffle hook."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['cv_bench', 'mmvp'], required=True)
    parser.add_argument('--variant', choices=['baseline', 'shuffle'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-index', type=int, default=0)
    parser.add_argument('--end-index', type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['SHUFFLE_LLM_INPUT_TOKENS'] = '0'
    os.environ['SHUFFLE_IMAGE_PATCH_TOKENS'] = str(int(args.variant == 'shuffle'))
    os.environ['SHUFFLE_IMAGE_PATCH_TOKENS_SEED'] = '20261101'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    from evaluation import models, protocols

    # An explicit experimental protocol: preserve native prompts and scoring,
    # but match the retained SpinBench experiment's 128-token generation cap.
    protocols.BUDGETS[args.task] = 128
    protocols.PROTOCOL_VERSION = 'post-vision-feature-shuffle-128-v1'
    native_qwen = models.Qwen
    diagnostics = {'variant': args.variant, 'calls': 0, 'images': 0,
                   'changed_images': 0, 'verified_feature_multisets': 0,
                   'examples': []}

    class AuditedQwen(native_qwen):
        def __init__(self):
            super().__init__()
            self.metadata.update({
                'experiment_runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'shuffle_seed': 20261101, 'max_new_tokens': 128,
                'intervention': 'per-image pooler_output token permutation after vision encoder and merger',
                'start_index': args.start_index,
                'shuffle_rng_prefix_replayed': args.start_index if args.variant == 'shuffle' else 0,
            })
            if args.start_index and args.variant == 'shuffle':
                # Replay only RNG draws for earlier images. This preserves the
                # exact permutations of an unsharded sequential run, without
                # paying for earlier vision/LM forward passes.
                hook = self.model.model.get_image_features.__func__
                closure = dict(zip(hook.__code__.co_freevars,
                                   (cell.cell_contents for cell in hook.__closure__)))
                generator = closure['generator']
                rows = protocols.load_rows(args.task)
                patch = self.processor.image_processor.patch_size
                merge = self.processor.image_processor.merge_size
                for row in rows[:args.start_index]:
                    spec = protocols.sample(args.task, row)
                    messages = [{'role': 'user', 'content': spec['content']}]
                    images, _, _ = self.process_vision_info(messages,
                        image_patch_size=patch, return_video_kwargs=True,
                        return_video_metadata=True)
                    for img in images:
                        assert img.width % (patch * merge) == 0
                        assert img.height % (patch * merge) == 0
                        count = (img.width // patch) * (img.height // patch) // merge**2
                        torch.randperm(count, generator=generator)
                print(f'Replayed shuffle RNG prefix: {args.start_index} rows', flush=True)
            captured = {}
            def capture(module, inputs, output):
                captured['features'] = output.pooler_output
            self.model.model.visual.register_forward_hook(capture)
            get_features = self.model.model.get_image_features

            def checked_features(pixel_values, image_grid_thw=None, **kwargs):
                output = get_features(pixel_values, image_grid_thw=image_grid_thw, **kwargs)
                before = captured.pop('features')
                offset = 0
                diagnostics['calls'] += 1
                for features in output.pooler_output:
                    original = before[offset:offset + len(features)]
                    offset += len(features)
                    changed = not torch.equal(original, features)
                    diagnostics['images'] += 1
                    diagnostics['changed_images'] += int(changed)
                    # Verify actual execution, not just an environment flag.
                    # Sorting every coordinate checks its exact multiset.
                    if diagnostics['images'] <= 3:
                        preserved = torch.equal(original.sort(dim=0).values,
                                                features.sort(dim=0).values)
                        assert preserved, 'Feature values changed, not just token order'
                        assert changed == (args.variant == 'shuffle' and len(features) > 1)
                        diagnostics['verified_feature_multisets'] += 1
                        diagnostics['examples'].append({'tokens': len(features),
                            'order_changed': changed, 'coordinate_multisets_preserved': preserved})
                        (args.output / 'intervention_check.json').write_text(
                            json.dumps(diagnostics, indent=2) + '\n')
                return output
            self.model.model.get_image_features = checked_features

    models.Qwen = AuditedQwen
    sys.argv = [str(ROOT / 'scripts/run_official_evaluation.py'),
                '--model', 'qwen3_5', '--task', args.task, '--output', str(args.output)]
    if args.start_index or args.end_index is not None:
        end = args.end_index if args.end_index is not None else len(protocols.load_rows(args.task))
        sys.argv += ['--indices', ','.join(map(str, range(args.start_index, end)))]
    try:
        runpy.run_path(sys.argv[0], run_name='__main__')
        summary = json.loads((args.output / 'summary.json').read_text())
        if summary.get('complete'):
            progress_path = args.output / 'progress.json'
            progress = json.loads(progress_path.read_text())
            progress['status'] = 'complete'
            progress_path.write_text(json.dumps(progress, indent=2) + '\n')
    finally:
        (args.output / 'intervention_check.json').write_text(
            json.dumps(diagnostics, indent=2) + '\n')


if __name__ == '__main__':
    main()
