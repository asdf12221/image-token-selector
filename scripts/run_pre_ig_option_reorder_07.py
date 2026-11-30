"""Resume the frozen-mask experiment with the same model on GPUs 0 and 7."""
import os
from pathlib import Path
import sys

import run_pre_ig_option_reorder as run


def device_map():
    lm = 'model.language_model'
    return {'model.visual':0, f'{lm}.embed_tokens':0, f'{lm}.rotary_emb':0, f'{lm}.norm':1,
            'lm_head':1, **{f'{lm}.layers.{i}': int(i >= 16) for i in range(32)}}


def load_runtime():
    # Use the original loader, with its CUDA-count assertion adapted to 2 devices.
    from unittest.mock import patch
    import torch
    import evaluation.models as models
    import evaluation.protocols as p
    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from types import SimpleNamespace
    import json
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0', SHUFFLE_IMAGE_PATCH_TOKENS='0', TOKENIZERS_PARALLELISM='false')
    torch.set_num_threads(3)
    assert torch.cuda.device_count() == 2
    models.ROOT = p.ROOT = run.RESOURCE
    pretrained = Qwen3_5ForConditionalGeneration.from_pretrained

    def load(*args, **kwargs):
        kwargs.pop('max_memory', None)
        return pretrained(*args, **dict(kwargs, device_map=device_map()))
    with patch.object(Qwen3_5ForConditionalGeneration, 'from_pretrained', new=load):
        adapter = models.Qwen()
    model = adapter.model.requires_grad_(False)
    assert model.hf_device_map == device_map()
    assert all(param.is_cuda for param in model.parameters())
    assert {param.device.index for param in model.parameters()} == {0, 1}
    old = run.read(run.HISTORY/'environment_0.json')
    current = json.loads(json.dumps(adapter.metadata))
    assert {k:v for k,v in current.items() if k!='device_map'} == {k:v for k,v in old.items() if k!='device_map'}
    run.write_json(run.OUT/'environment-07.json', dict(adapter=adapter.metadata, physical_gpus=[0, 7],
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        gpu_names=[torch.cuda.get_device_name(i) for i in range(2)], pid=os.getpid()))
    return SimpleNamespace(torch=torch, p=p, payload=BaseModelOutputWithPooling, adapter=adapter,
                           model=model, rows=p.load_rows('spinbench'))


def worker():
    import fcntl
    with (run.OUT/'model-parallel.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = run.read(run.OUT/'manifest.json')
        for s, digest in manifest['sources'].items():
            assert run.sha(run.ROOT/s) == digest, s
        plan = manifest['plan']
        def dest(item):
            return run.OUT/'rows'/f'{item["row_index"]:05d}.json'
        done = sum(dest(item).exists() for item in plan)
        source = Path(__file__).resolve()
        snap = run.OUT/'source/scripts'/source.name
        snap.write_bytes(source.read_bytes())
        run.write_json(run.OUT/'migration-07.json', dict(physical_gpus=[0,7], device_map=device_map(),
            original_manifest_sha256=run.sha(run.OUT/'manifest.json'), runner_sha256=run.sha(source),
            retained_rows=[item['row_index'] for item in plan if dest(item).exists()], pid=os.getpid()))
        def progress(i, phase, budget=None):
            run.write_json(run.OUT/'progress.json', dict(row=i, phase=phase, budget=budget,
                physical_gpus=[0,7], pid=os.getpid(), completed=done, expected=len(plan)))
        progress(None, 'loading')
        rt = load_runtime()
        for item in plan:
            if dest(item).exists():
                continue
            i = item['row_index']
            progress(i, 'encoding')
            record = run.evaluate(rt, item, progress)
            run.write_json(dest(item), dict(record, physical_gpus=[0,7]))
            done += 1
            print(f'{done}/{len(plan)} row {i} done', flush=True)
        progress(None, 'done')
    run.report()


if __name__ == '__main__':
    worker()
