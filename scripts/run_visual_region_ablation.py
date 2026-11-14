"""Audit reviewed image regions, save post-merger features, and mean-fill other tokens."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def region_indices(grid, merge, size, objects):
    """All merged cells with positive-area box overlap; t/y/x row-major order."""
    t, h, w = map(int, grid)
    assert t == 1 and h % merge == 0 and w % merge == 0
    gh, gw = h // merge, w // merge
    width, height = size
    boxes = [obj['box_xyxy'] for obj in objects]
    for x0, y0, x1, y1 in boxes:
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
    ids, cells = [], []
    for y in range(gh):
        for x in range(gw):
            cell = [x * width / gw, y * height / gh,
                    (x + 1) * width / gw, (y + 1) * height / gh]
            if any(min(cell[2], b[2]) > max(cell[0], b[0]) and
                   min(cell[3], b[3]) > max(cell[1], b[1]) for b in boxes):
                ids.append(y * gw + x)
                cells.append(cell)
    assert ids, 'No reviewed object overlaps a token'
    return ids, cells, [gh, gw]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument('--threads', type=int, default=16)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(TOKENIZERS_PARALLELISM='false', SHUFFLE_LLM_INPUT_TOKENS='0',
                      SHUFFLE_IMAGE_PATCH_TOKENS='0')
    import torch
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from qwen_vl_utils import process_vision_info
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample, score
    from scripts.run_visual_ig_ablation import prepare
    torch.set_num_threads(args.threads)
    annotations = json.loads(args.annotations.read_text())
    rows = load_rows('spinbench')
    # Selection files intentionally exclude answers and answer-bearing metadata.
    assert annotations['label_access'] is False
    cfg = dict(protocol='reviewed-object-box-post-merger-mean-v1',
               annotation_sha256=digest(args.annotations), model='Qwen3.5-9B',
               device=args.device, budget=128, do_sample=False, enable_thinking=False,
               mapping='row-major merged cells with any positive box overlap; resize-only',
               mean='per-image original features, FP32 reduction cast to BF16',
               controls=['full', 'region', 'random_matched'], random_seed=20261103,
               source_sha256={str(f.relative_to(ROOT)):digest(f) for f in
                   [Path(__file__), ROOT/'evaluation/models.py', ROOT/'evaluation/protocols.py',
                    ROOT/'scripts/run_visual_ig_ablation.py']},
               dataset_sha256=digest(ROOT/'datasets/SpinBench/test.jsonl'))
    config_path = args.output/'config.json'
    if config_path.exists():
        assert json.loads(config_path.read_text()) == cfg, 'Experiment configuration changed'
    else:
        write_json(config_path, cfg)
    adapter = Qwen.__new__(Qwen)
    adapter.processor = AutoProcessor.from_pretrained(str(ROOT/'models/Qwen3.5-9B'), local_files_only=True)
    adapter.process_vision_info = process_vision_info
    adapter.torch = torch
    adapter.device = torch.device('cpu' if args.audit_only else ('cuda:0' if args.device == 'cuda' else 'cpu'))
    audits = []
    prepared = []
    for entry in annotations['rows']:
        index = entry['row_index']
        row = rows[index]
        assert entry['question_sha256'] == hashlib.sha256(row['problem'].encode()).hexdigest()
        assert len(entry['images']) == len(row['images'])
        spec = sample('spinbench', row)
        inputs = prepare(adapter, spec)
        merge = adapter.processor.image_processor.merge_size
        images = []
        for j, annotation in enumerate(entry['images']):
            path = ROOT/'datasets/SpinBench'/row['images'][j]
            assert annotation['path'] == row['images'][j] and annotation['sha256'] == digest(path)
            assert len(annotation['reviews']) >= 2 and annotation['confirmed']
            im = Image.open(path).convert('RGB')
            grid = inputs.image_grid_thw[j].tolist()
            ids, cells, merged = region_indices(grid, merge, im.size, annotation['objects'])
            check = dict(image_index=j, path=str(path), original_size=list(im.size),
                         image_grid_thw=grid, merged_grid_hw=merged, tokens=merged[0]*merged[1],
                         retained=len(ids), kept_indices=ids, token_boxes_xyxy=cells,
                         objects=annotation['objects'], reviews=annotation['reviews'])
            overlay = im.resize((600,600))
            draw = ImageDraw.Draw(overlay)
            for cell in cells:
                draw.rectangle([cell[0]*3,cell[1]*3,cell[2]*3,cell[3]*3],outline='lime',width=1)
            for obj in annotation['objects']:
                b = obj['box_xyxy']
                draw.rectangle([v*3 for v in b],outline='red',width=3)
                draw.text((b[0]*3,b[1]*3),obj['name'],fill='red')
            overlay.save(args.output/f'{index:05d}_{j}_token_map.png')
            images.append(check)
        audit = dict(row_index=index, question=row['problem'], images=images)
        write_json(args.output/f'{index:05d}_mapping.json', audit)
        audits.append(audit)
        prepared.append((index,spec,inputs,images))
    write_json(args.output/'mapping_audit.json', audits)
    if args.audit_only:
        print('Mapping audit complete', flush=True)
        return
    adapter.model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(ROOT/'models/Qwen3.5-9B'), dtype=torch.bfloat16,
        device_map=str(adapter.device), attn_implementation='sdpa', local_files_only=True).eval()
    write_json(args.output/'environment.json',dict(torch=torch.__version__,threads=args.threads,
        dtype='bfloat16',device=str(adapter.device)))
    predictions_path = args.output/'predictions.jsonl'
    prior = [json.loads(s) for s in predictions_path.read_text().splitlines()] if predictions_path.exists() else []
    done = {(r['row_index'],r['condition']) for r in prior}
    assert len(done) == len(prior)
    records = list(prior)
    for index,spec,inputs,images in prepared:
        if all((index,c) in done for c in cfg['controls']):
            continue
        write_json(args.output/'progress.json',dict(status='running',row_index=index,phase='encoding'))
        with torch.inference_mode():
            encoded = adapter.model.model.get_image_features(inputs.pixel_values,inputs.image_grid_thw,return_dict=True)
            features = tuple(x.detach() for x in encoded.pooler_output)
        assert len(features) == len(images)
        image_mask = (inputs.input_ids[0] == adapter.model.config.image_token_id).nonzero().flatten()
        assert len(image_mask) == sum(len(x) for x in features)
        offset = 0
        artifact = []
        for x,audit in zip(features,images):
            assert len(x) == audit['tokens'] and x.ndim == 2
            ids = torch.tensor(audit['kept_indices'],device=x.device)
            positions = image_mask[offset:offset+len(x)]
            artifact.append(dict(original_features=x.cpu(),kept_features=x[ids].cpu(),
                kept_indices=ids.cpu(),mean=x.float().mean(0).to(x.dtype).cpu(),
                input_positions=positions.cpu(),kept_input_positions=positions[ids].cpu(),
                image_grid_thw=audit['image_grid_thw']))
            audit['kept_input_positions'] = positions[ids].tolist()
            offset += len(x)
        token_path=args.output/f'{index:05d}_tokens.pt'
        torch.save(artifact,token_path)
        write_json(args.output/f'{index:05d}_mapping.json',dict(row_index=index,images=images))
        original_get = adapter.model.model.get_image_features
        for condition in cfg['controls']:
            if (index,condition) in done:
                continue
            changed,checks=[],[]
            for j,(x,audit) in enumerate(zip(features,images)):
                selected = audit['kept_indices'] if condition=='region' else (
                    list(range(len(x))) if condition=='full' else
                    sorted(random.Random(20261103+index*100+j).sample(range(len(x)),audit['retained'])))
                mask=torch.zeros(len(x),dtype=torch.bool,device=x.device)
                mask[selected]=True
                mean=x.float().mean(0).to(x.dtype)
                z=mean.expand_as(x).clone();z[mask]=x[mask]
                assert torch.equal(z[mask],x[mask]) and torch.equal(z[~mask],mean.expand_as(x)[~mask])
                changed.append(z)
                checks.append(dict(tokens=len(x),retained=len(selected),kept_indices=selected,
                    retained_unchanged=True,others_equal_original_mean=True))
            calls=[0]
            def replaced(pixel_values,image_grid_thw=None,**kwargs):
                calls[0]+=1
                assert image_grid_thw.tolist()==inputs.image_grid_thw.tolist()
                return BaseModelOutputWithPooling(pooler_output=tuple(changed))
            adapter.model.model.get_image_features=replaced
            write_json(args.output/'progress.json',dict(status='running',row_index=index,phase=condition))
            started=time.monotonic()
            try:
                prediction,generation=adapter.generate(spec,128)
            finally:
                adapter.model.model.get_image_features=original_get
            assert calls[0]==1
            record=dict(row_index=index,condition=condition,prediction=prediction,
                score=score('spinbench',rows[index],prediction),generation=generation,
                checks=checks,token_artifact_sha256=digest(token_path),seconds=time.monotonic()-started)
            with predictions_path.open('a') as handle:
                handle.write(json.dumps(record,ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno())
            records.append(record)
            print(json.dumps(record,ensure_ascii=False),flush=True)
    summary={c:dict(n=sum(r['condition']==c for r in records),
        correct=sum(r['score']['correct'] for r in records if r['condition']==c)) for c in cfg['controls']}
    write_json(args.output/'summary.json',summary)
    write_json(args.output/'progress.json',dict(status='complete',summary=summary))


if __name__=='__main__':
    main()
