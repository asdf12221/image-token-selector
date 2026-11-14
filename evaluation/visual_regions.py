"""Question-conditioned object grounding and audited post-merger token masks.

Grounding functions accept only public questions/images, never answer labels.
Coordinates are normalized to [0, 1000] during grounding, then saved in pixels.
"""
import hashlib
import json
import math
import random
from pathlib import Path


PROTOCOL = 'question-object-reviewed-post-merger-mean-v1'
CONDITIONS = ('full', 'region', 'random_matched', 'model_ig_matched', 'gold_ig_matched')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def parse_json_object(text):
    """Allow surrounding prose/fences, but reject multiple ambiguous JSON objects."""
    decoder = json.JSONDecoder()
    found = []
    for i, char in enumerate(text):
        if char != '{':
            continue
        try:
            value, end = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and not any(start <= i < stop for start, stop, _ in found):
            found.append((i, i + end, value))
    if len(found) != 1:
        raise ValueError('Expected exactly one JSON object')
    return found[0][2]


def validate_queries(value):
    names = value.get('objects')
    if not isinstance(names, list) or not 1 <= len(names) <= 12:
        raise ValueError('Expected 1..12 object descriptions')
    if any(not isinstance(n, str) or not n.strip() or len(n) > 160 for n in names):
        raise ValueError('Invalid object description')
    names = [n.strip() for n in names]
    if len(set(n.lower() for n in names)) != len(names):
        raise ValueError('Duplicate object descriptions')
    return names


def validate_boxes(value, names, size):
    objects = value.get('objects')
    if not isinstance(objects, list) or not objects or len(objects) > 24:
        raise ValueError('Expected visible object boxes')
    width, height = size
    result = []
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError('Object records must be JSON objects')
        name, box = obj.get('name'), obj.get('box')
        if name not in names or not isinstance(box, list) or len(box) != 4:
            raise ValueError('Unknown object or invalid box')
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
            raise ValueError('Box coordinates must be finite numbers')
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
            raise ValueError('Box outside normalized image bounds')
        result.append({'name': name, 'box_1000': box,
                       'box_xyxy': [x0*width/1000, y0*height/1000,
                                    x1*width/1000, y1*height/1000]})
    if set(obj['name'] for obj in result) != set(names):
        raise ValueError('Not all requested objects have visible confirmed boxes')
    return result


def region_token_map(grid, merge, size, objects):
    """Map positive-area box intersections to final t/y/x row-major tokens.

    Qwen's pre-merger patch order groups m*m patches per cell. Merger output
    enumerates these cells in row-major order. Current benchmark uses t=1.
    Image preprocessing is resize-only; use ratios to invert the actual resize.
    """
    t, h, w = map(int, grid)
    if t != 1 or h <= 0 or w <= 0 or h % merge or w % merge:
        raise ValueError('Expected a divisible, single-image grid')
    height, width = h//merge, w//merge
    original_w, original_h = size
    if original_w <= 0 or original_h <= 0:
        raise ValueError('Invalid original image size')
    per_object, all_ids = [], set()
    for obj in objects:
        x0, y0, x1, y1 = obj['box_xyxy']
        if not (0 <= x0 < x1 <= original_w and 0 <= y0 < y1 <= original_h):
            raise ValueError('Object box outside original image')
        ids = []
        for row in range(height):
            for col in range(width):
                cell = [col*original_w/width, row*original_h/height,
                        (col+1)*original_w/width, (row+1)*original_h/height]
                if min(x1, cell[2]) > max(x0, cell[0]) and min(y1, cell[3]) > max(y0, cell[1]):
                    ids.append(row*width+col)
        all_ids.update(ids)
        per_object.append(dict(obj, token_indices=ids))
    ids = sorted(all_ids)
    if not ids:
        raise ValueError('Confirmed objects overlap no token')
    cells = [[(i%width)*original_w/width, (i//width)*original_h/height,
              (i%width+1)*original_w/width, (i//width+1)*original_h/height] for i in ids]
    return dict(image_grid_thw=list(grid), merged_grid_hw=[height,width],
                tokens=height*width, retained=len(ids), kept_indices=ids,
                token_boxes_xyxy=cells, objects=per_object)


def random_indices(n, k, row_index, image_index, seed=20261103):
    local_seed = int.from_bytes(hashlib.sha256(
        f'{seed}:{row_index}:{image_index}'.encode()).digest()[:8], 'big')
    return sorted(random.Random(local_seed).sample(range(n), k))


def ranked_indices(scores, k):
    if not all(math.isfinite(v) for v in scores) or not 0 <= k <= len(scores):
        raise ValueError('Invalid attribution scores or budget')
    return sorted(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k])


def mean_fill(features, kept_indices):
    import torch
    if features.ndim != 2 or len(set(kept_indices)) != len(kept_indices):
        raise ValueError('Invalid feature shape or duplicate token indices')
    if any(not 0 <= i < len(features) for i in kept_indices):
        raise ValueError('Token index outside image')
    mask = torch.zeros(len(features), dtype=torch.bool, device=features.device)
    mask[kept_indices] = True
    mean = features.float().mean(0).to(features.dtype)
    changed = mean.expand_as(features).clone()
    changed[mask] = features[mask]
    assert torch.equal(changed[mask], features[mask])
    assert torch.equal(changed[~mask], mean.expand_as(features)[~mask])
    return changed, mean, dict(tokens=len(features),retained=len(kept_indices),
        kept_indices=list(kept_indices), retained_unchanged=True, others_equal_original_mean=True)


def query_spec(question, image_count):
    prompt = (
        'Extract the physical objects that must be inspected to solve the image question below. '
        'Do not solve the question and do not select an answer. Include all objects participating '
        'in a comparison or spatial relation. For identity, viewpoint, or rotation questions, '
        'describe the main subject generically so it applies to every candidate image '
        '(e.g. "main car", "main face", "main foreground object"). '
        'Exclude background scenery unless the question explicitly requires it. '
        'Return only JSON {"objects":["object description", ...]}. '
        f'There are {image_count} images. Question:\n{question}')
    return {'content':[{'type':'text','text':prompt}]}


def locate_spec(image, names):
    prompt = (
        'Locate all visible instances of the requested physical objects in this image. '
        'Return tight boxes around the full visible extent, including handles, lids, wheels '
        'and protrusions that belong to the object. Clip at the image boundary. '
        'Do not include long cast shadows. Do not answer any spatial or multiple-choice question. '
        'Coordinates are normalized 0..1000 relative to THIS full image; '
        'box format is [left,top,right,bottom]. Use the exact requested names. '
        'Return only JSON {"objects":[{"name":"...","box":[x0,y0,x1,y1]}],'
        '"missing":["requested name with no visible instance"]}. '
        'If no requested object is visible, return an empty objects list. '
        f'Requested names: {json.dumps(names)}')
    return {'content':[{'type':'image','image':image},{'type':'text','text':prompt}]}


def review_spec(image, objects, crops, names):
    content = [{'type':'text','text':
        'Review object localization using the full original image and magnified crops. '
        'Verify identity, visible extent, and that no requested visible object instance was omitted. '
        'Do not solve the benchmark question. The first image is the ORIGINAL. '
        'All coordinates below refer to the ORIGINAL, normalized to 0..1000. '
        'Later images are padded magnified crops, used only to inspect boundaries and identity.'},
        {'type':'image','image':image}]
    for obj, crop in zip(objects,crops):
        content += [{'type':'text','text':f'Crop of {obj["name"]}; original box {obj["box_1000"]}.'},
                    {'type':'image','image':crop}]
    content.append({'type':'text','text':
        'Requested names: '+json.dumps(names)+'. Current ORIGINAL boxes: '+json.dumps(
            [{'name':o['name'],'box':o['box_1000']} for o in objects])+'. '
        'If every box and visible requested instance is correct, return only '
        '{"accepted":true,"reason":"brief visual evidence"}. '
        'Otherwise return {"accepted":false,"reason":"specific problem",'
        '"objects":[{"name":"exact requested name","box":[left,top,right,bottom]}]}. '
        'For corrections provide the complete corrected box set in ORIGINAL coordinates. '
        'Use an empty objects list if localization cannot be established.'})
    return {'content':content}


def make_crops(image, objects, output_dir, round_index):
    from PIL import Image
    crops = []
    paths = []
    width,height = image.size
    for i,obj in enumerate(objects):
        x0,y0,x1,y1=obj['box_xyxy']
        pad_x,pad_y=max(4,(x1-x0)*.15),max(4,(y1-y0)*.15)
        crop=image.crop((max(0,math.floor(x0-pad_x)),max(0,math.floor(y0-pad_y)),
                         min(width,math.ceil(x1+pad_x)),min(height,math.ceil(y1+pad_y))))
        scale=min(4,384/max(crop.size))
        crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
        path=Path(output_dir)/f'review_{round_index:02d}_crop_{i:02d}.png'
        crop.save(path)
        crops.append(crop);paths.append(str(path))
    return crops,paths


def grounded_objects(adapter, public_sample, output_dir, max_reviews=3, on_phase=None):
    """Select once, then freeze boxes before any baseline/IG/answer evaluation.

    Errors fail the whole row. The runner evaluates that row with full original
    features as an explicit fallback and reports failure coverage separately.
    """
    from PIL import Image
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    trace=[]

    def call(spec, stage, budget):
        import time
        if on_phase:
            on_phase(stage)
        started=time.monotonic()
        raw,info=adapter.generate(spec,budget)
        trace.append(dict(stage=stage,raw=raw,generation=info,seconds=time.monotonic()-started))
        write_json(output_dir/'trace.json',trace)
        if info['budget_exhausted']:
            raise ValueError(f'{stage}: generation budget exhausted')
        return parse_json_object(raw)

    try:
        names=validate_queries(call(query_spec(public_sample['question'],len(public_sample['images'])),
                                    'extract_objects',384))
        images=[]
        for j,path in enumerate(public_sample['images']):
            image=Image.open(path).convert('RGB')
            folder=output_dir/f'image_{j:02d}';folder.mkdir(exist_ok=True)
            objects=validate_boxes(call(locate_spec(image,names),f'locate_image_{j}',768),names,image.size)
            accepted=False
            for iteration in range(max_reviews):
                crops,paths=make_crops(image,objects,folder,iteration)
                response=call(review_spec(image,objects,crops,names),f'review_image_{j}_round_{iteration}',768)
                trace[-1].update(crop_paths=paths,current_objects=objects)
                write_json(output_dir/'trace.json',trace)
                if response.get('accepted') is True:
                    if response.get('objects'):
                        raise ValueError('Review accepted boxes while also changing them')
                    accepted=True
                    break
                if response.get('accepted') is not False:
                    raise ValueError('Review lacks a boolean acceptance decision')
                objects=validate_boxes(response,names,image.size)
            if not accepted:
                raise ValueError(f'Image {j}: not confirmed within review limit')
            images.append(dict(image_index=j,path=str(path),sha256=sha256(path),
                original_size=list(image.size),objects=objects,confirmed=True,
                reviews=iteration+1,method='Qwen3.5-9B self-grounding and crop review'))
        result=dict(status='confirmed',label_access=False,object_names=names,images=images,
                    selection_model='Qwen3.5-9B',self_review=True)
    except (ValueError,KeyError,TypeError) as exc:
        result=dict(status='failed',label_access=False,error=str(exc),
                    fallback='full original visual features for the whole row',self_review=True)
    result.update(row_index=public_sample['row_index'],
        public_sample_sha256=hashlib.sha256(json.dumps(public_sample,sort_keys=True).encode()).hexdigest(),
        trace_sha256=sha256(output_dir/'trace.json'))
    write_json(output_dir/'selection.json',result)
    return result
