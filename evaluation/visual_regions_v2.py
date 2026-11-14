"""Per-image grounding with explicit absence and bounded technical retries."""
import hashlib
import json
from pathlib import Path
import re
import time

from evaluation.visual_regions import (CONDITIONS, sha256, write_json, validate_boxes,
    region_token_map, mean_fill, random_indices, ranked_indices, make_crops, review_spec)

PROTOCOL = 'question-object-per-image-reviewed-post-merger-mean-v2'


class TechnicalFailure(ValueError):
    pass


def _strip_trailing_commas(text):
    """Remove delimiter-adjacent commas, never alter quoted string content."""
    result = []
    quoted = escaped = False
    for i, char in enumerate(text):
        if quoted:
            result.append(char)
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            result.append(char)
        elif char == ',':
            after = text[i+1:].lstrip()
            if not after or after[0] not in ']}':
                result.append(char)
        else:
            result.append(char)
    return ''.join(result)


def parse_response(raw):
    """Parse the outer response, never rescue an inner object as the response."""
    fences = re.findall(r'```(?:json)?\s*([\s\S]*?)```', raw, re.I)
    if len(fences) > 1:
        raise TechnicalFailure('Multiple JSON code blocks')
    text = fences[0].strip() if fences else raw.strip()
    start = text.find('{')
    if start < 0:
        raise TechnicalFailure('No outer JSON object')
    text = text[start:]
    cleaned = _strip_trailing_commas(text)
    try:
        value, end = json.JSONDecoder().raw_decode(cleaned)
    except json.JSONDecodeError as exc:
        raise TechnicalFailure(f'Invalid outer JSON: {exc.msg}') from exc
    if not isinstance(value, dict) or re.search(r'[\{\[]', cleaned[end:]):
        raise TechnicalFailure('Ambiguous outer JSON response')
    return value, (['removed_trailing_comma'] if text != cleaned else [])


def object_name(name):
    if not isinstance(name, str) or not name.strip() or len(name) > 160:
        raise TechnicalFailure('Invalid physical object name')
    name = re.sub(r'\s+', ' ', name.replace('_', ' ')).strip()
    if name.lower() in ('viewer', 'camera', 'perspective', 'background', 'image'):
        raise TechnicalFailure(f'Non-object query: {name}')
    if re.search(r'\b(?:view|image|candidate)\s*[A-D0-9]\b', name, re.I):
        raise TechnicalFailure(f'Cross-image label used as object name: {name}')
    if re.search(r'\b[A-D]\b', name):
        raise TechnicalFailure(f'Candidate letter used as object name: {name}')
    return name


def _name_key(name):
    return re.sub(r'[^a-z0-9]', '', re.sub(r'^main\s+', '', object_name(name).lower()))


def normalize_boxes(value, size, required_names=None):
    raw_objects = value.get('objects')
    if not isinstance(raw_objects, list) or not raw_objects or len(raw_objects) > 24:
        raise TechnicalFailure('Expected nonempty physical object boxes')
    repairs = []
    objects = []
    aliases = {_name_key(n): n for n in required_names or []}
    for obj in raw_objects:
        if not isinstance(obj, dict):
            raise TechnicalFailure('Object record must be an object')
        name = object_name(obj.get('name'))
        if required_names is not None:
            key = _name_key(name)
            if key not in aliases:
                raise TechnicalFailure(f'Review changed object identity: {name}')
            name = aliases[key]
        box = obj.get('box')
        while isinstance(box, list) and len(box) == 1 and isinstance(box[0], list):
            box = box[0]
            repairs.append('unwrapped_singleton_box')
        objects.append(dict(name=name, box=box))
    names = list(dict.fromkeys(o['name'] for o in objects))
    try:
        checked = validate_boxes(dict(objects=objects), required_names or names, size)
    except (ValueError, TypeError, KeyError) as exc:
        raise TechnicalFailure(str(exc)) from exc
    return checked, repairs


def query_spec(question, total):
    return dict(content=[dict(type='text',text=(
        'Name ONLY the physical objects explicitly needed to solve this question. Do not solve it. '
        'Return JSON only {"objects":["physical name"]}. Use generic physical names, never image '
        'labels A/B/C/D, View A, viewpoints, viewer or camera. Identity, matching, viewpoint and '
        'rotation candidate questions require ONLY the main subject, using the SAME generic name '
        'in each candidate image. A movement question requires only the moving object. For a '
        'relation between two named objects include both objects. Do not include table, chairs, '
        'bowls or other background items unless specifically required by the question. '
        f'There are {total} images. Question:\n{question}'))])


def locate_spec(image, question, index, total, names):
    prompt = (
        f'This is image {index+1} of {total} in the question below. Inspect ONLY this image. '
        f'Localize ONLY these requested objects: {json.dumps(names)}. '
        'Use the EXACT requested names. Do not add any other objects. '
        'Return one box per requested main subject; ignore other instances in the background. '
        'Do not list a table, chairs, bowls or other scene objects unless requested. '
        'Localize the physical objects needed from THIS image to answer the question, '
        'without solving it or selecting an answer. For identity, rotation and viewpoint candidate '
        'images, localize the main subject using a generic physical name (car, person, cup, etc.). '
        'Candidate/image/view labels A/B/C/D are NOT physical objects; never require objects from '
        'another image to appear in this image. A viewer, camera and a viewing direction are not '
        'objects to localize. For a relation within this image include BOTH participating objects. '
        'Exclude irrelevant background objects. Use tight complete visible boxes including handles '
        'and wheels, clipped to image bounds, excluding cast shadows. Box coordinates refer to this '
        'ORIGINAL image, normalized 0..1000, [left,top,right,bottom], exactly four numbers. '
        'If an object required in this image is genuinely invisible or absent, put its physical '
        'name in missing. Do not invent its position. Return JSON ONLY: '
        '{"objects":[{"name":"physical name","box":[0,0,100,100]}],'
        '"missing":[],"no_relevant_objects":false,"reason":"brief visual evidence"}. '
        'Use objects:[] and no_relevant_objects:true if no relevant physical object is visible. '
        f'Question:\n{question}')
    return dict(content=[dict(type='image',image=image),dict(type='text',text=prompt)])


def visibility_spec(image, question, index, total, missing):
    return dict(content=[dict(type='image',image=image),dict(type='text',text=(
        f'Independently check visible evidence in ORIGINAL image {index+1} of {total}. '
        f'Question: {question}\nThe previous localization reported absent/invisible objects: '
        f'{json.dumps(missing)}. Check their required visibility in THIS image, not other candidate '
        'images. Do not solve the question. Confirm absence only if a required physical object is '
        'genuinely invisible/absent. If any claimed-missing object is visible, or is merely a '
        'candidate label, viewpoint, viewer or object belonging only to another image, return false. '
        'Return JSON ONLY {"missing_confirmed":true/false,"reason":"specific visual evidence"}.'))])


def grounded_objects(adapter, public_sample, output_dir, max_reviews=3, on_phase=None):
    from PIL import Image
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    trace = []
    current_stage = None

    def call(spec, stage, budget, validator):
        nonlocal current_stage
        current_stage = stage
        last_error = None
        previous_raw = ''
        for attempt in range(3):
            if on_phase:
                on_phase(stage)
            content = list(spec['content'])
            if attempt:
                content.append(dict(type='text',text=(
                    f'Correction attempt {attempt+1}. Previous output failed validation: {last_error}. Correct that issue. '
                    'Return one complete JSON object only, with all required fields. Do not '
                    'omit coordinates or invent a missing coordinate. Use ONE tight box per '
                    'requested foreground subject; exclude background instances.')))
            started = time.monotonic()
            raw, info = adapter.generate(dict(spec,content=content), min(1536,budget*(attempt+1)))
            record = dict(stage=stage,attempt=attempt,raw=raw,generation=info,
                          seconds=time.monotonic()-started)
            trace.append(record)
            try:
                if info['budget_exhausted']:
                    raise TechnicalFailure('Generation budget exhausted')
                value, repairs = parse_response(raw)
                checked, extra_repairs = validator(value)
                record.update(validated=True,repairs=repairs+extra_repairs)
                write_json(output_dir/'trace.json',trace)
                return checked
            except (ValueError, TypeError, KeyError) as exc:
                last_error = str(exc)
                previous_raw = raw
                record.update(validated=False,error=last_error)
                write_json(output_dir/'trace.json',trace)
        raise TechnicalFailure(f'{stage}: exhausted 3 technical attempts: {last_error}')

    def check_visibility(value):
        if type(value.get('missing_confirmed')) is not bool or not isinstance(value.get('reason'),str) or not value['reason'].strip():
            raise TechnicalFailure('Missing explicit visibility decision and evidence')
        return value, []

    images = []
    absent = None
    try:
        def check_queries(value):
            names=value.get('objects')
            if not isinstance(names,list) or not 1 <= len(names) <= 6:
                raise TechnicalFailure('Expected 1..6 requested physical names')
            names=list(dict.fromkeys(object_name(n) for n in names))
            if len(names)==1 and not names[0].lower().startswith('main '):
                names=['main '+names[0]]
            return names,[]

        requested=call(query_spec(public_sample['question'],len(public_sample['images'])),
                       'extract_objects',384,check_queries)
        for j,path in enumerate(public_sample['images']):
            image = Image.open(path).convert('RGB')
            folder = output_dir/f'image_{j:02d}'
            folder.mkdir(exist_ok=True)

            def check_locate(value):
                missing = value.get('missing')
                none = value.get('no_relevant_objects')
                if not isinstance(missing,list) or type(none) is not bool or not isinstance(value.get('objects'),list):
                    raise TechnicalFailure('Localization lacks objects, missing or boolean no_relevant_objects')
                missing = [object_name(n) for n in missing]
                if missing or none:
                    if none and value['objects']:
                        raise TechnicalFailure('Objects supplied with no_relevant_objects=true')
                    return dict(absence=True,missing=missing,reason=value.get('reason','')), []
                checked, repairs = normalize_boxes(value,image.size,requested)
                if len(checked)>len(requested):
                    raise TechnicalFailure('Background or duplicate subject boxes; one box per requested main subject')
                return dict(absence=False,objects=checked), repairs

            localized = call(locate_spec(image,public_sample['question'],j,len(public_sample['images']),requested),
                f'extract_locate_image_{j}',768,check_locate)
            if localized['absence']:
                visibility = call(visibility_spec(image,public_sample['question'],j,len(public_sample['images']),localized['missing']),
                    f'confirm_absence_image_{j}',384,check_visibility)
                if visibility['missing_confirmed']:
                    absent = dict(image_index=j,missing=localized['missing'],reason=visibility['reason'])
                    break
                # The absence claim was disproved. A new localization must succeed.
                localized = call(locate_spec(image,public_sample['question'],j,len(public_sample['images']),requested),
                    f'relocate_image_{j}',768,check_locate)
                if localized['absence']:
                    raise TechnicalFailure('Repeated absence claim contradicted by visibility review')
            objects = localized['objects']
            names = list(dict.fromkeys(o['name'] for o in objects))
            accepted = False
            for iteration in range(max_reviews):
                crops,paths = make_crops(image,objects,folder,iteration)

                def check_review(value):
                    if type(value.get('accepted')) is not bool:
                        raise TechnicalFailure('Review lacks boolean acceptance')
                    if not isinstance(value.get('reason'),str) or not value['reason'].strip():
                        raise TechnicalFailure('Review lacks visual evidence')
                    if value['accepted']:
                        if value.get('objects'):
                            raise TechnicalFailure('Review accepts while also changing boxes')
                        return value, []
                    checked, repairs = normalize_boxes(value,image.size,names)
                    if len(checked)>len(names):
                        raise TechnicalFailure('Review added unrequested background instances')
                    return dict(value,corrected_objects=checked), repairs

                spec=review_spec(image,objects,crops,names)
                spec['content'][0]['text'] += (
                    ' Only the named MAIN subject(s) are requested. Ignore other background '
                    'instances. Do not add background cars, table, bowls or chairs unless '
                    'explicitly named. Keep one box per requested foreground subject.')
                response = call(spec,
                    f'review_image_{j}_round_{iteration}',768,check_review)
                trace[-1].update(crop_paths=paths,current_objects=objects)
                write_json(output_dir/'trace.json',trace)
                if response['accepted']:
                    accepted = True
                    break
                objects = response['corrected_objects']
            if not accepted:
                raise TechnicalFailure(f'Image {j}: not confirmed within review limit')
            images.append(dict(image_index=j,path=str(path),sha256=sha256(path),
                original_size=list(image.size),objects=objects,confirmed=True,reviews=iteration+1,
                method='per-image question-conditioned grounding and crop review v2'))
        if absent is not None:
            result = dict(status='not_visible',absence_evidence=absent,images=images,
                fallback='original full-image inference; required object absence visually confirmed')
        else:
            result = dict(status='confirmed',images=images,
                object_names=list(dict.fromkeys(o['name'] for im in images for o in im['objects'])))
    except TechnicalFailure as exc:
        result = dict(status='technical_failure',error=str(exc),failed_stage=current_stage,images=images,
            fallback='original full-image inference for safety; report separately from absence')
    result.update(row_index=public_sample['row_index'],label_access=False,self_review=True,
        selection_model='Qwen3.5-9B',protocol=PROTOCOL,
        public_sample_sha256=hashlib.sha256(json.dumps(public_sample,sort_keys=True).encode()).hexdigest(),
        trace_sha256=sha256(output_dir/'trace.json'))
    write_json(output_dir/'selection.json',result)
    return result
