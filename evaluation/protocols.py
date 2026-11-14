"""Benchmark inputs and scores. Reference implementations are kept on disk.

Model loading and GPU allocation never change these protocols to fit memory.
"""
import ast
import base64
import csv
from collections import defaultdict
from functools import lru_cache
import importlib.util
import io
import json
from pathlib import Path
import re
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "evaluation/reference/lmms"
THIRD = ROOT / "third_party"
PROTOCOL_VERSION = "official-aligned-v1"
TASKS = ["vsibench", "cv_bench", "mmvp", "blink", "embspatial", "mmsi_bench",
         "3dsrbench", "multihopspatial", "spinbench", "mindcube_tinybench",
         "ssi_bench", "spacecast", "perceptionbench", "spatialqa"]
# Reference budgets where available; native adapter budgets otherwise (see audit).
BUDGETS = {"vsibench": 16, "cv_bench": 1024, "mmvp": 16, "blink": 1024,
           "embspatial": 1024, "mmsi_bench": 2048, "3dsrbench": 4096,
           "multihopspatial": 512, "spinbench": 128, "mindcube_tinybench": 4096,
           "ssi_bench": 32768, "spacecast": 3072, "perceptionbench": 65536,
           "spatialqa": 32768}


@lru_cache(None)
def module(name):
    if name == "vsibench":
        path = ROOT / "evaluation/reference/vsi_helpers.py"
    elif name == "ssi_prompts":
        path = THIRD / "SSI-Bench/vlmeval/dataset/ssi_bench_assets/prompts.py"
    elif name == "ssi_helpers":
        path = ROOT / "evaluation/reference/ssi_helpers.py"
    else:
        path = REF / name / "utils.py"
    spec = importlib.util.spec_from_file_location("evaluation_reference_" + name, path)
    result = importlib.util.module_from_spec(spec)
    if name=='blink':
        # The upstream import only reads YAML, but imports the entire modern
        # datasets stack. Preserve its data without coupling the two environments.
        import yaml
        def defaults(filename):
            lines=(Path(filename).parent/'_default_template_yaml').read_text().splitlines()
            return yaml.safe_load('\n'.join(x for x in lines if '!function' not in x))
        result.load_default_template_yaml=defaults
        tree=ast.parse(path.read_text())
        tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='lmms_eval.tasks._task_utils.default_template_yaml')]
        exec(compile(tree,str(path),'exec'),result.__dict__)
    else:
        spec.loader.exec_module(result)
    return result


def jsonl(path):
    with Path(path).open() as f:
        return [json.loads(x) for x in f if x.strip()]


def parquet(paths):
    import pyarrow.parquet as pq
    out = []
    for p in sorted(paths):
        rows = pq.read_table(p).to_pylist()
        if "BLINK" in str(p):
            for row in rows:
                row.setdefault("sub_task", p.parent.name)
        out.extend(rows)
    return out


def load_rows(task):
    d = ROOT / "datasets"
    if task == "vsibench": return jsonl(d / "VSI-Bench/test.jsonl")
    if task == "spinbench": return jsonl(d / "SpinBench/test.jsonl")
    if task == "perceptionbench": return jsonl(d / "PerceptionBench/PerceptionBench.jsonl")
    if task == "spatialqa": return json.loads((d / "SpatiaLQA/annotation/batch_all/annotation_all.json").read_text())
    if task == "mindcube_tinybench": return jsonl(d / "MindCube/prompts/MindCube_tinybench_raw_qa.jsonl")
    if task == "embspatial": return json.loads((d / 'EmbSpatial-Bench/embspatial_bench.json').read_text())
    if task == "3dsrbench":
        # The circular TSV is required to actually measure circular consistency.
        csv.field_size_limit(1024**3)
        with (d / "3DSRBench/3dsrbench_v1_vlmevalkit_circular.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        by_index = {str(r["index"]): r["image"] for r in rows if r.get("image")}
        for r in rows:
            for option in "ABCD":
                if r.get(option)=="": r[option]=None
            value = r.get("image")
            visited = set()
            while value in by_index and len(str(value)) < 64:
                if value in visited: raise ValueError("Circular image reference")
                visited.add(value); value = by_index[value]
            r["image"] = value
        return rows
    folders = {"cv_bench": "CV-Bench", "blink": "BLINK", "embspatial": "EmbSpatial-Bench",
               "mmsi_bench": "MMSI-Bench", "multihopspatial": "MultihopSpatial",
               "ssi_bench": "SSI-Bench", "spacecast": "SpaceCast-Bench"}
    if task == "mmvp":
        # Preserve the published source answers, including their provenance.
        return jsonl(d / 'MMVP/evaluation.jsonl')
    folder = d / folders[task]
    paths = list(folder.rglob("*.parquet"))
    if task == "cv_bench": paths = [p for p in paths if p.name in {"test_2d.parquet", "test_3d.parquet"}]
    if task == "blink": paths = [p for p in paths if p.name.startswith("val-")]
    if task == "multihopspatial": paths = [p for p in paths if p.name.startswith("test-")]
    if task == "spacecast": paths = [p for p in paths if p.name.startswith("test-")]
    if not paths: raise FileNotFoundError(f"No benchmark data: {task} in {folder}")
    return parquet(paths)


def image(value):
    if isinstance(value, Image.Image): return value.convert("RGB")
    if isinstance(value, dict): value = value.get("bytes") or value.get("path")
    if isinstance(value, bytes): return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, str):
        if len(value) < 4096 and not value.startswith("data:"):
            try:
                if Path(value).is_file(): return Image.open(value).convert("RGB")
            except OSError:
                pass
        encoded = value.split(",", 1)[1] if value.startswith("data:") else value
        return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    raise TypeError(f"Invalid image: {type(value)}")


def text(value): return {"type": "text", "text": str(value)}
def visual(value): return {"type": "image", "image": image(value)}


def sample(task, row):
    """Return native message content in the benchmark's specified order."""
    row = dict(row)
    system = None
    if task == "vsibench":
        prompt = module(task).vsibench_doc_to_text(row, {})
        video = ROOT / "datasets/VSI-Bench/videos" / row["dataset"] / (row["scene_name"] + ".mp4")
        content = [{"type": "video", "video": str(video)}, text(prompt)]
    elif task in {"cv_bench", "blink", "embspatial", "mmsi_bench", "3dsrbench", "multihopspatial"}:
        m = module(task)
        if task == "cv_bench":
            row["image"] = image(row["image"])
            prompt = m.cv_bench_doc_to_text(row, {"pre_prompt": "Note: You only need to respond with {} without providing any additional information.\n"})
            imgs = [row["image"]]
        elif task == "blink":
            keys = sorted((k for k in row if re.fullmatch(r"image_\d+", k)), key=lambda k:int(k.split('_')[1]))
            imgs = [image(row[k]) for k in keys if row[k] is not None]
            prompt = m.blink_doc_to_text(row, {"pre_prompt": "Note: You only need to respond with {} without providing any additional information.\n"})
        elif task == "embspatial":
            row["image"] = image(row["image"]); imgs = [row["image"]]
            prompt = m.embspatial_doc_to_text(row, {"pre_prompt": "Note: You only need to respond with A, B, C, D without providing any additional information.\n"})
        elif task == "mmsi_bench":
            imgs = [image(v) for v in row["images"]]
            prompt = m.msr_doc_to_text(row, {"post_prompt": "\nAnswer with the option's letter from the given choices directly. Enclose the option's letter within ``."})
        elif task == "3dsrbench":
            imgs = [image(row["image"])]; prompt = m.doc_to_text(row)
        else:
            row["image"] = image(row["image"]); imgs = [row["image"]]
            prompt = m.multihopspatial_doc_to_text(row)
        content = [visual(v) for v in imgs] + [text(prompt)]
    elif task == "mmvp":
        m = module(task)
        prompt = m.mmvp_doc_to_text(row, {"post_prompt": "\nAnswer with the option's letter from the given choices directly."})
        content = [visual(row["image"]), text(prompt)]
    elif task == "spinbench":
        imgs = [ROOT / "datasets/SpinBench" / p for p in row["images"]]
        parts = row["problem"].split("<image>")
        if len(parts) != len(imgs) + 1: raise ValueError("SpinBench image placeholders differ from image count")
        content = []
        for i, part in enumerate(parts):
            if part: content.append(text(part))
            if i < len(imgs): content.append(visual(str(imgs[i])))
    elif task == "perceptionbench":
        # Exact message order and system field from the author's build_messages.
        problem = str(row.get("problem") or ""); imgs = row.get("image") or []
        content, used, last = [], set(), 0
        for match in re.finditer(r"<\|image_(\d+)\|>", problem):
            i = int(match[1]) - 1
            if 0 <= i < len(imgs):
                if problem[last:match.start()]: content.append(text(problem[last:match.start()]))
                content.append(visual(imgs[i])); used.add(i); last = match.end()
        if problem[last:]: content.append(text(problem[last:]))
        content.extend(visual(v) for i,v in enumerate(imgs) if i not in used)
        system = row.get("system") or None
    elif task == "ssi_bench":
        template = getattr(module("ssi_prompts"), str(row["question"]).strip())
        prompt = template.format(color=str(row.get("annotation_color") or "cyan").strip())
        vals = row["image"] if isinstance(row["image"], list) else [row["image"]]
        content = [visual(v) for v in vals] + [text(prompt)]
    elif task == "spacecast":
        sys.path.insert(0, str(THIRD / "SpaceCast-Bench"))
        from spacecast_eval.protocol import SYSTEM_PROMPT, build_prompt, prepare_image
        system = SYSTEM_PROMPT
        content = [text(build_prompt(row, mode="direct"))]
        for val in row["images"]:
            val = val.get("bytes") or Path(val["path"]).read_bytes() if isinstance(val, dict) else val
            if isinstance(val, Image.Image):
                buf=io.BytesIO(); val.save(buf, format="PNG"); val=buf.getvalue()
            content.append(visual(prepare_image(val)))
    elif task == "mindcube_tinybench":
        # Author's Qwen engine sends the prompt first, then images.
        content = [text(row["input_prompt"])] + [visual(str(ROOT / "datasets/MindCube/data" / p)) for p in row["images"]]
    elif task == "spatialqa":
        template = (THIRD / "SpatiaLQA/prompt/zero_shot.txt").read_text()
        example = json.loads((THIRD / "SpatiaLQA/prompt/example.json").read_text())[0]
        prompt = template.format(question=row["question"], example=example)
        content = [visual(str(ROOT / "datasets/SpatiaLQA/images" / row["image"])), text(prompt)]
    else: raise KeyError(task)
    return {"content": content, "system": system}


def score(task, row, prediction):
    if task == "vsibench":
        return module(task).vsibench_process_results(dict(row), [prediction])["vsibench_score"]
    if task in {"cv_bench", "mmvp", "blink", "embspatial", "mmsi_bench", "3dsrbench", "multihopspatial"}:
        m = module(task)
        functions = {"cv_bench": "cv_bench_process_results", "mmvp": "mmvp_process_results",
                     "blink": "blink_process_results", "embspatial": "embspatial_process_results",
                     "mmsi_bench": "msr_process_results", "3dsrbench": "process_results",
                     "multihopspatial": "multihopspatial_process_results"}
        d = dict(row)
        if task == "mmvp": d["Index"] = int(d["Index"])
        return getattr(m, functions[task])(d, [prediction])
    if task == "spinbench":
        parsed = None
        for pattern in [r"<answer>\s*([ABCDYN])\s*</answer>", r"\b([ABCDYN])\b"]:
            hits = re.findall(pattern, prediction, re.IGNORECASE)
            if hits: parsed = hits[0].upper(); break
        return {"correct": parsed == row["answer"], "parsed": parsed, "task": row.get("task_name", "unknown")}
    if task == "ssi_bench":
        m = module("ssi_helpers")
        taxonomy = json.loads((THIRD / "SSI-Bench/vlmeval/dataset/ssi_bench_assets/taxonomy.json").read_text())
        counts = {x["slug"]: int(x.get("optionCount", 0)) for x in taxonomy["tasks"]}
        n = counts.get(row["task"])
        gt = m._parse_python_list_from_text(row["answer"])
        pred = None
        for cand in reversed(m._parse_all_python_int_lists_from_text(prediction)):
            if n is None or (len(cand)==n and len(set(cand))==n and all(1<=v<=n for v in cand)):
                pred=cand; break
        return {"correct": gt is not None and pred is not None and gt==pred,
                "pairwise": m._pairwise_accuracy(gt,pred) if gt is not None and pred is not None else 0.,
                "task": row["task"], "category": row["category"]}
    if task == "mindcube_tinybench":
        sys.path.insert(0,str(THIRD / "MindCube"))
        from src.evaluation.core.extractors import extract_answer, get_setting_from_id
        return {"correct": extract_answer(prediction)==row["gt_answer"], "setting":get_setting_from_id(row["id"])}
    if task == "spacecast":
        sys.path.insert(0,str(THIRD / "SpaceCast-Bench"))
        from spacecast_eval.protocol import parse_response,parse_prediction,allowed_letters
        pred = parse_response(prediction,row); allowed=allowed_letters(row); multi=bool(row.get('multi_select'))
        target=parse_prediction(row['answer'],allowed,multi)
        return {"correct": pred is not None and parse_prediction(pred,allowed,multi)==target,
                "type":row['type'],"level":row['level'],"parsed":pred}
    # Generation is not an accuracy metric for judge-based tasks.
    return {"nonempty":bool(prediction.strip())}


def aggregate(task, records):
    scores = [x["score"] for x in records]
    def mean(xs): return sum(xs)/len(xs) if xs else 0.
    if task=="vsibench": return module(task).vsibench_aggregate_results(scores)
    if task=="cv_bench":
        s=[x['cv_bench_acc'] for x in scores]; m=module(task)
        return {"official_source_weighted":m.cv_bench_default_aggregate_results(s),
                "micro_accuracy":m.cv_bench_aggregate_results(s),
                "2d":m.cv_bench_aggregate_results([x for x in s if x['type']=='2D']),
                "3d":m.cv_bench_aggregate_results([x for x in s if x['type']=='3D'])}
    if task=="mmvp":
        m=module(task); s=[x['mmvp_accuracy'] for x in scores]
        return {"pair_accuracy":m.mmvp_aggregate_pair_results(s),"single_accuracy":m.mmvp_aggregate_results(s)}
    if task=="blink":
        s=[x['blink_acc'] for x in scores]; groups=defaultdict(list)
        for x in s: groups[x['sub_task']].append(x['is_correct'])
        return {"official_macro_accuracy":mean([mean(v) for v in groups.values()]),
                "micro_accuracy":module(task).blink_aggregate_results(s),
                "macro_subtask_accuracy":mean([mean(v) for v in groups.values()]),"by_task":{k:mean(v) for k,v in groups.items()}}
    if task=="embspatial": return {"accuracy":module(task).embspatial_aggregate_results([x['embspatial_acc'] for x in scores])}
    if task=="mmsi_bench": return {"average":module(task).msr_aggregate_results([x['average'] for x in scores])}
    if task=="3dsrbench":
        m=module(task); s=[x['vanilla_accuracy'] for x in scores]
        result={name:getattr(m,'aggregate_'+name)(s) for name in ['vanilla_accuracy','flip_accuracy','circular_accuracy','flip_circular_accuracy']}
        result['official_overall']=result['circular_accuracy']
        result['circular_by_category']={c:m.aggregate_circular_accuracy([x for x in s if x['main_category']==c]) for c in m.MAIN_CATEGORIES}
        return result
    if task=="multihopspatial":
        m=module(task); s=[x['mcq_acc'] for x in scores]
        return {'mcq_acc':m.multihopspatial_aggregate_mcq_acc(s),'acc50iou':m.multihopspatial_aggregate_acc50iou(s),'avg_iou':m.multihopspatial_aggregate_avg_iou(s)}
    if task in {'spinbench','mindcube_tinybench','ssi_bench','spacecast'}:
        selected=scores
        if task=='mindcube_tinybench':
            sys.path.insert(0,str(THIRD/'MindCube'))
            from src.evaluation.core.base_metrics import initialize_basic_results_structure
            settings=initialize_basic_results_structure()['settings']
            selected=[x for x in scores if settings.get(x['setting'],settings['other'])['include_in_overall']]
        result={'accuracy':mean([x['correct'] for x in selected])}
        if task=='ssi_bench': result['pairwise_accuracy']=mean([x['pairwise'] for x in scores])
        if task=='spacecast':
            groups=defaultdict(list)
            for x in scores: groups[(x['level'],x['type'])].append(x['correct'])
            result['macro_type_accuracy']=mean([mean(v) for v in groups.values()])
            result['by_type']={str(k):mean(v) for k,v in groups.items()}
        return result
    return {'judge_status':'pending_official_judge','nonempty_predictions':sum(x['nonempty'] for x in scores)}
