# Functions copied verbatim from third_party/SSI-Bench/vlmeval/dataset/ssi_bench.py
import ast,re
from typing import Optional,List
import numpy as np
import pandas as pd

def _find_first_bracketed_list(text: str) -> Optional[str]:
    if not text:
        return None
    start = text.find("[")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None

def _iter_bracketed_spans(text: str):
    if not text:
        return
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start : i + 1]
                start = None

def _coerce_int_list(value) -> Optional[List[int]]:
    if isinstance(value, (np.ndarray, pd.Series)):
        value = value.tolist()
    if not isinstance(value, list):
        return None
    out: List[int] = []
    for item in value:
        if isinstance(item, bool):
            return None
        if isinstance(item, int):
            out.append(item)
        elif isinstance(item, str) and re.fullmatch(r"\s*-?\d+\s*", item):
            out.append(int(item))
        else:
            return None
    return out

def _parse_python_list_from_text(text) -> Optional[List[int]]:
    if text is None:
        return None
    try:
        text = str(text)
    except Exception:
        return None

    for snippet in _iter_bracketed_spans(text):
        try:
            parsed = ast.literal_eval(snippet)
        except Exception:
            continue
        coerced = _coerce_int_list(parsed)
        if coerced is not None:
            return coerced

    return None

def _parse_all_python_int_lists_from_text(text) -> List[List[int]]:
    if text is None:
        return []
    try:
        text = str(text)
    except Exception:
        return []

    out: List[List[int]] = []
    for snippet in _iter_bracketed_spans(text):
        try:
            parsed = ast.literal_eval(snippet)
        except Exception:
            continue
        coerced = _coerce_int_list(parsed)
        if coerced is not None:
            out.append(coerced)
    return out

def _pairwise_accuracy(gt: List[int], pred: List[int]) -> float:
    if gt is None or pred is None:
        return 0.0
    if len(gt) != len(pred):
        return 0.0
    if len(gt) < 2:
        return 1.0

    pos_gt = {v: i for i, v in enumerate(gt)}
    pos_pred = {v: i for i, v in enumerate(pred)}
    if len(pos_gt) != len(gt) or len(pos_pred) != len(pred):
        return 0.0
    if set(pos_gt.keys()) != set(pos_pred.keys()):
        return 0.0

    keys = list(pos_gt.keys())
    correct = 0
    total = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            gt_order = pos_gt[a] < pos_gt[b]
            pred_order = pos_pred[a] < pos_pred[b]
            if gt_order == pred_order:
                correct += 1
            total += 1
    return float(correct / total) if total else 0.0
