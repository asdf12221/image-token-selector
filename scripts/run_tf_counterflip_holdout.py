#!/usr/bin/env python3
"""Frozen SpinBench CounterFlip holdout and full-vocabulary generation."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import BaseModelOutputWithPooling

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_tf_broad_probes import paired_bootstrap_ci, read_json, write_json
from evaluation import models, protocols
from scripts.run_spinbench_pre_ig_mean import BUDGETS, balanced_permutations, reorder, sha
from scripts.run_visual_ig_ablation import prepare
from scripts.audit_cross_task_image_shuffle import explicit_terminal_letter


ANCHOR = 14
WINDOW = tuple(range(12, 17))
ALPHA = BETA = 0.5
ORACLE_DIR = ROOT / "results/full-pre-ig-option-reorder-20261119"


def plan(resources, discovery):
    protocols.ROOT = models.ROOT = resources
    rows = protocols.load_rows("spinbench")
    selection = read_json(discovery)
    excluded = set(selection["row_indices"])
    if selection["dataset"] != "spinbench" or len(rows) != 2739 or len(excluded) != 300:
        raise ValueError("Expected the 300-question SpinBench discovery split")
    if len(selection["row_indices"]) != 300 or not excluded <= set(range(len(rows))):
        raise ValueError("Discovery row indices must be unique and within SpinBench")
    validation = discovery.parent / "rows"
    if validation.is_dir():
        for index in excluded:
            scored = read_json(validation / f"{index:05d}.json")
            if (scored["gold_orig"], scored["task"]) != (
                rows[index]["answer"].strip(), rows[index]["metadata"]["task_type"]
            ):
                raise ValueError(f"Discovery row {index} does not match the dataset")
    remaining = [index for index in range(len(rows)) if index not in excluded]
    return rows, remaining, sha(resources / "datasets/SpinBench/test.jsonl")


def images_and_prompt(adapter, spec):
    model = adapter.model.model
    feed = dict(prepare(adapter, protocols.sample("spinbench", spec)))
    output = model.get_image_features(
        feed.pop("pixel_values"), feed["image_grid_thw"], return_dict=True
    )
    full = tuple(output.pooler_output)
    lengths = [len(image) for image in full]
    merge = adapter.model.config.vision_config.spatial_merge_size ** 2
    points = output.last_hidden_state.split([length * merge for length in lengths])
    mean = [image.float().mean(0, keepdim=True).to(image).expand_as(image) for image in points]
    mean = model.visual.merger(torch.cat(mean)).split(lengths)
    assert int(feed["mm_token_type_ids"].eq(1).sum()) == sum(lengths)
    return feed, full, mean


def payload(features):
    return {"image": BaseModelOutputWithPooling(pooler_output=features)}


def candidate_scores(adapter, feed, full, mean, letters):
    model = adapter.model
    language = model.model.language_model
    token_ids = []
    for letter in letters:
        token_id, = adapter.processor.tokenizer.encode(letter, add_special_tokens=False)
        token_ids.append(token_id)
    weight = model.lm_head.weight[token_ids]
    bias = None if model.lm_head.bias is None else model.lm_head.bias[token_ids]
    aff = dict(feed)
    aff["position_ids"], _ = model.model.get_rope_index(**feed)

    def forward(features):
        captured = {}

        def capture(layer):
            def save(_module, _args, output):
                captured[layer] = output[:, -1, :].contiguous()
            return save

        with ExitStack() as hooks:
            for layer in WINDOW:
                handle = language.layers[layer].register_forward_hook(capture(layer))
                hooks.callback(handle.remove)
            model.model.rope_deltas = None
            last = model.model(
                **aff, mm_encoder_outputs=payload(features), use_cache=False, return_dict=True
            ).last_hidden_state[:, -1, :]
        hidden = torch.cat([last, *(language.norm(captured[layer]) for layer in WINDOW)])
        logits = F.linear(hidden, weight, bias).float().cpu().numpy()
        return logits[0], dict(zip(WINDOW, logits[1:], strict=True))

    full31, full_mid = forward(full)
    mean31, mean_mid = forward(mean)
    vcd = full31 - ALPHA * mean31
    delta = full_mid[ANCHOR] - mean_mid[ANCHOR]
    window_delta = np.mean([full_mid[layer] - mean_mid[layer] for layer in WINDOW], axis=0)
    return {
        "full_L31": full31.tolist(),
        "VCD_only": vcd.tolist(),
        "DoLa_style": (full31 - BETA * full_mid[ANCHOR]).tolist(),
        "MidAnchor_only": (full31 + BETA * delta).tolist(),
        "CounterFlip": (vcd + BETA * delta).tolist(),
        "CounterFlip_mean_L12_L16": (vcd + BETA * window_delta).tolist(),
    }


def generate(adapter, feed, full, mean=None):
    model = adapter.model
    tokenizer = adapter.processor.tokenizer
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    prompt_length = feed["input_ids"].shape[1]
    features = full
    if mean is not None:
        # Rows follow the same selected prefix but retain separate cache entries.
        feed = {key: torch.cat((tensor, tensor), dim=0) for key, tensor in feed.items()}
        features = (*full, *mean)
    anchor_logits = None
    steps = 0

    def capture(_module, _args, output):
        nonlocal anchor_logits
        hidden = model.model.language_model.norm(output[:, -1, :])
        anchor_logits = model.lm_head(hidden).float()

    def combine(_module, _args, output):
        nonlocal steps, anchor_logits
        assert anchor_logits is not None and output.logits.shape[:2] == (2, 1)
        assert output.past_key_values is not None
        assert output.past_key_values.get_seq_length() == prompt_length + steps
        final = output.logits[:, -1, :].float()
        fused = final[0] - ALPHA * final[1] + BETA * (anchor_logits[0] - anchor_logits[1])
        output.logits = fused.reshape(1, 1, -1).expand(2, 1, -1).contiguous()
        anchor_logits = None
        steps += 1
        return output

    attempts = []
    with ExitStack() as hooks:
        if mean is not None:
            decoder = model.model.language_model.layers[ANCHOR]
            hooks.callback(decoder.register_forward_hook(capture).remove)
            hooks.callback(model.register_forward_hook(combine).remove)
        for budget in BUDGETS:
            if prompt_length + budget > model.config.text_config.max_position_embeddings:
                raise ValueError(f"Prompt and budget exceed context limit: {prompt_length}+{budget}")
            steps = 0
            model.model.rope_deltas = None
            generated = model.generate(
                **feed, mm_encoder_outputs=payload(features), use_cache=True,
                do_sample=False, max_new_tokens=budget, logits_to_keep=1,
            )[:, prompt_length:]
            if mean is not None:
                assert torch.equal(generated[0], generated[1]) and steps == generated.shape[1]
            ids = generated[0].tolist()
            ended = bool(ids and ids[-1] in eos_ids)
            assert ended or len(ids) == budget
            prediction = tokenizer.decode(ids, skip_special_tokens=True).strip()
            attempts.append({"budget": budget, "n_tokens": len(ids), "ended_with_eos": ended})
            if ended:
                break
    letter, rule = explicit_terminal_letter(prediction)
    return {
        "prediction": prediction, "generated_token_ids": ids, "terminal_letter": letter,
        "terminal_rule": rule, "attempts": attempts, "ended_with_eos": ended,
    }


def oracle_score(index, spec, row):
    saved = read_json(ORACLE_DIR / "rows" / f"{index:05d}.json")
    if (
        saved["row_index"] != index or saved["reordered_prompt"] != spec["problem"]
        or saved["new_to_original"] != list(spec["new_to_original"])
        or saved["reordered_images"] != spec["images"] or saved["gold"] != row["answer"].strip()
    ):
        raise ValueError(f"Oracle row {index} uses a different prompt, ordering or gold answer")
    return bool(saved["conditions"]["reordered_mean"]["terminal_correct"])


def summarize(output, kind, manifest):
    results = [read_json(output / "rows" / f"{i:05d}.json") for i in manifest["row_indices"]]
    correctness = {
        method: [int(row["correct"][method]) for row in results] for method in results[0]["correct"]
    }
    base = next(iter(correctness))

    def compare(a, b):
        x, lo, hi = paired_bootstrap_ci(correctness[a], correctness[b])
        return {"delta_pp": round(x, 2), "ci95_pp": [round(lo, 2), round(hi, 2)]}

    checks = ("VCD_only", "DoLa_style", "MidAnchor_only", "CounterFlip_mean_L12_L16")
    summary = {
        "mode": kind, "n": len(results), "baseline": base,
        "methods": {k: {"accuracy_pct": round(100 * np.mean(v), 2), "correct": sum(v),
                         **compare(k, base)} for k, v in correctness.items()},
        "counterflip_comparisons": {
            k: compare("CounterFlip", k) for k in (*checks, "PreIG_Oracle") if k in correctness
        },
    }
    if kind == "generate":
        summary["generation"] = {
            k: {
                "unresolved": sum(r["generation"][k]["terminal_letter"] not in tuple(r["letters"])
                                  for r in results),
                "budget_exhausted": sum(not r["generation"][k]["ended_with_eos"] for r in results),
                "mean_output_tokens": round(float(np.mean([
                    len(r["generation"][k]["generated_token_ids"]) for r in results
                ])), 2),
            }
            for k in ("full_L31", "CounterFlip")
        }
    write_json(output / "summary.json", summary)
    print(summary, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("candidate", "generate"))
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--discovery-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows, indices, dataset_sha = plan(args.resources.resolve(), args.discovery_manifest)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        indices = indices[:args.limit]
    env = {"torch": torch.__version__, "model_config_sha256": sha(
        args.resources / "models/Qwen3.5-9B/config.json"
    )}
    manifest = {
        "dataset_sha256": dataset_sha, "discovery_manifest_sha256": sha(args.discovery_manifest),
        "script_sha256": sha(__file__), "mode": args.mode, "row_indices": indices, "anchor": ANCHOR,
        "window": list(WINDOW), "alpha": ALPHA, "beta": BETA, **env,
    }
    use_oracle = args.mode == "generate" and (ORACLE_DIR / "manifest.json").is_file()
    if use_oracle:
        oracle_manifest = read_json(ORACLE_DIR / "manifest.json")
        protocol = oracle_manifest["generation"]
        if oracle_manifest["dataset_sha256"] != dataset_sha or protocol["budgets"] != list(BUDGETS):
            raise ValueError("Historical Oracle used a different dataset or generation budget")
        if protocol["enable_thinking"] or protocol["do_sample"]:
            raise ValueError("Historical Oracle used different generation settings")
        manifest["oracle_manifest_sha256"] = sha(ORACLE_DIR / "manifest.json")
    if args.mode == "generate":
        manifest["budgets"] = list(BUDGETS)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Output directory already contains a different experiment manifest")
    write_json(manifest_path, manifest)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    torch.set_num_threads(3)
    adapter = models.Qwen()
    if adapter.shuffle_llm_input_tokens or adapter.shuffle_image_patch_tokens:
        raise ValueError("Disable token shuffling for the frozen holdout protocol")
    start = time.monotonic()
    for step, index in enumerate(indices, 1):
        path = args.output / "rows" / f"{index:05d}.json"
        if path.exists():
            continue
        row = rows[index]
        _, perm, *_ = balanced_permutations(row, index)
        spec = reorder(row, perm)
        letters = spec["letters"]
        gold = letters[perm.index(letters.index(row["answer"].strip()))]
        feed, full, mean = images_and_prompt(adapter, spec)
        result = {"row_index": index, "task": row["metadata"]["task_type"],
                  "new_to_original": perm, "letters": letters, "gold": gold}
        if args.mode == "candidate":
            scores = candidate_scores(adapter, feed, full, mean, letters)
            if not all(np.isfinite(v).all() for v in scores.values()):
                raise RuntimeError(f"Nonfinite candidate logits on row {index}")
            result["scores"] = scores
            result["correct"] = {k: letters[int(np.argmax(v))] == gold for k, v in scores.items()}
        else:
            runs = {"full_L31": generate(adapter, feed, full),
                    "CounterFlip": generate(adapter, feed, full, mean)}
            result["generation"] = runs
            result["correct"] = {k: v["terminal_letter"] == gold for k, v in runs.items()}
            if use_oracle:
                result["correct"]["PreIG_Oracle"] = oracle_score(index, spec, row)
        write_json(path, result)
        if step == 1 or step % 10 == 0 or step == len(indices):
            print(f"{args.mode} {step}/{len(indices)} row={index} elapsed={time.monotonic()-start:.1f}s",
                  flush=True)
    summarize(args.output, args.mode, manifest)


if __name__ == "__main__":
    main()
