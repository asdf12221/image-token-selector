"""Paired baseline/AIF evaluation on CV-Bench or SpinBench with local weights."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import protocols

PROJECT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {"qwen35": "Qwen3.5-9B", "qwen25vl": "Qwen2.5-VL-7B-Instruct"}


def summarize(rows, total):
    base = sum(row["baseline"]["correct"] for row in rows)
    aif = sum(row["aif"]["correct"] for row in rows)
    return {
        "n": len(rows), "planned": total, "baseline_correct": base, "aif_correct": aif,
        "baseline_accuracy": base / len(rows), "aif_accuracy": aif / len(rows),
        "delta_pp": (aif - base) / len(rows) * 100,
        "gains": sum(row["aif"]["correct"] and not row["baseline"]["correct"] for row in rows),
        "losses": sum(row["baseline"]["correct"] and not row["aif"]["correct"] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CHECKPOINTS, default="qwen35")
    parser.add_argument("--resources", type=Path, default=PROJECT.parents[1])
    parser.add_argument("--task", choices=("cv_bench", "spinbench"), default="cv_bench")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--mask-ratio", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-pixels", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.mask_ratio <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("invalid ratio or limit")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from evaluation.adaptive_information_flow import AIF

    resources = args.resources.resolve()
    protocols.ROOT = resources
    checkpoint = resources / "models" / CHECKPOINTS[args.model]
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    elif not torch.cuda.is_available():
        parser.error("CUDA unavailable; pass --device cpu for a pilot")
    rows = protocols.load_rows(args.task)
    indices = list(range(len(rows)))
    if args.limit is not None and args.limit < len(indices):
        indices = random.Random(args.seed).sample(indices, args.limit)

    args.output.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "resources": str(resources), "output": str(args.output),
              "checkpoint": str(checkpoint), "indices": indices, "torch": torch.__version__,
              "transformers": transformers.__version__, "dtype": "bfloat16",
              "text_attention": "eager", "vision_attention": "sdpa", "thinking": False}
    config_path = args.output / "config.json"
    result_path = args.output / "predictions.jsonl"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        parser.error("output directory already contains a different configuration")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    done = [json.loads(line) for line in result_path.read_text().splitlines()] if result_path.exists() else []
    if [r["index"] for r in done] != indices[:len(done)]:
        raise ValueError("output rows do not match the evaluation plan")
    if len(done) == len(indices):
        print(json.dumps(summarize(done, len(indices))))
        return
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map={"": args.device}, local_files_only=True,
        attn_implementation={"": "eager", "text_config": "eager", "vision_config": "sdpa"},
    ).eval()
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    device = model.get_input_embeddings().weight.device

    def evaluate(tokens, row):
        prediction = processor.decode(tokens, skip_special_tokens=True).strip()
        score = protocols.score(args.task, row, prediction)
        correct = score["correct"] if args.task == "spinbench" else score["cv_bench_acc"]["is_correct"]
        return {"prediction": prediction, "token_ids": tokens.tolist(), "correct": bool(correct)}

    with result_path.open("a") as output:
        for index in indices[len(done):]:
            start = time.monotonic()
            row = rows[index]
            spec = protocols.sample(args.task, row)
            messages = ([{"role": "system", "content": spec["system"]}] if spec.get("system") else [])
            messages.append({"role": "user", "content": spec["content"]})
            prompt = processor.apply_chat_template(messages, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            images = [part["image"] for part in spec["content"] if part["type"] == "image"]
            kwargs = {} if args.max_pixels is None else {"size": {
                **processor.image_processor.size, "longest_edge": args.max_pixels}}
            feed = processor(text=[prompt], images=images, return_tensors="pt", **kwargs).to(device)
            aif = AIF(model, feed.input_ids)
            base = evaluate(aif.generate(feed, args.max_new_tokens), row)
            entropy, selected = aif.probe(feed, args.mask_ratio)
            changed = evaluate(aif.generate(feed, args.max_new_tokens, selected), row)
            record = {"index": index, "source_index": row.get("idx", row.get("id", row.get("index"))),
                      "category": row.get("task"), "gold": row["answer"],
                      "baseline": base, "aif": changed, "full_attention_layers": aif.indices,
                      "input_tokens": feed.input_ids.shape[1], "visual_tokens": len(selected),
                      "masked_positions": aif.visual_keys[selected].tolist(),
                      "entropy": entropy.tolist(), "seconds": round(time.monotonic() - start, 3)}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            done.append(record)
            summary = summarize(done, len(indices))
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps({**summary, "last_index": index, "seconds": record["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
