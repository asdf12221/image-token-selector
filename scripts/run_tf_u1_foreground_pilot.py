#!/usr/bin/env python3
"""Pilot frozen u1 orientation, background shrinkage, and attention steering."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import models, protocols
from evaluation.patch_embedding_ig import spatial_grid, token_coordinates
from evaluation.visual_ig import activation_offload, integrated_gradients
from scripts.run_spinbench_pre_ig_mean import balanced_permutations, reorder
from scripts.run_tf_broad_probes import paired_bootstrap_ci, read_json, write_json
from scripts.run_tf_counterflip_holdout import payload
from scripts.run_visual_ig_ablation import prepare
from scripts.visualizations.extract_interpretability import set_attn_impl
from scripts.visualize_tf_counterflip_cases import ATTENTION, choose_cases, vision_features


SHRINK = 0.5
GAMMA = 1.0
METHODS = ("Original", "A · Shrink", "B · Steer")


def orient_u1(rollout, grid, merge):
    centered = rollout - rollout.mean(axis=0, keepdims=True)
    u, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    values = u[:, 0]
    # Canonicalize sign before splitting so exact median ties are reproducible.
    values *= np.sign(values[np.abs(values).argmax()])
    half = values > np.median(values)
    coords = np.asarray(token_coordinates(grid, merge))
    _, ny, nx = grid
    y, x = coords.T
    edge = (y == 0) | (y == ny - 1) | (x == 0) | (x == nx - 1)
    corners = ((y == 0) | (y == ny - 1)) & ((x == 0) | (x == nx - 1))
    a = (int(half[edge].sum()), int(half[corners].sum()))
    b = (int((~half)[edge].sum()), int((~half)[corners].sum()))
    foreground = ~half if a > b else half
    resolved = a != b and np.any(half) and not np.all(half)
    if not resolved:
        # An unorientable split receives neither intervention.
        foreground = np.ones(len(half), dtype=bool)
    return foreground, {
        "resolved": bool(resolved), "border_patches": int(edge.sum()),
        "foreground_border_fraction": float(foreground[edge].mean()) if resolved else None,
        "foreground_corner_count": int(foreground[corners].sum()) if resolved else None,
        "foreground_area_fraction": float(foreground.mean()) if resolved else None,
        "u1_energy_fraction": float(singular_values[0] ** 2 / max((singular_values**2).sum(), 1e-12)),
    }


def top_background_roughness(ig, foreground):
    # Compare nearest neighbors entirely within the background in the top fifth.
    n = max(2, int(np.ceil(ig.shape[0] * .2)))
    values, background = ig[:n], ~foreground[:n]
    h = np.abs(np.diff(values, axis=1))[background[:, 1:] & background[:, :-1]]
    v = np.abs(np.diff(values, axis=0))[background[1:] & background[:-1]]
    return float(np.concatenate([h, v]).mean()) if h.size + v.size else None


def measure(adapter, raw, case, resources, diagnostics=True):
    outer = adapter.model
    core = outer.model
    decoder = core.language_model
    _, perm, *_ = balanced_permutations(raw, case["index"])
    spec = reorder(raw, perm)
    feed = dict(prepare(adapter, protocols.sample("spinbench", spec)))
    grids = feed["image_grid_thw"].tolist()
    vision, rollout = vision_features(core, feed.pop("pixel_values"), feed["image_grid_thw"])
    full = tuple(vision.pooler_output)
    sizes = [len(x) for x in full]
    merge = outer.config.vision_config.spatial_merge_size
    points = vision.last_hidden_state.split([n * merge**2 for n in sizes])
    feed["position_ids"], _ = core.get_rope_index(**feed)
    visual = feed["mm_token_type_ids"][0].eq(1).nonzero().flatten()
    assert visual.numel() == sum(sizes)

    regions = [orient_u1(r, g, merge) for r, g in zip(rollout, grids, strict=True)]
    masks = [region[0] for region in regions]
    backgrounds = []
    merged_backgrounds = []
    merged_foregrounds = []
    for foreground in masks:
        a = ~foreground
        b = a.reshape(-1, merge**2).sum(axis=1) > merge**2 / 2
        f = foreground.reshape(-1, merge**2).sum(axis=1) > merge**2 / 2
        # Keep the pre-merger inputs of the decoder's top-left visual key intact.
        a[:merge**2] = False
        b[0] = False
        backgrounds.append(torch.as_tensor(a, device=visual.device))
        merged_backgrounds.append(b)
        merged_foregrounds.append(f)
    bg_visual_keys = visual[torch.as_tensor(np.concatenate(merged_backgrounds), device=visual.device)]
    means = tuple(x.float().mean(0, keepdim=True) for x in points)
    tokenizer = adapter.processor.tokenizer
    ids = [tokenizer.encode(k, add_special_tokens=False) for k in case["letters"]]
    assert all(len(x) == 1 for x in ids)
    ids = [x[0] for x in ids]
    weights = outer.lm_head.weight[ids]
    bias = outer.lm_head.bias
    bias = None if bias is None else bias[ids]

    def project(xs, shrink):
        if shrink:
            xs = tuple(torch.where(mask[:, None], mean + (1 - SHRINK) * (x - mean), x)
                       for x, mean, mask in zip(xs, means, backgrounds, strict=True))
        return core.visual.merger(torch.cat([x.to(points[0].dtype) for x in xs])).split(sizes)

    def forward(features):
        core.rope_deltas = None
        out = core(**feed, mm_encoder_outputs=payload(features), use_cache=False, return_dict=True)
        return F.linear(out.last_hidden_state[0, -1], weights, bias).float()

    def steer(_module, args, kwargs):
        causal = kwargs["attention_mask"]
        assert causal is not None and causal.is_floating_point()
        offset = torch.zeros(causal.shape[-1], dtype=causal.dtype, device=causal.device)
        offset[bg_visual_keys] = -GAMMA
        return args, {**kwargs, "attention_mask": causal + offset}

    runs = {}
    attention_config = decoder.config._attn_implementation
    with ExitStack() as backend:
        backend.callback(set_attn_impl, outer, attention_config)
        set_attn_impl(outer, "eager")
        for method_index, method in enumerate(METHODS):
            capture = {}

            def save(layer):
                def hook(_module, _args, output):
                    assert output[1] is not None
                    capture[layer] = output[1][0, :, -1].float().index_select(-1, visual).mean(0).cpu()
                return hook

            with ExitStack() as modifiers:
                if method_index == 2:
                    for layer in ATTENTION:
                        handle = decoder.layers[layer].self_attn.register_forward_pre_hook(steer, with_kwargs=True)
                        modifiers.callback(handle.remove)
                with torch.no_grad(), ExitStack() as hooks:
                    if diagnostics:
                        for layer in ATTENTION:
                            handle = decoder.layers[layer].self_attn.register_forward_hook(save(layer))
                            hooks.callback(handle.remove)
                    logits = forward(project(points, True) if method_index == 1 else full).cpu().numpy()
                entry = {
                    "logits": logits.tolist(), "prediction": case["letters"][int(logits.argmax())],
                    "correct": bool(logits.argmax() == case["gold"]),
                    "margin": float(logits[case["gold"]] - max(np.delete(logits, case["gold"]))),
                }
                runs[method] = entry
                if not diagnostics:
                    continue
                assert tuple(capture) == ATTENTION

                def value(xs):
                    z = forward(project(xs, method_index == 1))
                    return z[case["gold"]] - z[case["foil"]]

                with activation_offload():
                    scores, ig_summary = integrated_gradients(points, value, steps=1)
                entry.update(fixed_margin_ig=ig_summary,
                             attn={k: v.split(sizes) for k, v in capture.items()}, ig=scores)
    if not diagnostics:
        return [], runs

    images = []
    for i, (file, grid, fg, merged_fg) in enumerate(zip(spec["images"], grids, masks, merged_foregrounds)):
        _, h, w = grid
        with Image.open(resources / "datasets/SpinBench" / file) as im:
            photo = ImageOps.exif_transpose(im).convert("RGB")
            photo.thumbnail((320, 320), Image.Resampling.LANCZOS)
        fg_grid = spatial_grid(fg, grid, merge).astype(bool)
        region_metrics = {}
        attention_maps = {}
        ig_maps = {}
        for method, run in runs.items():
            ig = spatial_grid(run["ig"][i].cpu().numpy(), grid, merge)
            region_metrics[method] = {
                "top_background_ig_roughness": top_background_roughness(ig, fg_grid),
                "attention": {
                    k: {"total_mass": float(v[i].sum()),
                        "foreground_mass": float(v[i].numpy()[merged_fg].sum()),
                        "foreground_fraction": float(v[i].numpy()[merged_fg].sum() / max(float(v[i].sum()), 1e-12))}
                    for k, v in run["attn"].items()
                },
            }
            attention_maps[method] = run["attn"][31][i].numpy().reshape(h // merge, w // merge)
            ig_maps[method] = ig
        if spec["kind"] == "text":
            role = f"Image {i + 1}"
        elif spec["kind"] == "reference_images" and i == 0:
            role = "Reference"
        else:
            role = f"Option {spec['letters'][i - int(spec['kind'] == 'reference_images')]}"
        images.append({"path": file, "role": role, "rgb": np.asarray(photo), "foreground": fg_grid,
                       "orientation": regions[i][1], "attention": attention_maps, "ig": ig_maps,
                       "metrics": region_metrics})
    return images, {k: {x: v for x, v in r.items() if x not in ("attn", "ig")} for k, r in runs.items()}


def draw_case(case, images, output, kind):
    fig, axes = plt.subplots(len(images), 4, figsize=(9.7, len(images) * 2 + 1.0),
                             squeeze=False, layout="constrained")
    signed = kind == "ig"
    label = "L31 one-step Gold − Foil patch IG" if signed else "L31 final-query attention"
    values = np.concatenate([im[kind][m].ravel() for im in images for m in METHODS])
    limit = max(float(np.quantile(np.abs(values), .99)), 1e-12)
    scale = Normalize(-limit if signed else 0, limit)
    cmap = "RdBu_r" if signed else "inferno"
    for i, im in enumerate(images):
        h, w = im["rgb"].shape[:2]
        extent = (0, w, h, 0)
        for j, ax in enumerate(axes[i]):
            ax.imshow(im["rgb"], extent=extent)
            if j:
                a = im[kind][METHODS[j - 1]]
                ax.imshow(a, extent=extent, norm=scale, cmap=cmap, interpolation="nearest",
                          alpha=.84 * np.clip(np.abs(a) / limit, 0, 1)**.45)
            mask = im["foreground"]
            if j == 0 and im["orientation"]["foreground_area_fraction"] is not None:
                ax.imshow(np.ones(mask.shape), extent=extent, cmap="winter", vmin=0, vmax=1,
                          interpolation="nearest", alpha=.20 * mask)
            if mask.min() != mask.max():
                x = (np.arange(mask.shape[1]) + .5) / mask.shape[1] * w
                y = (np.arange(mask.shape[0]) + .5) / mask.shape[0] * h
                ax.contour(x, y, mask, [.5], colors=["#57e8de"], linewidths=1.05)
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_title(("u1 foreground candidate", *METHODS)[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(im["role"], fontsize=8)
    fig.suptitle(f"SpinBench #{case['index']} · {label}\nTeal fill: edge-oriented foreground candidate",
                 fontsize=11, fontweight="semibold")
    fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=cmap), ax=axes[:, 1:],
                 location="bottom", shrink=.66, pad=.025)
    fig.savefig(output, dpi=125)
    plt.close(fig)


def summarize_scan(output, expected, mode):
    rows = []
    for path in sorted(output.glob("shard-*/manifest.json")):
        plan = read_json(path)
        if plan["mode"] != mode:
            raise ValueError(f"Wrong scan mode in {path}")
        for index in plan["row_indices"]:
            row = read_json(path.parent / "rows" / f"{index:05d}.json")
            assert row["index"] == index
            rows.append(row)
    if sorted(r["index"] for r in rows) != sorted(expected):
        raise ValueError("Missing, duplicate, or unexpected scan rows")
    rows.sort(key=lambda r: r["index"])
    original = [int(r["methods"]["Original"]["correct"]) for r in rows]
    stats = {}
    for name in METHODS:
        entries = [r["methods"][name] for r in rows]
        correctness = [int(e["correct"]) for e in entries]
        gain, low, high = paired_bootstrap_ci(correctness, original)
        stats[name] = {"correct": sum(correctness),
                       "accuracy_pct": round(100 * sum(correctness) / len(rows), 2),
                       "delta_pp": round(gain, 2), "ci95_pp": [round(low, 2), round(high, 2)],
                       "mean_margin": round(float(np.mean([e["margin"] for e in entries])), 4),
                       "wrong_to_right": sum(a < b for a, b in zip(original, correctness)),
                       "right_to_wrong": sum(a > b for a, b in zip(original, correctness))}
    result = {"mode": mode, "n": len(rows), "lambda": SHRINK, "gamma": GAMMA,
              "attention_layers": list(ATTENTION), "results": stats}
    write_json(output / "summary.json", result)
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--discovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scan", choices=("discovery", "full"))
    parser.add_argument("--report-scan", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not args.report_scan and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    torch.set_num_threads(3)
    protocols.ROOT = models.ROOT = args.resources.resolve()
    data = protocols.load_rows("spinbench")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.scan:
        if not 0 <= args.shard < args.shard_count:
            parser.error("expected 0 <= shard < shard-count")
        if args.scan == "discovery":
            manifest = read_json(args.discovery / "manifest.json")
            indices = manifest["row_indices"]
            assert len(set(indices)) == len(indices) == 300
        else:
            indices = list(range(len(data)))
        if args.report_scan:
            summarize_scan(args.output, indices, args.scan)
            return
    elif args.report_scan:
        parser.error("--report-scan requires --scan")
    adapter = models.Qwen()
    adapter.model.requires_grad_(False)
    if args.scan:
        plan = {"mode": args.scan, "row_indices": indices[args.shard::args.shard_count],
                "lambda": SHRINK, "gamma": GAMMA, "attention_layers": list(ATTENTION)}
        manifest_path = args.output / "manifest.json"
        if manifest_path.exists() and read_json(manifest_path) != plan:
            raise ValueError("Output directory already contains a different experiment plan")
        write_json(manifest_path, plan)
        for step, index in enumerate(plan["row_indices"], 1):
            path = args.output / "rows" / f"{index:05d}.json"
            if path.exists():
                continue
            _, perm, *_ = balanced_permutations(data[index], index)
            spec = reorder(data[index], perm)
            letters = spec["letters"]
            gold = perm.index(letters.index(data[index]["answer"].strip()))
            case = {"index": index, "letters": letters, "gold": gold}
            _, results = measure(adapter, data[index], case, models.ROOT, diagnostics=False)
            write_json(path, {**case, "task": data[index]["metadata"]["task_type"], "methods": results})
            if step == 1 or step % 10 == 0 or step == len(plan["row_indices"]):
                print(f"{step}/{len(plan['row_indices'])} row={index}", flush=True)
        return
    pairs, _ = choose_cases(args.discovery)
    result = {"lambda": SHRINK, "gamma": GAMMA, "attention_layers": list(ATTENTION), "cases": []}
    for cases in pairs.values():
        for case in cases:
            index = case["index"]
            print(f"Pilot #{index}", flush=True)
            images, results = measure(adapter, data[index], case, models.ROOT)
            for kind in ("attention", "ig"):
                draw_case(case, images, args.output / f"case-{index}-{kind}.png", kind)
            item = {**case, "methods": results, "images": [
                {**{k: im[k] for k in ("path", "role", "orientation", "metrics")},
                 "foreground_mask": im["foreground"].astype(int).tolist()} for im in images
            ]}
            result["cases"].append(item)
            write_json(args.output / "pilot.json", result)


if __name__ == "__main__":
    main()
