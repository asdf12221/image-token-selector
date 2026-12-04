#!/usr/bin/env python3
"""Render paired spatial diagnostics for frozen L14 CounterFlip discovery cases."""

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
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import models, protocols
from evaluation.patch_embedding_ig import spatial_grid
from evaluation.visual_ig import activation_offload, integrated_gradients
from scripts.run_spinbench_pre_ig_mean import balanced_permutations, reorder
from scripts.run_tf_broad_probes import read_json, write_json
from scripts.run_tf_counterflip_holdout import payload
from scripts.run_visual_ig_ablation import prepare
from scripts.visualizations.extract_interpretability import set_attn_impl


ATTENTION = (11, 15, 23, 27, 31)
LENS = (14, 31)
PANELS = {
    "attention": ["Original", *(f"L{layer} attention" for layer in ATTENTION), "L15 − L31"],
    "attribution": ["Original", "L14 patch IG", "L31 patch IG"],
    "lens": ["Original", "L14 Gold − Foil", "L31 Gold − Foil"],
    "rollout": ["Original", "ViT u1 split", "L14 patch IG + u1 boundary"],
}


def choose_cases(discovery):
    cases = {name: {False: [], True: []} for name in ("rescued", "harmed")}
    for path in sorted((discovery / "rows").glob("*.json")):
        row = read_json(path)
        full, mean = (np.asarray(row[k]) for k in ("full_layers", "mean_layers"))
        full31 = full[-1]
        vcd = full31 - 0.5 * mean[-1]
        counter = vcd + 0.5 * (full[14] - mean[14])
        gold = row["gold_reordered_idx"]
        a, b, c = map(lambda x: int(x.argmax()), (full31, vcd, counter))
        if a != gold and b != gold and c == gold:
            cohort, foil, sign = "rescued", a, 1
        elif a == gold and c != gold:
            cohort, foil, sign = "harmed", c, -1
        else:
            continue
        margin = counter[gold] - max(np.delete(counter, gold))
        baseline = full31[gold] - max(np.delete(full31, gold))
        cases[cohort][row["n_images"] > 1].append({
            "index": row["row_index"], "task": row["task"], "cohort": cohort,
            "swing": round(float(sign * (margin - baseline)), 6),
            "letters": row["letters"], "gold": gold, "foil": foil, "predictions": [a, b, c],
        })
    pairs = {
        label: [max(cases[cohort][multi], key=lambda x: (x["swing"], -x["index"]))
                for cohort in ("rescued", "harmed")]
        for label, multi in (("single-image", False), ("multi-image", True))
    }
    return pairs, {key: sum(map(len, buckets.values())) for key, buckets in cases.items()}


def vision_features(model, pixels, grids):
    """Reconstruct attention from rotary Q/K and compose it per image."""
    vision = model.visual
    lengths = grids.prod(-1).tolist()
    identities = [torch.eye(n, device=pixels.device, dtype=torch.float32) for n in lengths]
    rollout = list(identities)
    layers_seen = 0

    def capture(module, args, kwargs):
        nonlocal layers_seen
        x = args[0] if args else kwargs["hidden_states"]
        cos, sin = kwargs["position_embeddings"]
        q, k, _ = module.qkv(x).reshape(len(x), 3, module.num_heads, -1).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        cuts = kwargs["cu_seqlens"].diff().tolist()
        assert cuts == lengths
        for i, (query, key) in enumerate(zip(q.split(cuts), k.split(cuts), strict=True)):
            att = ((query.transpose(0, 1).float() @ key.permute(1, 2, 0).float())
                   * module.scaling).softmax(-1).mean(0)
            step = 0.5 * (att + identities[i])
            rollout[i] = (step / step.sum(-1, keepdim=True)) @ rollout[i]
        layers_seen += 1

    with torch.no_grad(), ExitStack() as stack:
        for block in vision.blocks:
            stack.callback(block.attn.register_forward_pre_hook(capture, with_kwargs=True).remove)
        result = model.get_image_features(pixels, grids, return_dict=True)
    assert layers_seen == len(vision.blocks) == 27
    assert all(torch.allclose(r.sum(-1), torch.ones(len(r), device=r.device), atol=3e-5)
               for r in rollout)
    return result, [r.cpu().numpy() for r in rollout]


def image_diagnostics(adapter, raw_row, case, resources):
    outer = adapter.model
    model = outer.model
    language = model.language_model
    _, perm, *_ = balanced_permutations(raw_row, case["index"])
    spec = reorder(raw_row, perm)
    feed = dict(prepare(adapter, protocols.sample("spinbench", spec)))
    grid = feed["image_grid_thw"].tolist()
    vision, rollouts = vision_features(model, feed.pop("pixel_values"), feed["image_grid_thw"])
    full = tuple(vision.pooler_output)
    sizes = [len(x) for x in full]
    merge = outer.config.vision_config.spatial_merge_size
    points = vision.last_hidden_state.split([n * merge**2 for n in sizes])
    feed["position_ids"], _ = model.get_rope_index(**feed)
    visual = feed["mm_token_type_ids"][0].eq(1).nonzero().flatten()
    assert visual.numel() == sum(sizes)
    tokenizer = adapter.processor.tokenizer
    target, = tokenizer.encode(case["letters"][case["gold"]], add_special_tokens=False)
    foil, = tokenizer.encode(case["letters"][case["foil"]], add_special_tokens=False)
    weights = outer.lm_head.weight[[target, foil]]
    bias = outer.lm_head.bias
    bias = None if bias is None else bias[[target, foil]]

    def margin(hidden):
        logits = F.linear(hidden, weights, bias).float()
        return logits[..., 0] - logits[..., 1]

    def forward(features):
        model.rope_deltas = None
        return model(**feed, mm_encoder_outputs=payload(features), use_cache=False, return_dict=True)

    attention, lenses = {}, {}

    def attention_hook(layer):
        def capture(_module, _args, out):
            assert out[1] is not None
            attention[layer] = out[1][0, :, -1, :].float().index_select(-1, visual).mean(0).cpu()
        return capture

    def lens_hook(layer):
        def capture(_module, _args, out):
            lenses[layer] = margin(language.norm(out[0].index_select(0, visual))).cpu()
        return capture

    with torch.no_grad(), ExitStack() as stack:
        for layer in LENS:
            stack.callback(language.layers[layer].register_forward_hook(lens_hook(layer)).remove)
        forward(full)
    previous_attention = language.config._attn_implementation
    with torch.no_grad(), ExitStack() as stack:
        stack.callback(set_attn_impl, outer, previous_attention)
        set_attn_impl(outer, "eager")
        for layer in ATTENTION:
            handle = language.layers[layer].self_attn.register_forward_hook(attention_hook(layer))
            stack.callback(handle.remove)
        forward(full)

    def ig(layer):
        def value(xs):
            inputs = torch.cat([x.to(full[0].dtype) for x in xs])
            features = model.visual.merger(inputs).split(sizes)
            if layer == 31:
                return margin(forward(features).last_hidden_state[:, -1]).reshape(())
            mid = []
            handle = language.layers[layer].register_forward_hook(
                lambda _m, _a, out: mid.append(out[:, -1].contiguous())
            )
            try:
                forward(features)
            finally:
                handle.remove()
            return margin(language.norm(mid[0])).reshape(())

        with activation_offload():
            return integrated_gradients(points, value, steps=1)

    ig_scores, completeness = {}, {}
    for layer in LENS:
        ig_scores[layer], completeness[layer] = ig(layer)
    per_attn = {k: v.split(sizes) for k, v in attention.items()}
    per_lens = {k: v.split(sizes) for k, v in lenses.items()}
    images = []
    for i, (path, hw, r) in enumerate(zip(spec["images"], grid, rollouts, strict=True)):
        _, height, width = hw
        pa = {k: v[i].numpy().reshape(height // merge, width // merge) for k, v in per_attn.items()}
        pl = {k: v[i].numpy().reshape(height // merge, width // merge) for k, v in per_lens.items()}
        pi = {k: spatial_grid(v[i].cpu().numpy(), hw, merge_size=merge) for k, v in ig_scores.items()}
        centered = r - r.mean(axis=0, keepdims=True)
        u, singular, _ = np.linalg.svd(centered, full_matrices=False)
        vec = u[:, 0]
        positive = pi[14] > 0
        top = positive & (pi[14] >= np.quantile(pi[14], 0.90))
        split = spatial_grid(vec > np.median(vec), hw, merge_size=merge)
        ig_mass = np.maximum(pi[14], 0)
        side_mass = float(ig_mass[split == 1].sum() / max(ig_mass.sum(), 1e-12))
        with Image.open(resources / "datasets/SpinBench" / path) as src:
            rgb = ImageOps.exif_transpose(src).convert("RGB")
            rgb.thumbnail((265, 265), Image.Resampling.LANCZOS)
        if spec["kind"] == "reference_images" and i == 0:
            role = "Reference"
        elif spec["kind"] == "text":
            role = f"Image {i + 1}"
        else:
            role = f"Option {spec['letters'][i - int(spec['kind'] == 'reference_images')]}"
        images.append({
            "image": np.asarray(rgb), "path": path, "role": role, "grid": hw,
            "attention": pa, "lens": pl, "ig": pi, "split": split, "top": top,
            "metrics": {
                "attention_mass": {str(k): float(v.sum()) for k, v in pa.items()},
                "attention_peak_xy": {str(k): list(map(int, np.unravel_index(v.argmax(), v.shape)[::-1]))
                                      for k, v in pa.items()},
                "corner_00_mass": {str(k): float(v[0, 0]) for k, v in pa.items()},
                "ig_sum": {str(k): float(v.sum()) for k, v in pi.items()},
                "u1_energy_fraction": float(singular[0] ** 2 / (singular**2).sum()),
                "u1_side_area_fraction": float(split.mean()), "u1_side_l14_positive_ig_fraction": side_mass,
            },
        })
    return {**case, "permutation": perm, "images": images, "ig_completeness": completeness}


def matrices(image, diagnostic):
    if diagnostic == "attention":
        a = image["attention"]
        return [*(a[k] for k in ATTENTION), a[15] - a[31]]
    if diagnostic in {"attribution", "lens"}:
        key = "ig" if diagnostic == "attribution" else "lens"
        return [image[key][k] for k in LENS]
    return [image["split"], image["ig"][14]]


def render_pair(pair, label, diagnostic, output):
    rows = [(case, image) for case in pair for image in case["images"]]
    cols = PANELS[diagnostic]
    n_cols = len(cols)
    fig, axes = plt.subplots(
        len(rows), n_cols, figsize=(n_cols * 2.08 + 1.56, len(rows) * 1.81 + 1.25),
        layout="constrained", squeeze=False,
    )
    fig.patch.set_facecolor("#f3f5f8")
    arrays = [matrices(image, diagnostic) for _, image in rows]
    case_scale = {}
    if diagnostic == "attention":
        scale = max(np.quantile(np.concatenate([a.ravel() for m in arrays for a in m[:-1]]), .99), 1e-12)
        scale_signed = max(np.quantile(np.abs(np.concatenate([m[-1].ravel() for m in arrays])), .99), 1e-12)
    elif diagnostic in {"attribution", "rollout"}:
        start = int(diagnostic == "rollout")
        for case in pair:
            values = [a.ravel() for im in case["images"] for a in matrices(im, diagnostic)[start:]]
            case_scale[case["index"]] = max(np.quantile(np.abs(np.concatenate(values)), .99), 1e-12)
        scale_signed = 1
    else:
        scale_signed = max(np.quantile(np.abs(np.concatenate(
            [a.ravel() for m in arrays for a in m])), .99), 1e-12)
    signed_map = unsigned_map = None
    for i, ((case, image), overlays) in enumerate(zip(rows, arrays, strict=True)):
        rgb = image["image"]
        current_scale = case_scale.get(case["index"], scale_signed)
        height, width = rgb.shape[:2]
        extent = (0, width, height, 0)
        for j, ax in enumerate(axes[i]):
            ax.imshow(rgb, extent=extent)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], loc="left", fontsize=9, fontweight="semibold")
            if j == 0:
                choice = case["letters"]
                preds = "/".join(choice[k] for k in case["predictions"])
                info = (f"{case['cohort'].title()} #{case['index']}\n{image['role']} · Gold {choice[case['gold']]}"
                        f"\nFull / VCD / CF\n{preds}")
                if case_scale:
                    info += f"\nIG clip ±{current_scale:.3g}"
                ax.text(-.06, .5, info, transform=ax.transAxes, ha="right", va="center",
                        fontsize=7.5, linespacing=1.3, color="#263548")
                continue
            array = overlays[j - 1]
            if diagnostic == "attention" and j < n_cols - 1:
                alpha = 0.8 * np.clip(array / scale, 0, 1)**0.45
                unsigned_map = ax.imshow(array, extent=extent, cmap="inferno", vmin=0, vmax=scale,
                                         interpolation="nearest", alpha=alpha)
            elif diagnostic == "rollout" and j == 1:
                ax.imshow(array, extent=extent, cmap="PiYG", vmin=0, vmax=1,
                          interpolation="nearest", alpha=0.37)
            else:
                alpha = 0.83 * np.clip(np.abs(array) / current_scale, 0, 1)**0.40
                signed_map = ax.imshow(array, extent=extent, cmap="RdBu_r",
                                       vmin=-current_scale, vmax=current_scale,
                                       interpolation="nearest", alpha=alpha)
            if diagnostic == "rollout":
                for contour, color in ((image["split"], "#65ffe4"), (image["top"], "#ffd630")):
                    if contour.min() != contour.max():
                        ys = (np.arange(contour.shape[0]) + .5) / contour.shape[0] * height
                        xs = (np.arange(contour.shape[1]) + .5) / contour.shape[1] * width
                        ax.contour(xs, ys, contour, [.5], colors=[color], linewidths=1.05)
    captions = {
        "attention": ("Final-query attention", "Blue in the difference panel indicates higher L31 attention"),
        "attribution": ("One-step pre-merger IG", "Fixed Gold − Foil margin · red raises the margin"),
        "lens": ("Visual-token Logit Lens", "Fixed Gold − Foil margin · red favors Gold"),
        "rollout": ("27-layer ViT rollout and L14 attribution", "Cyan: u1 split · yellow: top-decile positive IG"),
    }
    title, note = captions[diagnostic]
    fig.suptitle(f"{label.title()} rescue vs harm   |   {title}\n{note}",
                 fontsize=10.8, fontweight="semibold", linespacing=1.45)
    if unsigned_map is not None:
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, scale), cmap="inferno"),
                           ax=axes[:, 1:-1], location="bottom", shrink=.65, pad=.014)
        bar.set_label("Mean attention probability", size=8)
        bar.ax.tick_params(labelsize=7)
    if signed_map is not None:
        bar = fig.colorbar(plt.cm.ScalarMappable(
            norm=Normalize(-scale_signed, scale_signed), cmap="RdBu_r"),
            ax=axes[:, -1] if unsigned_map is not None else axes[:, 1:],
            location="bottom", shrink=.64, pad=.014)
        scale_label = "Fraction of case IG clip (listed by image)" if case_scale else "Signed value (99th percentile clip)"
        bar.set_label(scale_label, size=8)
        bar.ax.tick_params(labelsize=7)
    fig.savefig(output, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", required=True, type=Path)
    parser.add_argument("--discovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    torch.set_num_threads(3)
    protocols.ROOT = models.ROOT = args.resources.resolve()
    rows = protocols.load_rows("spinbench")
    pairs, counts = choose_cases(args.discovery)
    args.output.mkdir(parents=True, exist_ok=True)
    adapter = models.Qwen()
    adapter.model.requires_grad_(False)
    manifest = {"cohort_counts": counts, "vit_layers": 27, "pairs": {}}
    for label, cases in pairs.items():
        data = []
        for case in cases:
            print(f"extracting {case['cohort']} #{case['index']}", flush=True)
            data.append(image_diagnostics(adapter, rows[case["index"]], case, models.ROOT))
        for diagnostic in PANELS:
            render_pair(data, label, diagnostic, args.output / f"{label}-{diagnostic}.png")
        manifest["pairs"][label] = [
            {**case, "images": [{k: im[k] for k in ("role", "path", "grid", "metrics")}
                                for im in case["images"]]}
            for case in data
        ]
        write_json(args.output / "diagnostics.json", manifest)


if __name__ == "__main__":
    main()
