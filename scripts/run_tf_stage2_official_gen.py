"""Stage 2: Official Free-Form Generation Verification for Training-Free Discovery (Low-VRAM 4-GPU)."""
import argparse
from collections import defaultdict
import contextlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

os.environ.update(
    SHUFFLE_LLM_INPUT_TOKENS='0',
    SHUFFLE_IMAGE_PATCH_TOKENS='0',
    TOKENIZERS_PARALLELISM='false',
    HF_HUB_OFFLINE='1',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
)

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
OUT = REPO / 'results/training-free-discovery-20261130'
S2_DIR = OUT / 'stage2_rows'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'results/new-datasets-pre-ig-option-reorder-20261120/source/scripts'))

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutputWithPooling
from qwen_vl_utils import process_vision_info

from evaluation import protocols
from evaluation.visual_ig import (
    activation_offload,
    checkpoint_decoder_for_attribution,
    per_image_means,
)
from scripts.run_pre_ig_option_reorder import explicit_terminal_letter, reorder
from scripts.run_visual_ig_ablation import prepare
import run_new_pre_ig_option_reorder as blink_mod

protocols.ROOT = RES

SB_BUDGETS = (512, 4096)
BL_BUDGET = 128


class LowMemQwen:
    """Balanced multi-GPU adapter so shared GPUs stay safe."""
    def __init__(self, max_mib=None):
        n = torch.cuda.device_count()
        assert n >= 2, f'Expected >=2 visible GPUs, got {n}'
        if max_mib is None:
            max_mib = 11000 if n == 2 else 5500
        self.n_gpus = n
        self.torch = torch
        self.process_vision_info = process_vision_info
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(RES / 'models/Qwen3.5-9B'),
            dtype=torch.bfloat16,
            device_map='balanced',
            max_memory={i: f'{max_mib}MiB' for i in range(n)},
            attn_implementation='sdpa',
            local_files_only=True,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(str(RES / 'models/Qwen3.5-9B'), local_files_only=True)
        self.device = self.model.get_input_embeddings().weight.device
        print(f'LOWMEM_DEVICE_MAP ({n} GPUs, {max_mib}MiB)', getattr(self.model, 'hf_device_map', {}), flush=True)


def load_all_spinbench_rows():
    lines = (RES / 'datasets/SpinBench/test.jsonl').read_text().splitlines()
    return [json.loads(line) for line in lines]


def load_needed_blink_rows(needed_indices):
    needed = set(needed_indices)
    out = {}
    gidx = 0
    for pf in sorted((RES / 'datasets/BLINK').rglob('val-*.parquet')):
        tbl = pq.read_table(pf)
        n_rows = tbl.num_rows
        if any((gidx + i) in needed for i in range(n_rows)):
            sub = pf.parent.name
            rows = tbl.to_pylist()
            for i, r in enumerate(rows):
                if (gidx + i) in needed:
                    r['sub_task'] = sub
                    out[gidx + i] = r
        gidx += n_rows
    return out


def load_stage1_items():
    items = []
    for p in sorted((OUT / 'rows').glob('*.json')):
        items.append(json.loads(p.read_text()))
    return items


def op_top_pct(points, p_means, s_list, pct):
    out = []
    for pts, pm, s in zip(points, p_means, s_list):
        n = len(s)
        k = max(1, (n * pct) // 100)
        idx = torch.topk(s, k, largest=True).indices
        res = pm.float().expand_as(pts).clone()
        res[idx] = pts[idx].float()
        out.append(res)
    return tuple(out)


def op_sign(points, p_means, s_list):
    out = []
    for pts, pm, s in zip(points, p_means, s_list):
        mask = s > 0
        res = pm.float().expand_as(pts).clone()
        if mask.any():
            res[mask] = pts[mask].float()
        out.append(res)
    return tuple(out)


def build_swapped_test_and_grade_meta(adapter, item, raw_row, spec_or_perm, c1, c2, sizes):
    ds = item['dataset']
    letters = item['letters']
    if ds == 'blink':
        prompt = spec_or_perm['prompt']
        matches = list(re.finditer(r'(?m)^\(([A-F])\)[ \t]+([^\n]+)', prompt))
        displayed = [m[2].strip() for m in matches]
        swapped_disp = list(displayed)
        swapped_disp[c1], swapped_disp[c2] = swapped_disp[c2], swapped_disp[c1]
        q = prompt
        for match, val in reversed(list(zip(matches, swapped_disp, strict=True))):
            q = q[:match.start(2)] + val + q[match.end(2):]
        # Inference copy contains zero gold changes; grading copy updates order & answer post-hoc
        swap_infer_row = dict(spec_or_perm, prompt=q)
        swap_sample = protocols.sample('blink', swap_infer_row)
        img_perm = list(range(len(sizes)))

        order2 = list(item['order1'])
        order2[c1], order2[c2] = order2[c2], order2[c1]
        gold_p2 = letters[order2.index(letters.index(item['gold_orig']))]
        swapped_choices = list(spec_or_perm['choices'])
        swapped_choices[c1], swapped_choices[c2] = swapped_choices[c2], swapped_choices[c1]
        grade_p2_meta = {
            'doc': dict(swap_infer_row, choices=swapped_choices, answer=f'({gold_p2})'),
            'options': swapped_choices,
            'order': order2,
        }
    else:
        order2 = list(item['order1'])
        order2[c1], order2[c2] = order2[c2], order2[c1]
        spec2 = reorder(raw_row, order2)
        kind = spec_or_perm['kind']
        if kind == 'text':
            img_perm = list(range(len(sizes)))
        else:
            first = int(kind == 'reference_images')
            img_perm = list(range(len(sizes)))
            img_perm[first + c1], img_perm[first + c2] = img_perm[first + c2], img_perm[first + c1]
            assert spec2['image_order'] == [spec_or_perm['image_order'][m] for m in img_perm]
        swap_sample = protocols.sample('spinbench', spec2)
        gold_p2 = letters[order2.index(letters.index(item['gold_orig']))]
        grade_p2_meta = {'gold_p2': gold_p2, 'order': order2}

    feed2 = prepare(adapter, swap_sample)
    return feed2, img_perm, grade_p2_meta


def grade_prediction(ds, text, ended, item, p_tag, spec_or_perm, grade_p2_meta, c1, c2):
    letters = item['letters']
    if ds == 'blink':
        if p_tag == 'P1':
            res = blink_mod.grade(
                'blink', spec_or_perm, text, letters,
                spec_or_perm['choices'], item['order1'], item['gold_orig'], ended,
            )
        else:
            res = blink_mod.grade(
                'blink', grade_p2_meta['doc'], text, letters,
                grade_p2_meta['options'], grade_p2_meta['order'], item['gold_orig'], ended,
            )
        off_l = res['official_letter']
        term_l = res['terminal_letter'] or res['echo_letter']
        off_idx_raw = letters.index(off_l) if off_l in letters else None
        term_idx_raw = letters.index(term_l) if term_l in letters else None
        if p_tag == 'P2':
            def unswap_idx(ix):
                if ix == c1:
                    return c2
                if ix == c2:
                    return c1
                return ix
            off_idx_p1 = unswap_idx(off_idx_raw)
            term_idx_p1 = unswap_idx(term_idx_raw)
        else:
            off_idx_p1 = off_idx_raw
            term_idx_p1 = term_idx_raw
        return {
            'prediction': text,
            'ended_with_eos': ended,
            'official_correct': bool(res['official_correct']),
            'terminal_correct': bool(res['terminal_correct']),
            'official_idx_p1': off_idx_p1,
            'terminal_idx_p1': term_idx_p1,
            'rule': res['terminal_rule'],
        }
    else:
        letter, rule = explicit_terminal_letter(text)
        idx_raw = letters.index(letter) if letter in letters else None
        if p_tag == 'P2':
            expected_gold = grade_p2_meta['gold_p2']
            idx_p1 = (c2 if idx_raw == c1 else (c1 if idx_raw == c2 else idx_raw))
        else:
            expected_gold = item['reordered_gold']
            idx_p1 = idx_raw
        ok = (letter == expected_gold) if letter in letters else False
        return {
            'prediction': text,
            'ended_with_eos': ended,
            'official_correct': ok,
            'terminal_correct': ok,
            'official_idx_p1': idx_p1,
            'terminal_idx_p1': idx_p1,
            'rule': rule,
        }


def run_item(adapter, item, raw_row, verbose=False):
    t_item = time.time()
    def _log(msg):
        if verbose:
            print(f'  [{time.time() - t_item:.1f}s] {item["uid"]}: {msg}', flush=True)
    model = adapter.model
    tok = adapter.processor.tokenizer
    vision = model.model.visual
    lm_head = model.lm_head
    merge = model.config.vision_config.spatial_merge_size ** 2
    eos_ids = model.generation_config.eos_token_id
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)

    if item['dataset'] == 'blink':
        spec_or_perm, order1, letters_str, _gold, _moved = blink_mod.permute('blink', raw_row, item['row_index'])
        assert order1 == item['order1'] and list(letters_str) == item['letters']
        sample1 = protocols.sample('blink', spec_or_perm)
    else:
        spec_or_perm = reorder(raw_row, item['order1'])
        assert spec_or_perm['image_order'] == item['image_order']
        sample1 = protocols.sample('spinbench', spec_or_perm)

    feed1 = prepare(adapter, sample1)
    pixels1 = feed1.pop('pixel_values')
    grids1 = feed1.image_grid_thw.tolist()
    aff1 = dict(feed1)
    aff1['position_ids'], _ = model.model.get_rope_index(
        input_ids=aff1['input_ids'],
        mm_token_type_ids=aff1['mm_token_type_ids'],
        image_grid_thw=aff1['image_grid_thw'],
        attention_mask=aff1['attention_mask'],
    )

    with torch.no_grad():
        v_out = model.model.get_image_features(pixels1, feed1.image_grid_thw, return_dict=True)
        full = tuple(v_out.pooler_output)
        sizes = [len(x) for x in full]
        points = tuple(v_out.last_hidden_state.split([s * merge for s in sizes]))
        v_dtype = full[0].dtype
    del pixels1, v_out

    def project(xs):
        return vision.merger(torch.cat([x.to(v_dtype) for x in xs])).split(sizes)

    def payload(xs):
        return {'image': BaseModelOutputWithPooling(pooler_output=tuple(xs))}

    p_means = per_image_means(points)
    with torch.no_grad():
        mean_pts = tuple(m.float().expand_as(x) for x, m in zip(points, p_means))
        mean_feats = project(mean_pts)
        del mean_pts

    cand_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in item['letters']]
    cand_t = torch.tensor(cand_ids, device=lm_head.weight.device, dtype=torch.long)

    @torch.no_grad()
    def eval_logits(aff_dict, mm_feats):
        model.model.rope_deltas = None
        hl = model.model(**aff_dict, mm_encoder_outputs=payload(mm_feats), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        logits = lm_head(hl.to(lm_head.weight.device))[0, 0].float()
        return logits.index_select(0, cand_t).cpu().numpy()

    z_full_P1 = eval_logits(aff1, full)
    z_mean_P1 = eval_logits(aff1, mean_feats)
    _log('vision+logits_P1 done')
    top_order = np.argsort(z_full_P1)[::-1]
    c1, c2 = int(top_order[0]), int(top_order[1])

    # Offload cached tensors to CPU during backward
    full_cpu = tuple(x.cpu() for x in full)
    mean_cpu = tuple(x.cpu() for x in mean_feats)
    points_cpu = tuple(x.cpu() for x in points)
    pmeans_cpu = tuple(x.cpu() for x in p_means)
    v_dev = points[0].device
    del full, mean_feats, points, p_means
    torch.cuda.empty_cache()

    use_cpu_save = aff1['input_ids'].shape[1] > 2000
    bwd_ctx = lambda: (torch.autograd.graph.save_on_cpu(pin_memory=False) if use_cpu_save else contextlib.nullcontext())

    w_sym = lm_head.weight[cand_ids].float().mean(dim=0, keepdim=True).to(lm_head.weight.dtype)
    b_sym = None if lm_head.bias is None else lm_head.bias[cand_ids].float().mean(dim=0, keepdim=True).to(lm_head.weight.dtype)
    pts_req = [x.to(v_dev).float().requires_grad_(True) for x in points_cpu]
    with bwd_ctx(), torch.enable_grad():
        model.model.rope_deltas = None
        h_sym = model.model(**aff1, mm_encoder_outputs=payload(project(pts_req)), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        f_sym = torch.nn.functional.linear(h_sym.to(w_sym.device), w_sym, b_sym).float().reshape(())
        g_sym_raw = torch.autograd.grad(f_sym, pts_req, create_graph=False)
    del h_sym, f_sym, pts_req
    g_sym_cpu = [g.detach().float().cpu() for g in g_sym_raw]
    del g_sym_raw
    torch.cuda.empty_cache()
    _log('g_sym backward done')

    w_diff = (lm_head.weight[cand_ids[c1]] - lm_head.weight[cand_ids[c2]]).unsqueeze(0).to(lm_head.weight.dtype)
    b_diff = None if lm_head.bias is None else (lm_head.bias[cand_ids[c1]:cand_ids[c1] + 1] - lm_head.bias[cand_ids[c2]:cand_ids[c2] + 1])
    pts_req2 = [x.to(v_dev).float().requires_grad_(True) for x in points_cpu]
    with bwd_ctx(), torch.enable_grad():
        model.model.rope_deltas = None
        h_diff = model.model(**aff1, mm_encoder_outputs=payload(project(pts_req2)), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        f_diff = torch.nn.functional.linear(h_diff.to(w_diff.device), w_diff, b_diff).float().reshape(())
        g_diff_raw = torch.autograd.grad(f_diff, pts_req2, create_graph=False)
    del h_diff, f_diff, pts_req2
    g_diff_cpu = [g.detach().float().cpu() for g in g_diff_raw]
    del g_diff_raw
    torch.cuda.empty_cache()
    _log('g_diff backward done')

    # Restore to GPU & construct Pre-Projector variants
    full = tuple(x.to(v_dev) for x in full_cpu)
    mean_feats = tuple(x.to(v_dev) for x in mean_cpu)
    points = tuple(x.to(v_dev) for x in points_cpu)
    p_means = tuple(x.to(v_dev) for x in pmeans_cpu)
    deltas = [x.float() - m.float() for x, m in zip(points, p_means)]
    g_sym = [g.to(v_dev) for g in g_sym_cpu]
    g_diff = [g.to(v_dev) for g in g_diff_cpu]
    del full_cpu, mean_cpu, points_cpu, pmeans_cpu, g_sym_cpu, g_diff_cpu

    s_sym, s_orth = [], []
    for j in range(len(points)):
        s_sym.append((deltas[j] * g_sym[j]).sum(dim=-1))
        coeff = (g_sym[j] * g_diff[j]).sum(dim=-1, keepdim=True) / (g_diff[j].pow(2).sum(dim=-1, keepdim=True) + 1e-12)
        go = g_sym[j] - coeff * g_diff[j]
        s_orth.append((deltas[j] * go).sum(dim=-1))

    with torch.no_grad():
        feats_ab1 = project(op_top_pct(points, p_means, s_orth, 50))
        feats_ab1pos = project(op_sign(points, p_means, s_orth))
        feats_a2 = project(op_sign(points, p_means, s_sym))
    del points, p_means, deltas, g_sym, g_diff, s_sym, s_orth

    # Build swapped prompt feed2
    feed2, img_perm, grade_p2_meta = build_swapped_test_and_grade_meta(
        adapter, item, raw_row, spec_or_perm, c1, c2, sizes
    )
    feed2.pop('pixel_values')
    assert feed2.image_grid_thw.tolist() == [grids1[m] for m in img_perm]
    aff2 = dict(feed2)
    aff2['position_ids'], _ = model.model.get_rope_index(
        input_ids=aff2['input_ids'],
        mm_token_type_ids=aff2['mm_token_type_ids'],
        image_grid_thw=aff2['image_grid_thw'],
        attention_mask=aff2['attention_mask'],
    )
    swap_feats = lambda xs: tuple(xs[m] for m in img_perm)

    z_mean_P2 = eval_logits(aff2, swap_feats(mean_feats))
    z_full_P2 = eval_logits(aff2, swap_feats(full))

    @torch.no_grad()
    def gen_one(feed, mm_feats):
        n_tok = feed.input_ids.shape[1]
        budgets = SB_BUDGETS if item['dataset'] == 'spinbench' else (BL_BUDGET,)
        for bud in budgets:
            model.model.rope_deltas = None
            out_ids = model.generate(
                **feed,
                mm_encoder_outputs=payload(mm_feats),
                do_sample=False,
                use_cache=True,
                max_new_tokens=bud,
            )[0, n_tok:].tolist()
            ended = bool(out_ids and out_ids[-1] in eos)
            text = tok.decode(out_ids, skip_special_tokens=True).strip()
            if ended:
                break
        return text, ended, len(out_ids)

    cond_feats = {
        'full': full,
        'ab1': feats_ab1,
        'ab1pos': feats_ab1pos,
        'a2': feats_a2,
    }

    logits_out = {
        'full_P1': [round(float(v), 5) for v in z_full_P1],
        'full_P2': [round(float(v), 5) for v in z_full_P2],
        'mean_P1': [round(float(v), 5) for v in z_mean_P1],
        'mean_P2': [round(float(v), 5) for v in z_mean_P2],
    }
    gens_out = {}

    for cname, fvec in cond_feats.items():
        if cname != 'full':
            logits_out[f'{cname}_P1'] = [round(float(v), 5) for v in eval_logits(aff1, fvec)]
            logits_out[f'{cname}_P2'] = [round(float(v), 5) for v in eval_logits(aff2, swap_feats(fvec))]

        txt1, end1, ngen1 = gen_one(feed1, fvec)
        g1 = grade_prediction(item['dataset'], txt1, end1, item, 'P1', spec_or_perm, grade_p2_meta, c1, c2)
        g1['gen_tokens'] = ngen1
        gens_out[f'{cname}_P1'] = g1
        _log(f'{cname}_P1 gen_toks={ngen1} ok={g1["official_correct"]}')

        txt2, end2, ngen2 = gen_one(feed2, swap_feats(fvec))
        g2 = grade_prediction(item['dataset'], txt2, end2, item, 'P2', spec_or_perm, grade_p2_meta, c1, c2)
        g2['gen_tokens'] = ngen2
        gens_out[f'{cname}_P2'] = g2
        _log(f'{cname}_P2 gen_toks={ngen2} ok={g2["official_correct"]}')

    del full, mean_feats, feats_ab1, feats_ab1pos, feats_a2, feed1, feed2, aff1, aff2
    torch.cuda.empty_cache()

    return {
        'plan_id': item['plan_id'],
        'dataset': item['dataset'],
        'row_index': item['row_index'],
        'uid': item['uid'],
        'stratum': item['stratum'],
        'letters': item['letters'],
        'reordered_gold': item['reordered_gold'],
        'hist_full_correct': item['hist_full_correct'],
        'hist_mean_correct': item['hist_mean_correct'],
        'c1': c1,
        'c2': c2,
        'logits': logits_out,
        'gens': gens_out,
    }


def run_smoke():
    items = load_stage1_items()
    picked = [x for x in items if x['dataset'] == 'spinbench'][:2] + [x for x in items if x['dataset'] == 'blink'][:2]
    sb_rows = load_all_spinbench_rows()
    bl_rows = load_needed_blink_rows([x['row_index'] for x in picked if x['dataset'] == 'blink'])

    adapter = LowMemQwen(max_mib=5500)
    checkpoint_decoder_for_attribution(adapter.model)

    for g in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(g)

    for it in picked:
        t0 = time.time()
        raw_row = sb_rows[it['row_index']] if it['dataset'] == 'spinbench' else bl_rows[it['row_index']]
        rec = run_item(adapter, it, raw_row, verbose=True)
        dt = time.time() - t0
        peaks = [round(torch.cuda.max_memory_allocated(g) / (1024 ** 3), 2) for g in range(4)]
        print(
            f"[SMOKE {dt:.2f}s] {it['uid']} peaks_GiB={peaks} | hist_full={it['hist_full_correct']} "
            f"full_P1={rec['gens']['full_P1']['official_correct']} ab1_P1={rec['gens']['ab1_P1']['official_correct']} "
            f"a2_P1={rec['gens']['a2_P1']['official_correct']}",
            flush=True,
        )
        assert max(peaks) <= 8.5, f'GPU peak exceeded 8.5 GiB: {peaks}'


def run_all(reverse=False):
    S2_DIR.mkdir(parents=True, exist_ok=True)
    items = load_stage1_items()
    if reverse:
        items = list(reversed(items))
    sb_rows = load_all_spinbench_rows()
    bl_rows = load_needed_blink_rows([x['row_index'] for x in items if x['dataset'] == 'blink'])

    adapter = LowMemQwen()
    checkpoint_decoder_for_attribution(adapter.model)

    t0 = time.time()
    for idx, it in enumerate(items):
        out_p = S2_DIR / f'{it["plan_id"]:04d}.json'
        if out_p.exists():
            continue
        raw_row = sb_rows[it['row_index']] if it['dataset'] == 'spinbench' else bl_rows[it['row_index']]
        rec = run_item(adapter, it, raw_row)
        tmp_p = out_p.with_suffix(f'.tmp.{os.getpid()}')
        tmp_p.write_text(json.dumps(rec))
        tmp_p.replace(out_p)
        if (idx + 1) % 10 == 0 or idx == len(items) - 1:
            done_cnt = len(list(S2_DIR.glob('*.json')))
            peaks = [round(torch.cuda.max_memory_allocated(g) / (1024 ** 3), 2) for g in range(adapter.n_gpus)]
            print(f'[Stage2 rev={reverse}] {done_cnt}/{len(items)} ({time.time() - t0:.1f}s) max_peaks_GiB={peaks}', flush=True)


def mcnemar_exact(gained, lost):
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    p_half = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_half)


def evaluate_stage2(recs, field='official_correct'):
    n = len(recs)
    ok_map = defaultdict(list)
    flip_rates = defaultdict(int)

    for r in recs:
        c1, c2 = r['c1'], r['c2']
        zm1 = np.asarray(r['logits']['mean_P1'], dtype=np.float64)
        zm2 = np.asarray(r['logits']['mean_P2'], dtype=np.float64)

        def unswap(v):
            u = np.array(v, dtype=np.float64)
            u[c1], u[c2] = u[c2], u[c1]
            return u

        zm_avg = 0.5 * (zm1 + unswap(zm2))
        idx_key = 'official_idx_p1' if field == 'official_correct' else 'terminal_idx_p1'

        for cname in ('full', 'ab1', 'ab1pos', 'a2'):
            g1 = r['gens'][f'{cname}_P1']
            g2 = r['gens'][f'{cname}_P2']
            ok_map[f'{cname}_P1'].append(bool(g1[field]))
            ok_map[f'{cname}_P2'].append(bool(g2[field]))

            z1 = np.asarray(r['logits'][f'{cname}_P1'], dtype=np.float64)
            z2 = np.asarray(r['logits'][f'{cname}_P2'], dtype=np.float64)
            z_avg = 0.5 * (z1 + unswap(z2))
            z_net = z_avg - 0.5 * zm_avg

            i1, i2 = g1[idx_key], g2[idx_key]
            if i1 != i2:
                flip_rates[cname] += 1

            # Zero-hyperparameter consensus / debiased-logit tie-breaker
            if i1 == i2:
                chosen_ok = bool(g1[field])
                chosen_net_ok = bool(g1[field])
            elif i1 is None:
                chosen_ok = bool(g2[field])
                chosen_net_ok = bool(g2[field])
            elif i2 is None:
                chosen_ok = bool(g1[field])
                chosen_net_ok = bool(g1[field])
            else:
                chosen_ok = bool(g1[field]) if z_avg[i1] >= z_avg[i2] else bool(g2[field])
                chosen_net_ok = bool(g1[field]) if z_net[i1] >= z_net[i2] else bool(g2[field])

            m_base = 'B0_full_swap_gen' if cname == 'full' else f'{cname}_swap_gen'
            m_net = 'B0_full_swap_submean_gen' if cname == 'full' else f'{cname}_swap_submean_gen'
            ok_map[m_base].append(chosen_ok)
            ok_map[m_net].append(chosen_net_ok)

            # Also track logit argmax variants for P1 and debiased swap-avg
            ok_map[f'{cname}_logit_P1'].append(r['letters'][int(np.argmax(z1))] == r['reordered_gold'])
            ok_map[f'{cname}_logit_swap'].append(r['letters'][int(np.argmax(z_avg))] == r['reordered_gold'])

    base_full = ok_map['full_P1']
    base_b0 = ok_map['B0_full_swap_gen']
    hist_full = [bool(r['hist_full_correct']) for r in recs]
    hist_mean = [bool(r['hist_mean_correct']) for r in recs]

    table = []
    for m, ok in ok_map.items():
        acc = sum(ok) / n
        gf = sum(a and not b for a, b in zip(ok, base_full))
        lf = sum(not a and b for a, b in zip(ok, base_full))
        gb0 = sum(a and not b for a, b in zip(ok, base_b0))
        lb0 = sum(not a and b for a, b in zip(ok, base_b0))
        table.append({
            'method': m,
            'correct': sum(ok),
            'n': n,
            'acc_pct': round(acc * 100, 2),
            'delta_full_pp': round((acc - sum(base_full) / n) * 100, 2),
            'gained_vs_full': gf,
            'lost_vs_full': lf,
            'mcnemar_p': round(mcnemar_exact(gf, lf), 5),
            'delta_b0_pp': round((acc - sum(base_b0) / n) * 100, 2),
            'g_l_vs_b0': f'+{gb0}/-{lb0}',
        })
    table.sort(key=lambda x: (-x['acc_pct'], x['method']))
    ref = {
        'hist_full_pct': round(sum(hist_full) / n * 100, 2),
        'stage2_full_P1_pct': round(sum(base_full) / n * 100, 2),
        'hist_gold_oracle_pct': round(sum(hist_mean) / n * 100, 2),
        'order_flip_rates_pct': {k: round(v / n * 100, 2) for k, v in flip_rates.items()},
    }
    return ref, table


def analyze():
    recs = [json.loads(p.read_text()) for p in sorted(S2_DIR.glob('*.json'))]
    assert len(recs) == 346, f'Expected 346 Stage 2 rows, found {len(recs)}'
    summary = {}
    for sname, sub in [
        ('combined_346', recs),
        ('spinbench_174', [r for r in recs if r['dataset'] == 'spinbench']),
        ('blink_172', [r for r in recs if r['dataset'] == 'blink']),
    ]:
        ref_off, tbl_off = evaluate_stage2(sub, 'official_correct')
        ref_trm, tbl_trm = evaluate_stage2(sub, 'terminal_correct')
        summary[sname] = {
            'official': {'ref': ref_off, 'table': tbl_off},
            'terminal': {'ref': ref_trm, 'table': tbl_trm},
        }
        print(f'\n==================== STAGE 2 {sname} (OFFICIAL, n={len(sub)}) ====================')
        print(f'Refs: hist_full={ref_off["hist_full_pct"]}% | full_P1={ref_off["stage2_full_P1_pct"]}% | ORACLE={ref_off["hist_gold_oracle_pct"]}% | flips={ref_off["order_flip_rates_pct"]}')
        print(f'{"Method":<26} {"Acc%":>6} {"vsFull":>8} {"G/L":>9} {"p_val":>8} {"vsB0":>8} {"G/L_B0":>9}')
        for r in tbl_off:
            print(
                f'{r["method"]:<26} {r["acc_pct"]:>6.2f} {r["delta_full_pp"]:>+8.2f} '
                f'{("+" + str(r["gained_vs_full"]) + "/-" + str(r["lost_vs_full"])):>9} '
                f'{r["mcnemar_p"]:>8.4f} {r["delta_b0_pp"]:>+8.2f} {r["g_l_vs_b0"]:>9}'
            )
    (OUT / 'stage2_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nSaved stage2_summary.json', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('smoke', 'run', 'analyze'), required=True)
    ap.add_argument('--reverse', action='store_true')
    args = ap.parse_args()
    if args.mode == 'smoke':
        run_smoke()
    elif args.mode == 'run':
        run_all(reverse=args.reverse)
    else:
        analyze()


if __name__ == '__main__':
    main()
