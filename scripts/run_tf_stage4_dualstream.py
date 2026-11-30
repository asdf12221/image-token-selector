"""Stage 4: Dual-Stream 2x2 Sign-Split De-Aliasing & Discriminative-Protected Gentle Denoising."""
import argparse
from collections import defaultdict
import contextlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(
    SHUFFLE_LLM_INPUT_TOKENS='0',
    SHUFFLE_IMAGE_PATCH_TOKENS='0',
    TOKENIZERS_PARALLELISM='false',
    HF_HUB_OFFLINE='1',
    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
)

OUT = Path('/home/jingyue/icml2027/projects/image-token-selector/results/training-free-discovery-20261130')
S4_DIR = OUT / 'stage4_rows'
sys.path.insert(0, str(OUT))

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.modeling_outputs import BaseModelOutputWithPooling

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import run_tf_stage3_aligned_gen as s3
except ImportError:
    import run_stage3_aligned_gen as s3

GEN_CONDS = (
    'full',
    'DS_avg_50',
    'DS_avg_sign',
    'DS_superpos_50',
    'DS_blend_50',
    'M_sup_50',
    'M_avg_50',
    'AB_gentle_prot',
)


class WeightedBatchLogitsProcessor(LogitsProcessor):
    """Combine parallel stream logits cleanly at every decoding step."""

    def __init__(self, weights):
        self.weights = tuple(float(w) for w in weights)

    def __call__(self, input_ids, scores):
        comb = torch.zeros_like(scores[0:1], dtype=torch.float32)
        for i, w in enumerate(self.weights):
            comb = comb + w * scores[i:i + 1].float()
        return comb.to(scores.dtype).expand_as(scores)


def op_split_50(points, p_means, s_list):
    """Exact disjoint 50/50 partition of Pre-Projector visual tokens by s_diff."""
    pos_out, neg_out = [], []
    for pts, pm, s in zip(points, p_means, s_list):
        idx = torch.argsort(s, descending=True, stable=True)
        k = max(1, len(s) // 2)
        pos_idx, neg_idx = idx[:k], idx[k:]
        rp = pm.float().expand_as(pts).clone()
        rn = pm.float().expand_as(pts).clone()
        rp[pos_idx] = pts[pos_idx].float()
        rn[neg_idx] = pts[neg_idx].float()
        pos_out.append(rp)
        neg_out.append(rn)
    return tuple(pos_out), tuple(neg_out)


def op_split_sign(points, p_means, s_list):
    """Exact disjoint sign partition (s > 0 vs s <= 0) of Pre-Projector tokens."""
    pos_out, neg_out = [], []
    for pts, pm, s in zip(points, p_means, s_list):
        mask = s > 0
        rp = pm.float().expand_as(pts).clone()
        rn = pm.float().expand_as(pts).clone()
        if mask.any():
            rp[mask] = pts[mask].float()
        if (~mask).any():
            rn[~mask] = pts[~mask].float()
        pos_out.append(rp)
        neg_out.append(rn)
    return tuple(pos_out), tuple(neg_out)


def op_gentle_protected(points, p_means, s_orth_list, s_diff_list):
    """Protect top-50% discriminative |s_diff| tokens; drop only s_orth < 0 among rest."""
    out = []
    for pts, pm, so, sd in zip(points, p_means, s_orth_list, s_diff_list):
        med = torch.median(sd.abs())
        keep = (sd.abs() >= med) | (so > 0)
        res = pm.float().expand_as(pts).clone()
        if keep.any():
            res[keep] = pts[keep].float()
        out.append(res)
    return tuple(out)


def run_item(adapter, item, raw_row, check_batch_parity=False, verbose=False):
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
        spec_or_perm, order1, letters_str, _gold, _moved = s3.blink_mod.permute('blink', raw_row, item['row_index'])
        assert order1 == item['order1'] and list(letters_str) == item['letters']
        sample1 = s3.protocols.sample('blink', spec_or_perm)
    else:
        spec_or_perm = s3.reorder(raw_row, item['order1'])
        assert spec_or_perm['image_order'] == item['image_order']
        sample1 = s3.protocols.sample('spinbench', spec_or_perm)

    feed1 = s3.prepare(adapter, sample1)
    pixels1 = feed1.pop('pixel_values')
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

    p_means = s3.per_image_means(points)
    with torch.no_grad():
        mean_pts = tuple(m.float().expand_as(x) for x, m in zip(points, p_means))
        mean_feats = project(mean_pts)
        del mean_pts

    K = len(item['letters'])
    bare_ids, paren_ids = [], []
    for ch in item['letters']:
        b_enc = tok.encode(ch, add_special_tokens=False)
        p_enc = tok.encode('(' + ch, add_special_tokens=False)
        assert len(b_enc) == 1 and len(p_enc) == 1
        bare_ids.append(b_enc[0])
        paren_ids.append(p_enc[0])

    all_ids = bare_ids + paren_ids
    W_all = lm_head.weight[all_ids]
    b_all = None if lm_head.bias is None else lm_head.bias[all_ids]

    def eval_marg_tensor(hl):
        raw = torch.nn.functional.linear(hl.to(W_all.device), W_all, b_all)[0, 0].float()
        z_bare, z_paren = raw[:K], raw[K:]
        return torch.logaddexp(z_bare, z_paren), z_bare, z_paren

    @torch.no_grad()
    def eval_marg_logits(mm_feats):
        model.model.rope_deltas = None
        hl = model.model(**aff1, mm_encoder_outputs=payload(mm_feats), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        zm, zb, zp = eval_marg_tensor(hl)
        return zm.cpu().numpy(), zb.cpu().numpy(), zp.cpu().numpy()

    z_full_marg, z_full_bare, z_full_paren = eval_marg_logits(full)
    z_mean_marg, _, _ = eval_marg_logits(mean_feats)
    dom_form = 'paren' if float(np.max(z_full_paren)) > float(np.max(z_full_bare)) else 'bare'
    top_order = np.argsort(z_full_marg)[::-1]
    c1, c2 = int(top_order[0]), int(top_order[1])
    _log(f'vision+logits dom={dom_form} c1={c1} c2={c2}')

    full_cpu = tuple(x.cpu() for x in full)
    mean_cpu = tuple(x.cpu() for x in mean_feats)
    points_cpu = tuple(x.cpu() for x in points)
    pmeans_cpu = tuple(x.cpu() for x in p_means)
    v_dev = points[0].device
    del full, mean_feats, points, p_means
    torch.cuda.empty_cache()

    use_cpu_save = aff1['input_ids'].shape[1] > 2000
    bwd_ctx = lambda: (torch.autograd.graph.save_on_cpu(pin_memory=False) if use_cpu_save else contextlib.nullcontext())

    def grad_of_scalar(scalar_fn, tag):
        pts_req = [x.to(v_dev).float().requires_grad_(True) for x in points_cpu]
        with bwd_ctx(), torch.enable_grad():
            model.model.rope_deltas = None
            hl = model.model(**aff1, mm_encoder_outputs=payload(project(pts_req)), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
            zm, _zb, _zp = eval_marg_tensor(hl)
            f_val = scalar_fn(zm).reshape(())
            g_raw = torch.autograd.grad(f_val, pts_req, create_graph=False)
        del hl, zm, f_val, pts_req
        g_cpu = [g.detach().float().cpu() for g in g_raw]
        del g_raw
        torch.cuda.empty_cache()
        _log(f'{tag} backward done')
        return g_cpu

    g_diff_cpu = grad_of_scalar(lambda z: z[c1] - z[c2], 'g_diff')
    g_sym_cpu = grad_of_scalar(lambda z: 0.5 * (z[c1] + z[c2]), 'g_top2') if K == 2 else grad_of_scalar(lambda z: z.mean(), 'g_sym')

    full = tuple(x.to(v_dev) for x in full_cpu)
    mean_feats = tuple(x.to(v_dev) for x in mean_cpu)
    points = tuple(x.to(v_dev) for x in points_cpu)
    p_means = tuple(x.to(v_dev) for x in pmeans_cpu)
    deltas = [x.float() - m.float() for x, m in zip(points, p_means)]
    g_diff = [g.to(v_dev) for g in g_diff_cpu]
    g_sym = [g.to(v_dev) for g in g_sym_cpu]
    del full_cpu, mean_cpu, points_cpu, pmeans_cpu, g_diff_cpu, g_sym_cpu

    g_orth = s3.gram_schmidt_orth(g_sym, g_diff)
    s_diff = [(d * g).sum(dim=-1) for d, g in zip(deltas, g_diff)]
    s_orth = [(d * g).sum(dim=-1) for d, g in zip(deltas, g_orth)]

    with torch.no_grad():
        pts_pos50, pts_neg50 = op_split_50(points, p_means, s_diff)
        pts_posS, pts_negS = op_split_sign(points, p_means, s_diff)
        pts_gentle = op_gentle_protected(points, p_means, s_orth, s_diff)
        f_pos50, f_neg50 = project(pts_pos50), project(pts_neg50)
        f_posS, f_negS = project(pts_posS), project(pts_negS)
        f_gentle = project(pts_gentle)
        m_sup_50 = tuple((a.float() + b.float() - c.float()).to(v_dtype) for a, b, c in zip(f_pos50, f_neg50, mean_feats))
        m_avg_50 = tuple((0.5 * (a.float() + b.float())).to(v_dtype) for a, b in zip(f_pos50, f_neg50))

    gentle_frac = round(
        sum(int(((sd.abs() >= torch.median(sd.abs())) | (so > 0)).sum()) for sd, so in zip(s_diff, s_orth))
        / max(1, sum(len(sd) for sd in s_diff)),
        4,
    )
    del points, p_means, deltas, g_diff, g_sym, g_orth, s_diff, s_orth
    del pts_pos50, pts_neg50, pts_posS, pts_negS, pts_gentle
    torch.cuda.empty_cache()

    @torch.no_grad()
    def gen_one(mm_feats):
        n_tok = feed1.input_ids.shape[1]
        budgets = s3.SB_BUDGETS if item['dataset'] == 'spinbench' else (s3.BL_BUDGET,)
        for bud in budgets:
            model.model.rope_deltas = None
            out_ids = model.generate(
                **feed1,
                mm_encoder_outputs=payload(mm_feats),
                do_sample=False,
                use_cache=True,
                max_new_tokens=bud,
            )[0, n_tok:].tolist()
            ended = bool(out_ids and out_ids[-1] in eos)
            text = tok.decode(out_ids, skip_special_tokens=True).strip()
            if ended:
                break
        torch.cuda.empty_cache()
        return text, ended, len(out_ids)

    @torch.no_grad()
    def gen_batched(feats_list, weights):
        B = len(feats_list)
        b_feed = {}
        for k, v in feed1.items():
            if torch.is_tensor(v):
                b_feed[k] = v.repeat(B, *([1] * (v.ndim - 1)))
            else:
                b_feed[k] = v
        b_payload = {'image': BaseModelOutputWithPooling(pooler_output=tuple(x for f in feats_list for x in f))}
        proc = LogitsProcessorList([WeightedBatchLogitsProcessor(weights)])
        n_tok = feed1.input_ids.shape[1]
        budgets = s3.SB_BUDGETS if item['dataset'] == 'spinbench' else (s3.BL_BUDGET,)
        for bud in budgets:
            model.model.rope_deltas = None
            out_ids = model.generate(
                **b_feed,
                mm_encoder_outputs=b_payload,
                do_sample=False,
                use_cache=True,
                max_new_tokens=bud,
                logits_processor=proc,
            )[0, n_tok:].tolist()
            ended = bool(out_ids and out_ids[-1] in eos)
            text = tok.decode(out_ids, skip_special_tokens=True).strip()
            if ended:
                break
        del b_feed, b_payload
        torch.cuda.empty_cache()
        return text, ended, len(out_ids)

    logits_out = {
        'full': [round(float(v), 5) for v in z_full_marg],
        'mean': [round(float(v), 5) for v in z_mean_marg],
    }
    for lname, fvec in (
        ('pos50', f_pos50),
        ('neg50', f_neg50),
        ('posS', f_posS),
        ('negS', f_negS),
        ('M_sup_50', m_sup_50),
        ('M_avg_50', m_avg_50),
        ('AB_gentle_prot', f_gentle),
    ):
        zm, _, _ = eval_marg_logits(fvec)
        logits_out[lname] = [round(float(v), 5) for v in zm]

    txt_full, end_full, ng_full = gen_one(full)
    if check_batch_parity:
        txt_par, end_par, ng_par = gen_batched([full, full], (0.5, 0.5))
        assert txt_par == txt_full and end_par == end_full and ng_par == ng_full, (
            f'Batch parity mismatch on {item["uid"]}: single={txt_full!r}({ng_full}) vs batch={txt_par!r}({ng_par})'
        )
        _log(f'PARITY_OK single==batch({txt_full!r})')

    gens_out = {}
    def _rec_gen(cname, txt, ended, ngen):
        g = s3.grade_prediction(item['dataset'], txt, ended, item, 'P1', spec_or_perm, None, None, None)
        g['gen_tokens'] = ngen
        gens_out[cname] = g
        _log(f'{cname} tok={ngen} ok={g["official_correct"]} pred={txt!r}')

    _rec_gen('full', txt_full, end_full, ng_full)
    _rec_gen('DS_avg_50', *gen_batched([f_pos50, f_neg50], (0.5, 0.5)))
    _rec_gen('DS_avg_sign', *gen_batched([f_posS, f_negS], (0.5, 0.5)))
    _rec_gen('DS_superpos_50', *gen_batched([f_pos50, f_neg50, mean_feats], (1.0, 1.0, -1.0)))
    _rec_gen('DS_blend_50', *gen_batched([full, f_pos50, f_neg50], (0.5, 0.25, 0.25)))
    _rec_gen('M_sup_50', *gen_one(m_sup_50))
    _rec_gen('M_avg_50', *gen_one(m_avg_50))
    _rec_gen('AB_gentle_prot', *gen_one(f_gentle))

    del full, mean_feats, f_pos50, f_neg50, f_posS, f_negS, f_gentle, m_sup_50, m_avg_50, feed1, aff1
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
        'dom_form': dom_form,
        'c1': c1,
        'c2': c2,
        'gentle_kept_frac': gentle_frac,
        'logits': logits_out,
        'gens': gens_out,
    }


def run_smoke():
    items = s3.load_stage1_items()
    want_uids = ['sb_00002', 'sb_00012', 'val_Forensic_Detection_72', 'val_Art_Style_19']
    picked = [x for x in items if x['uid'] in set(want_uids)]
    picked.sort(key=lambda x: want_uids.index(x['uid']))
    assert len(picked) == 4, f'Expected 4 smoke items, got {[x["uid"] for x in picked]}'

    sb_rows = s3.load_all_spinbench_rows()
    bl_rows = s3.load_needed_blink_rows([x['row_index'] for x in picked if x['dataset'] == 'blink'])

    adapter = s3.LowMemQwen(max_mib=10500)
    s3.checkpoint_decoder_for_attribution(adapter.model)

    for g in range(adapter.n_gpus):
        torch.cuda.reset_peak_memory_stats(g)

    for it in picked:
        t0 = time.time()
        raw_row = sb_rows[it['row_index']] if it['dataset'] == 'spinbench' else bl_rows[it['row_index']]
        rec = run_item(adapter, it, raw_row, check_batch_parity=True, verbose=True)
        dt = time.time() - t0
        peaks = [round(torch.cuda.max_memory_allocated(g) / (1024 ** 3), 2) for g in range(adapter.n_gpus)]
        print(
            f"[SMOKE4 {dt:.2f}s] {it['uid']} peaks_GiB={peaks} | full={rec['gens']['full']['official_correct']} "
            f"DS_avg50={rec['gens']['DS_avg_50']['official_correct']} DS_sup50={rec['gens']['DS_superpos_50']['official_correct']} "
            f"DS_blend50={rec['gens']['DS_blend_50']['official_correct']} M_sup50={rec['gens']['M_sup_50']['official_correct']} "
            f"gentle={rec['gens']['AB_gentle_prot']['official_correct']}",
            flush=True,
        )
        assert rec['gens']['full']['official_correct'] == it['hist_full_correct'], 'Mismatch with hist_full_correct!'
        assert max(peaks) <= 18.0, f'GPU peak exceeded 18.0 GiB: {peaks}'


def run_all(shard=0, num_shards=1):
    S4_DIR.mkdir(parents=True, exist_ok=True)
    items = s3.load_stage1_items()
    my_items = [it for k, it in enumerate(items) if k % num_shards == shard]
    sb_rows = s3.load_all_spinbench_rows()
    bl_rows = s3.load_needed_blink_rows([x['row_index'] for x in my_items if x['dataset'] == 'blink'])

    adapter = s3.LowMemQwen(max_mib=10500)
    s3.checkpoint_decoder_for_attribution(adapter.model)

    t0 = time.time()
    done_mine = 0
    for idx, it in enumerate(my_items):
        out_p = S4_DIR / f'{it["plan_id"]:04d}.json'
        if out_p.exists():
            continue
        raw_row = sb_rows[it['row_index']] if it['dataset'] == 'spinbench' else bl_rows[it['row_index']]
        rec = run_item(adapter, it, raw_row)
        tmp_p = out_p.with_suffix(f'.tmp.{os.getpid()}')
        tmp_p.write_text(json.dumps(rec))
        tmp_p.replace(out_p)
        done_mine += 1
        if done_mine % 10 == 0 or idx == len(my_items) - 1:
            done_total = len(list(S4_DIR.glob('*.json')))
            peaks = [round(torch.cuda.max_memory_allocated(g) / (1024 ** 3), 2) for g in range(adapter.n_gpus)]
            print(
                f'[Stage4 shard={shard}/{num_shards}] mine={idx + 1}/{len(my_items)} '
                f'global={done_total}/{len(items)} ({time.time() - t0:.1f}s) max_peaks_GiB={peaks}',
                flush=True,
            )


def evaluate_stage4(recs, field='official_correct'):
    n = len(recs)
    ok_map = defaultdict(list)

    for r in recs:
        for cname in GEN_CONDS:
            ok_map[cname].append(bool(r['gens'][cname][field]))

        # Post-hoc logit-level dual-stream scores
        zf = np.asarray(r['logits']['full'], dtype=np.float64)
        zm = np.asarray(r['logits']['mean'], dtype=np.float64)
        zp50 = np.asarray(r['logits']['pos50'], dtype=np.float64)
        zn50 = np.asarray(r['logits']['neg50'], dtype=np.float64)
        zps = np.asarray(r['logits']['posS'], dtype=np.float64)
        zns = np.asarray(r['logits']['negS'], dtype=np.float64)

        logit_combos = {
            'logit_full': zf,
            'logit_avg_50': 0.5 * (zp50 + zn50),
            'logit_superpos_50': zp50 + zn50 - zm,
            'logit_blend_50': 0.5 * zf + 0.25 * zp50 + 0.25 * zn50,
            'logit_avg_sign': 0.5 * (zps + zns),
            'logit_superpos_sign': zps + zns - zm,
            'logit_gentle_prot': np.asarray(r['logits']['AB_gentle_prot'], dtype=np.float64),
        }
        for lname, vec in logit_combos.items():
            ok_map[lname].append(r['letters'][int(np.argmax(vec))] == r['reordered_gold'])

    base_full = ok_map['full']
    hist_full = [bool(r['hist_full_correct']) for r in recs]
    hist_mean = [bool(r['hist_mean_correct']) for r in recs]

    table = []
    for m, ok in ok_map.items():
        acc = sum(ok) / n
        gf = sum(a and not b for a, b in zip(ok, base_full))
        lf = sum(not a and b for a, b in zip(ok, base_full))
        table.append({
            'method': m,
            'correct': sum(ok),
            'n': n,
            'acc_pct': round(acc * 100, 2),
            'delta_full_pp': round((acc - sum(base_full) / n) * 100, 2),
            'gained_vs_full': gf,
            'lost_vs_full': lf,
            'mcnemar_p': round(s3.mcnemar_exact(gf, lf), 5),
        })
    table.sort(key=lambda x: (-x['acc_pct'], x['method']))
    ref = {
        'hist_full_pct': round(sum(hist_full) / n * 100, 2),
        'stage4_full_pct': round(sum(base_full) / n * 100, 2),
        'hist_gold_oracle_pct': round(sum(hist_mean) / n * 100, 2),
        'mean_gentle_kept_frac': round(sum(r['gentle_kept_frac'] for r in recs) / n, 4),
    }
    return ref, table


def analyze():
    recs = [json.loads(p.read_text()) for p in sorted(S4_DIR.glob('*.json'))]
    assert len(recs) == 346, f'Expected 346 Stage 4 rows, found {len(recs)}'

    summary = {}
    for sname, sub in [
        ('combined_346', recs),
        ('spinbench_174', [r for r in recs if r['dataset'] == 'spinbench']),
        ('blink_172', [r for r in recs if r['dataset'] == 'blink']),
    ]:
        ref_off, tbl_off = evaluate_stage4(sub, 'official_correct')
        ref_trm, tbl_trm = evaluate_stage4(sub, 'terminal_correct')
        summary[sname] = {
            'official': {'ref': ref_off, 'table': tbl_off},
            'terminal': {'ref': ref_trm, 'table': tbl_trm},
        }
        print(f'\n==================== STAGE 4 {sname} (OFFICIAL, n={len(sub)}) ====================')
        print(
            f'Refs: hist_full={ref_off["hist_full_pct"]}% | full={ref_off["stage4_full_pct"]}% | '
            f'ORACLE={ref_off["hist_gold_oracle_pct"]}% | gentle_kept={ref_off["mean_gentle_kept_frac"]}'
        )
        print(f'{"Method":<22} {"Acc%":>6} {"vsFull":>8} {"G/L":>9} {"p_val":>8}')
        for r in tbl_off:
            gl = f'+{r["gained_vs_full"]}/-{r["lost_vs_full"]}'
            print(f'{r["method"]:<22} {r["acc_pct"]:>6.2f} {r["delta_full_pp"]:>+8.2f} {gl:>9} {r["mcnemar_p"]:>8.4f}')

    (OUT / 'stage4_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nSaved stage4_summary.json', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('smoke', 'run', 'analyze'), required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args()
    if args.mode == 'smoke':
        run_smoke()
    elif args.mode == 'run':
        run_all(shard=args.shard, num_shards=args.num_shards)
    else:
        analyze()


if __name__ == '__main__':
    main()
