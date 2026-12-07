"""Stage 5: Cross-Dataset Verification on CV-Bench (256) & EmbSpatial-Bench (256) (<= 4 GPUs)."""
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

REPO = Path('/home/jingyue/icml2027/projects/image-token-selector')
RES = Path('/home/jingyue/icml2027')
PREV_OUT = REPO / 'results/training-free-discovery-20261130'
HIST_DIR = REPO / 'results/cross-dataset-pre-ig-option-reorder-20261120'
OUT = REPO / 'results/training-free-cross-datasets-20261130'
ROWS_DIR = OUT / 'rows'

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(PREV_OUT))

import numpy as np
import torch
from transformers import LogitsProcessorList
from transformers.modeling_outputs import BaseModelOutputWithPooling

from evaluation import protocols
from evaluation.visual_ig import checkpoint_decoder_for_attribution, per_image_means
from scripts.audit_cross_dataset_pre_ig_option_reorder import label_text_echo
import run_cross_dataset_pre_ig_option_reorder as cross_mod
from scripts.run_pre_ig_option_reorder import explicit_terminal_letter
from scripts.run_visual_ig_ablation import prepare

try:
    import run_tf_stage3_aligned_gen as s3
    import run_tf_stage4_dualstream as s4
except ImportError:
    import run_stage3_aligned_gen as s3
    import run_stage4_dualstream as s4

protocols.ROOT = RES
GEN_BUDGETS = (512, 4096)

GEN_CONDS = (
    'full',
    'DS_avg_50',
    'DS_avg_sign',
    'DS_block_sign',
    'DS_blend_50',
    'M_sup_50',
    'M_avg_50',
    'ab1pos',
)


def op_block_selective_sign(points, p_means, s_list, merge=4):
    """Split ONLY 2x2 Merger blocks that actually mix positive & negative s_diff."""
    pos_out, neg_out = [], []
    conflict_blocks, total_blocks = 0, 0
    for pts, pm, s in zip(points, p_means, s_list):
        sb = s.view(-1, merge)
        has_pos = (sb > 0).any(dim=-1, keepdim=True)
        has_neg = (sb <= 0).any(dim=-1, keepdim=True)
        is_conflict = has_pos & has_neg
        conflict_blocks += int(is_conflict.sum())
        total_blocks += sb.shape[0]
        keep_pos = ((~is_conflict) | (sb > 0)).reshape(-1)
        keep_neg = ((~is_conflict) | (sb <= 0)).reshape(-1)
        rp = pm.float().expand_as(pts).clone()
        rn = pm.float().expand_as(pts).clone()
        rp[keep_pos] = pts[keep_pos].float()
        rn[keep_neg] = pts[keep_neg].float()
        pos_out.append(rp)
        neg_out.append(rn)
    return tuple(pos_out), tuple(neg_out), round(conflict_blocks / max(1, total_blocks), 4)


def load_plan():
    manifest = json.loads((HIST_DIR / 'manifest.json').read_text())
    items = []
    for pid, it in enumerate(manifest['plan']):
        hist_p = HIST_DIR / 'rows' / it['task'] / f'{it["row_index"]:05d}.json'
        hrec = json.loads(hist_p.read_text())
        order1 = it['new_to_original']
        letters = list('ABCDEF'[:len(order1)])
        gold_orig = hrec['gold']
        reordered_gold = letters[order1.index(letters.index(gold_orig))]
        items.append({
            'plan_id': pid,
            'dataset': it['task'],
            'row_index': it['row_index'],
            'uid': f'{it["task"]}_{it["row_index"]:05d}',
            'stratum': it['stratum'],
            'order1': order1,
            'letters': letters,
            'gold_orig': gold_orig,
            'reordered_gold': reordered_gold,
            'hist_full_terminal': bool(hrec['conditions']['reordered_full']['terminal_correct']),
            'hist_mean_terminal': bool(hrec['conditions']['reordered_mean']['terminal_correct']),
            'hist_full_pred': hrec['conditions']['reordered_full']['prediction'],
            'hist_mean_pred': hrec['conditions']['reordered_mean']['prediction'],
        })
    return items


def build_swapped_spec(task, spec1, order1, letters, c1, c2):
    order2 = list(order1)
    order2[c1], order2[c2] = order2[c2], order2[c1]
    if task == 'cv_bench':
        opts1 = list(spec1['choices'])
        opts2 = list(opts1)
        opts2[c1], opts2[c2] = opts2[c2], opts2[c1]
        tail1 = '\n'.join(f'({k}) {v}' for k, v in zip(letters, opts1))
        tail2 = '\n'.join(f'({k}) {v}' for k, v in zip(letters, opts2))
        assert spec1['prompt'].endswith('\n' + tail1)
        spec2 = dict(spec1, choices=opts2, prompt=spec1['prompt'][:-len(tail1)] + tail2)
    else:
        opts1 = list(spec1['answer_options'])
        opts2 = list(opts1)
        opts2[c1], opts2[c2] = opts2[c2], opts2[c1]
        spec2 = dict(spec1, answer_options=opts2)
    return spec2, order2


def grade_one(task, text, ended, prompt_text, order, letters, gold_orig, p_tag='P1', c1=None, c2=None):
    letter, rule = explicit_terminal_letter(text)
    letters_str = ''.join(letters)
    mapped_term = letters[order[letters.index(letter)]] if letter in letters else None
    term_ok = (mapped_term == gold_orig)

    echo_letter = label_text_echo(
        {'prediction': text, 'mapped_original_letter': mapped_term, 'generation': {'budget_exhausted': not ended}},
        prompt_text, task, letters_str,
    )
    mapped_echo = letters[order[letters.index(echo_letter)]] if echo_letter in letters else None
    echo_ok = term_ok or (mapped_echo == gold_orig)

    term_idx_raw = letters.index(letter) if letter in letters else None
    echo_use = letter if letter in letters else (echo_letter if echo_letter in letters else None)
    echo_idx_raw = letters.index(echo_use) if echo_use in letters else None

    def _unswap(ix):
        if p_tag != 'P2' or ix is None:
            return ix
        if ix == c1:
            return c2
        if ix == c2:
            return c1
        return ix

    return {
        'prediction': text,
        'ended_with_eos': ended,
        'terminal_correct': bool(term_ok),
        'echo_correct': bool(echo_ok),
        'terminal_idx_p1': _unswap(term_idx_raw),
        'echo_idx_p1': _unswap(echo_idx_raw),
        'rule': rule,
    }


def run_item(adapter, item, raw_row, check_parity=False, verbose=False):
    t_item = time.time()

    def _log(msg):
        if verbose:
            print(f'  [{time.time() - t_item:.1f}s] {item["uid"]}: {msg}', flush=True)

    model = adapter.model
    tok = adapter.processor.tokenizer
    vision = model.model.visual
    lm_head = model.lm_head
    merge = model.config.vision_config.spatial_merge_size ** 2
    assert merge == 4
    eos_ids = model.generation_config.eos_token_id
    eos = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)

    task = item['dataset']
    spec1, order1, letters_str = cross_mod.permute(task, raw_row, item['row_index'])
    assert order1 == item['order1'] and list(letters_str) == item['letters']
    sample1 = protocols.sample(task, spec1)
    prompt1_text = sample1['content'][-1]['text']

    feed1 = prepare(adapter, sample1)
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

    p_means = per_image_means(points)
    with torch.no_grad():
        mean_pts = tuple(m.float().expand_as(x) for x, m in zip(points, p_means))
        mean_feats = project(mean_pts)
        del mean_pts

    K = len(item['letters'])
    bare_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in item['letters']]
    paren_ids = [tok.encode('(' + ch, add_special_tokens=False)[0] for ch in item['letters']]
    all_ids = bare_ids + paren_ids
    W_all = lm_head.weight[all_ids]
    b_all = None if lm_head.bias is None else lm_head.bias[all_ids]

    def eval_marg_tensor(hl):
        raw = torch.nn.functional.linear(hl.to(W_all.device), W_all, b_all)[0, 0].float()
        z_bare, z_paren = raw[:K], raw[K:]
        return torch.logaddexp(z_bare, z_paren), z_bare, z_paren

    @torch.no_grad()
    def eval_marg_logits(aff_dict, mm_feats):
        model.model.rope_deltas = None
        hl = model.model(**aff_dict, mm_encoder_outputs=payload(mm_feats), use_cache=False, return_dict=True).last_hidden_state[:, -1:, :]
        zm, zb, zp = eval_marg_tensor(hl)
        return zm.cpu().numpy(), zb.cpu().numpy(), zp.cpu().numpy()

    z_full_P1, z_bare_P1, z_paren_P1 = eval_marg_logits(aff1, full)
    z_mean_P1, _, _ = eval_marg_logits(aff1, mean_feats)
    dom_form = 'paren' if float(np.max(z_paren_P1)) > float(np.max(z_bare_P1)) else 'bare'
    top_order = np.argsort(z_full_P1)[::-1]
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
        pts_pos50, pts_neg50 = s4.op_split_50(points, p_means, s_diff)
        pts_posS, pts_negS = s4.op_split_sign(points, p_means, s_diff)
        pts_bpos, pts_bneg, conflict_frac = op_block_selective_sign(points, p_means, s_diff, merge=merge)
        pts_ab1pos = s3.op_sign(points, p_means, s_orth)

        f_pos50, f_neg50 = project(pts_pos50), project(pts_neg50)
        f_posS, f_negS = project(pts_posS), project(pts_negS)
        f_bpos, f_bneg = project(pts_bpos), project(pts_bneg)
        f_ab1pos = project(pts_ab1pos)
        m_sup_50 = tuple((a.float() + b.float() - c.float()).to(v_dtype) for a, b, c in zip(f_pos50, f_neg50, mean_feats))
        m_avg_50 = tuple((0.5 * (a.float() + b.float())).to(v_dtype) for a, b in zip(f_pos50, f_neg50))

    del points, p_means, deltas, g_diff, g_sym, g_orth, s_diff, s_orth
    del pts_pos50, pts_neg50, pts_posS, pts_negS, pts_bpos, pts_bneg, pts_ab1pos
    torch.cuda.empty_cache()

    spec2, order2 = build_swapped_spec(task, spec1, order1, item['letters'], c1, c2)
    sample2 = protocols.sample(task, spec2)
    prompt2_text = sample2['content'][-1]['text']
    feed2 = prepare(adapter, sample2)
    feed2.pop('pixel_values')
    aff2 = dict(feed2)
    aff2['position_ids'], _ = model.model.get_rope_index(
        input_ids=aff2['input_ids'],
        mm_token_type_ids=aff2['mm_token_type_ids'],
        image_grid_thw=aff2['image_grid_thw'],
        attention_mask=aff2['attention_mask'],
    )
    z_full_P2, _, _ = eval_marg_logits(aff2, full)

    @torch.no_grad()
    def gen_one(feed, mm_feats):
        n_tok = feed.input_ids.shape[1]
        for bud in GEN_BUDGETS:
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
        torch.cuda.empty_cache()
        return text, ended, len(out_ids)

    @torch.no_grad()
    def gen_batched(feats_list, weights):
        B = len(feats_list)
        b_feed = {
            k: (v.repeat(B, *([1] * (v.ndim - 1))) if torch.is_tensor(v) else v)
            for k, v in feed1.items()
        }
        b_payload = {'image': BaseModelOutputWithPooling(pooler_output=tuple(x for f in feats_list for x in f))}
        proc = LogitsProcessorList([s4.WeightedBatchLogitsProcessor(weights)])
        n_tok = feed1.input_ids.shape[1]
        for bud in GEN_BUDGETS:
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
        'full_P1': [round(float(v), 5) for v in z_full_P1],
        'full_P2': [round(float(v), 5) for v in z_full_P2],
        'mean_P1': [round(float(v), 5) for v in z_mean_P1],
    }
    for lname, fvec in (
        ('pos50', f_pos50), ('neg50', f_neg50),
        ('posS', f_posS), ('negS', f_negS),
        ('bpos', f_bpos), ('bneg', f_bneg),
        ('ab1pos', f_ab1pos),
    ):
        zm, _, _ = eval_marg_logits(aff1, fvec)
        logits_out[lname] = [round(float(v), 5) for v in zm]

    txt_full, end_full, ng_full = gen_one(feed1, full)
    if check_parity:
        txt_par, end_par, ng_par = gen_batched([full, full], (0.5, 0.5))
        assert txt_par == txt_full and end_par == end_full and ng_par == ng_full, (
            f'Batch parity mismatch on {item["uid"]}: {txt_full!r} vs {txt_par!r}'
        )
        _log(f'PARITY_OK({txt_full!r})')

    gens_out = {}

    def _rec_p1(cname, txt, ended, ngen):
        g = grade_one(task, txt, ended, prompt1_text, order1, item['letters'], item['gold_orig'], 'P1')
        g['gen_tokens'] = ngen
        gens_out[cname] = g
        _log(f'{cname} tok={ngen} term={g["terminal_correct"]} echo={g["echo_correct"]} pred={txt!r}')

    _rec_p1('full', txt_full, end_full, ng_full)
    _rec_p1('DS_avg_50', *gen_batched([f_pos50, f_neg50], (0.5, 0.5)))
    _rec_p1('DS_avg_sign', *gen_batched([f_posS, f_negS], (0.5, 0.5)))
    _rec_p1('DS_block_sign', *gen_batched([f_bpos, f_bneg], (0.5, 0.5)))
    _rec_p1('DS_blend_50', *gen_batched([full, f_pos50, f_neg50], (0.5, 0.25, 0.25)))
    _rec_p1('M_sup_50', *gen_one(feed1, m_sup_50))
    _rec_p1('M_avg_50', *gen_one(feed1, m_avg_50))
    _rec_p1('ab1pos', *gen_one(feed1, f_ab1pos))

    txt_p2, end_p2, ng_p2 = gen_one(feed2, full)
    g2 = grade_one(task, txt_p2, end_p2, prompt2_text, order2, item['letters'], item['gold_orig'], 'P2', c1, c2)
    g2['gen_tokens'] = ng_p2
    gens_out['full_P2'] = g2
    _log(f'full_P2 tok={ng_p2} term={g2["terminal_correct"]} echo={g2["echo_correct"]} pred={txt_p2!r}')

    del full, mean_feats, f_pos50, f_neg50, f_posS, f_negS, f_bpos, f_bneg, f_ab1pos, m_sup_50, m_avg_50, feed1, feed2, aff1, aff2
    torch.cuda.empty_cache()

    return {
        **item,
        'dom_form': dom_form,
        'c1': c1,
        'c2': c2,
        'conflict_block_frac': conflict_frac,
        'logits': logits_out,
        'gens': gens_out,
    }


def run_smoke():
    items = load_plan()
    picked = [x for x in items if x['dataset'] == 'cv_bench'][:2] + [x for x in items if x['dataset'] == 'embspatial'][:2]
    rows_by_task = {t: protocols.load_rows(t) for t in ('cv_bench', 'embspatial')}

    adapter = s3.LowMemQwen(max_mib=10500)
    checkpoint_decoder_for_attribution(adapter.model)

    for g in range(adapter.n_gpus):
        torch.cuda.reset_peak_memory_stats(g)

    for it in picked:
        t0 = time.time()
        rec = run_item(adapter, it, rows_by_task[it['dataset']][it['row_index']], check_parity=True, verbose=True)
        dt = time.time() - t0
        peaks = [round(torch.cuda.max_memory_allocated(g) / (1024 ** 3), 2) for g in range(adapter.n_gpus)]
        print(
            f"[SMOKE5 {dt:.2f}s] {it['uid']} conflict={rec['conflict_block_frac']} peaks_GiB={peaks} | "
            f"hist_full={it['hist_full_terminal']} full={rec['gens']['full']['terminal_correct']} "
            f"DS50={rec['gens']['DS_avg_50']['terminal_correct']} DSblk={rec['gens']['DS_block_sign']['terminal_correct']}",
            flush=True,
        )
        assert rec['gens']['full']['terminal_correct'] == it['hist_full_terminal'], 'Mismatch vs hist_full_terminal!'
        assert max(peaks) <= 16.0, f'Peak exceeded 16 GiB: {peaks}'


def run_all(shard=0, num_shards=2):
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    items = load_plan()
    my_items = [it for k, it in enumerate(items) if k % num_shards == shard]
    rows_by_task = {t: protocols.load_rows(t) for t in ('cv_bench', 'embspatial')}

    adapter = s3.LowMemQwen(max_mib=10500)
    checkpoint_decoder_for_attribution(adapter.model)

    t0 = time.time()
    done_mine = 0
    for idx, it in enumerate(my_items):
        out_p = ROWS_DIR / f'{it["plan_id"]:04d}.json'
        if out_p.exists():
            continue
        rec = run_item(adapter, it, rows_by_task[it['dataset']][it['row_index']])
        tmp_p = out_p.with_suffix(f'.tmp.{os.getpid()}')
        tmp_p.write_text(json.dumps(rec))
        tmp_p.replace(out_p)
        done_mine += 1
        if done_mine % 15 == 0 or idx == len(my_items) - 1:
            done_total = len(list(ROWS_DIR.glob('*.json')))
            peaks = [round(torch.cuda.max_memory_allocated(g) / (1024 ** 3), 2) for g in range(adapter.n_gpus)]
            print(
                f'[Stage5 shard={shard}/{num_shards}] mine={idx + 1}/{len(my_items)} '
                f'global={done_total}/{len(items)} ({time.time() - t0:.1f}s) max_peaks_GiB={peaks}',
                flush=True,
            )


def evaluate_stage5(recs, field='echo_correct'):
    n = len(recs)
    ok_map = defaultdict(list)
    idx_key = 'echo_idx_p1' if field == 'echo_correct' else 'terminal_idx_p1'
    flips = 0

    for r in recs:
        for cname in GEN_CONDS:
            ok_map[cname].append(bool(r['gens'][cname][field]))
        ok_map['full_P2'].append(bool(r['gens']['full_P2'][field]))

        c1, c2 = r['c1'], r['c2']
        g1, g2 = r['gens']['full'], r['gens']['full_P2']
        i1, i2 = g1[idx_key], g2[idx_key]
        if i1 != i2:
            flips += 1
        z1 = np.asarray(r['logits']['full_P1'], dtype=np.float64)
        z2 = np.asarray(r['logits']['full_P2'], dtype=np.float64)
        z2_u = z2.copy()
        z2_u[c1], z2_u[c2] = z2_u[c2], z2_u[c1]
        z_avg = 0.5 * (z1 + z2_u)
        if i1 == i2 or i2 is None:
            b0_ok = bool(g1[field])
        elif i1 is None:
            b0_ok = bool(g2[field])
        else:
            b0_ok = bool(g1[field]) if z_avg[i1] >= z_avg[i2] else bool(g2[field])
        ok_map['B0_full_swap_gen'].append(b0_ok)

        zp50, zn50 = np.asarray(r['logits']['pos50']), np.asarray(r['logits']['neg50'])
        zbp, zbn = np.asarray(r['logits']['bpos']), np.asarray(r['logits']['bneg'])
        zm = np.asarray(r['logits']['mean_P1'])
        for lname, vec in (
            ('logit_full', z1),
            ('logit_DS_avg_50', 0.5 * (zp50 + zn50)),
            ('logit_DS_block', 0.5 * (zbp + zbn)),
            ('logit_DS_superpos', zp50 + zn50 - zm),
        ):
            ok_map[lname].append(r['letters'][int(np.argmax(vec))] == r['reordered_gold'])

    base_full = ok_map['full']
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
        'stage5_full_pct': round(sum(base_full) / n * 100, 2),
        'hist_full_terminal_pct': round(sum(r['hist_full_terminal'] for r in recs) / n * 100, 2),
        'hist_oracle_terminal_pct': round(sum(r['hist_mean_terminal'] for r in recs) / n * 100, 2),
        'mean_conflict_block_frac': round(sum(r['conflict_block_frac'] for r in recs) / n, 4),
        'full_order_flip_pct': round(flips / n * 100, 2),
    }
    return ref, table


def analyze():
    recs = [json.loads(p.read_text()) for p in sorted(ROWS_DIR.glob('*.json'))]
    assert len(recs) == 512, f'Expected 512 Stage 5 rows, found {len(recs)}'
    summary = {}
    for sname, sub in [
        ('combined_512', recs),
        ('cv_bench_256', [r for r in recs if r['dataset'] == 'cv_bench']),
        ('embspatial_256', [r for r in recs if r['dataset'] == 'embspatial']),
    ]:
        ref_t, tbl_t = evaluate_stage5(sub, 'terminal_correct')
        ref_e, tbl_e = evaluate_stage5(sub, 'echo_correct')
        summary[sname] = {
            'terminal': {'ref': ref_t, 'table': tbl_t},
            'echo': {'ref': ref_e, 'table': tbl_e},
        }
        print(f'\n==================== STAGE 5 {sname} (ECHO / OFFICIAL, n={len(sub)}) ====================')
        print(
            f'Refs: full(echo)={ref_e["stage5_full_pct"]}% | full(term)={ref_t["stage5_full_pct"]}% '
            f'(hist={ref_t["hist_full_terminal_pct"]}%) | ORACLE(term)={ref_t["hist_oracle_terminal_pct"]}% | '
            f'conflict_blocks={ref_e["mean_conflict_block_frac"]*100:.1f}% | flips={ref_e["full_order_flip_pct"]}%'
        )
        print(f'{"Method":<20} {"Echo%":>6} {"dEcho":>7} {"G/L_e":>9} {"p_e":>7} | {"Term%":>6} {"dTerm":>7} {"G/L_t":>9} {"p_t":>7}')
        tmap = {x['method']: x for x in tbl_t}
        for r in tbl_e:
            rt = tmap[r['method']]
            gle = f'+{r["gained_vs_full"]}/-{r["lost_vs_full"]}'
            glt = f'+{rt["gained_vs_full"]}/-{rt["lost_vs_full"]}'
            print(
                f'{r["method"]:<20} {r["acc_pct"]:>6.2f} {r["delta_full_pp"]:>+7.2f} {gle:>9} {r["mcnemar_p"]:>7.4f} | '
                f'{rt["acc_pct"]:>6.2f} {rt["delta_full_pp"]:>+7.2f} {glt:>9} {rt["mcnemar_p"]:>7.4f}'
            )
    (OUT / 'stage5_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nSaved stage5_summary.json', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('smoke', 'run', 'analyze'), required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=2)
    args = ap.parse_args()
    if args.mode == 'smoke':
        run_smoke()
    elif args.mode == 'run':
        run_all(shard=args.shard, num_shards=args.num_shards)
    else:
        analyze()


if __name__ == '__main__':
    main()
