"""Infer with the per-image intersection of all prompt-candidate IG selections."""
import argparse
import collections
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_visual_ig_ablation import write_json
from scripts.run_ig_answer_confidence import sha, FEATURES, PERCENTS

SOURCE = ROOT / 'results/all-answer-ig-confidence-20261106'
DEFAULT_OUT = ROOT / 'results/shared-option-tokens-spinbench-20261106'
PYTHON = ROOT / '.venv-vsibench/bin/python'
SCRIPT = Path(__file__).resolve()
DEPENDENCIES = [str(SCRIPT.relative_to(ROOT)), 'scripts/run_ig_answer_confidence.py',
                'scripts/run_visual_ig_ablation.py', 'evaluation/visual_ig.py',
                'evaluation/models.py', 'evaluation/protocols.py']
SMOKE = [0, 138, 158, 394]
SEED = 20261106


def read(path):
    return json.loads(path.read_text())


def intersect_masks(letters, conditions, percent):
    """No label argument: every prompt candidate contributes equally."""
    assert len(letters) >= 2 and len(set(letters)) == len(letters)
    cs = {c['target_option']: c for c in conditions if c['keep_percent'] == percent}
    assert set(cs) == set(letters)
    sizes = [x['tokens'] for x in cs[letters[0]]['checks']]
    assert all([x['tokens'] for x in cs[a]['checks']] == sizes for a in letters)
    masks = []
    for image, n in enumerate(sizes):
        selections = []
        for a in letters:
            check = cs[a]['checks'][image]
            ids = check['kept_indices']
            assert len(ids) == len(set(ids)) == check['retained'] == n * percent // 100
            assert all(0 <= x < n for x in ids)
            selections.append(set(ids))
        shared = set.intersection(*selections)
        assert all(shared <= s for s in selections)
        masks.append(sorted(shared))
    return sizes, masks


def verify(out):
    m = read(out / 'manifest.json')
    for name, digest in m['source_sha256'].items():
        assert sha(ROOT / name) == digest, name
    assert sha(out / 'plan.jsonl') == m['plan_sha256']
    assert sha(ROOT / 'datasets/SpinBench/test.jsonl') == m['dataset_sha256']
    return m


def prepare(out):
    if (out / 'manifest.json').exists():
        return verify(out)
    assert read(SOURCE / 'run_status.json')['status'] == 'complete'
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for p in sorted((SOURCE / 'rows').glob('*/result.json')):
        r = read(p)
        assert r['complete']
        conditions = []
        previous = None
        for percent in PERCENTS:
            sizes, masks = intersect_masks(r['letters'], r['conditions'], percent)
            if previous is not None:
                assert all(set(a) <= set(b) for a, b in zip(previous, masks))
            previous = masks
            controls = []
            for image, (n, mask) in enumerate(zip(sizes, masks)):
                # One fixed permutation per image; matched counts are nested across ratios.
                perm = list(range(n))
                rng = random.Random(f'{SEED}:{r["row_index"]}:{image}')
                rng.shuffle(perm)
                controls.append(sorted(perm[:len(mask)]))
            conditions.extend([dict(kind='shared_all', source_keep_percent=percent, indices=masks),
                               dict(kind='matched_random', source_keep_percent=percent, indices=controls)])
        plan.append(dict(row_index=r['row_index'], task=r['task'], letters=r['letters'], gold=r['gold'],
                         tokens_per_image=sizes, features_sha256=r['features_sha256'],
                         source_row_sha256=sha(p), baseline_full=r['baseline_full'], conditions=conditions))
        if len(plan) % 500 == 0:
            print('prepared', len(plan), flush=True)
    assert len(plan) == 2739 and [x['row_index'] for x in plan] == list(range(2739))
    encoded = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in plan)
    (out / 'plan.jsonl').write_text(encoded)
    m = dict(protocol='all-option-token-intersection-v1', expected=len(plan), model='Qwen3.5-9B',
             source=str(SOURCE), source_percentages=list(PERCENTS),
             mask='For each image, intersect the recorded top-token indices across every candidate parsed from the prompt.',
             label_policy='Labels only score predictions; all candidate masks contribute symmetrically, with no label-dependent selection.',
             empty_intersection='Keep no original vectors for that image; replace every position by original same-image mean. No forced minimum.',
             replacement='Same-image original feature mean: FP32 mean cast to BF16. Keep original selected vectors, positions and text.',
             inference='Single next-token forward; argmax candidate letter logits under the original prompt, thinking disabled; no free text generation.',
             random_control='Fixed per-image random permutation, prefix length exactly matches intersection size; one seed, not optimized.',
             seed=SEED, controls=['full_original', 'all_mean', 'matched_random_per_image'], smoke_indices=SMOKE,
             expected_by_option_count=dict(collections.Counter(str(len(x['letters'])) for x in plan)),
             dataset_sha256=sha(ROOT / 'datasets/SpinBench/test.jsonl'),
             plan_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
             source_sha256={p: sha(ROOT / p) for p in DEPENDENCIES})
    for name in DEPENDENCIES:
        dest = out / 'sources' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    write_json(out / 'manifest.json', m)
    (out / 'README.md').write_text(
        '# 全候选共同 token 保留推理\n\n'
        '对每题每图，取全部候选答案 IG 选区的严格交集。分别使用原选区 10%、25%、50%、75% 四档；'
        '实际保留比例由交集决定，并非仍保留原比例。其余视觉 token 用同图原始特征均值替换，文本和位置不变。'
        '空交集直接使用全均值，不补 token。标签仅用于评分。\n\n'
        '沿用前轮 Qwen3.5-9B、BF16、SDPA、原提示和候选字母 next-token logits argmax；不自由生成文本。'
        '每档增加每图数量完全匹配的固定随机选区对照，同时评测完整原图及全均值。随机对照为单一种子。\n\n'
        '四题验证覆盖二/三/四选项和最高总视觉 token 数输入；验证实际均值填充、保留向量不变、'
        '原图 logits 与缓存一致、概率归一化、空交集与全均值一致、原图重复前向一致，之后扩展到四卡。'
        '部分结果受题目顺序影响，须等待完整汇总。\n\n'
        '- [运行状态](run_status.json)\n- [结果对比](comparison.md)\n- [汇总](summary.json)\n')
    return m


def summarize(out, require_complete=False):
    m = verify(out)
    plan = [json.loads(x) for x in (out / 'plan.jsonl').read_text().splitlines()]
    rows = []
    for item in plan:
        p = out / 'rows' / f'{item["row_index"]:05d}' / 'result.json'
        if not p.exists():
            continue
        r = read(p)
        assert r['complete'] and r['plan_sha256'] == m['plan_sha256']
        assert r['row_index'] == item['row_index'] and r['gold'] == item['gold']
        assert len(r['conditions']) == 8
        assert r['baseline_cache_max_logit_error'] <= 1e-6
        for expected, c in zip(item['conditions'], r['conditions']):
            assert (expected['kind'], expected['source_keep_percent']) == (c['kind'], c['source_keep_percent'])
            assert c['indices'] == expected['indices']
            assert c['retained_per_image'] == [len(x) for x in expected['indices']]
            assert abs(sum(c['option_probabilities'].values()) - 1) < 1e-10
            assert c['candidate_correct'] == (c['predicted_option'] == r['gold'])
        rows.append(r)

    def metrics(subset):
        groups = []
        for kind in ['shared_all', 'matched_random']:
            for percent in PERCENTS:
                selected = [next(c for c in r['conditions'] if c['kind'] == kind and c['source_keep_percent'] == percent) for r in subset]
                count = len(subset)
                if not count:
                    continue
                correct = sum(c['candidate_correct'] for c in selected)
                base = sum(r['baseline_full']['candidate_correct'] for r in subset)
                mean_correct = sum(r['baseline_all_mean']['candidate_correct'] for r in subset)
                gains = sum(c['candidate_correct'] and not r['baseline_full']['candidate_correct'] for c, r in zip(selected, subset))
                losses = sum(not c['candidate_correct'] and r['baseline_full']['candidate_correct'] for c, r in zip(selected, subset))
                other_kind = 'matched_random' if kind == 'shared_all' else 'shared_all'
                others = [next(c for c in r['conditions'] if c['kind'] == other_kind and c['source_keep_percent'] == percent) for r in subset]
                groups.append(dict(kind=kind, source_keep_percent=percent, count=count, correct=correct,
                    accuracy=correct/count, baseline_correct=base, baseline_accuracy=base/count,
                    delta_pp=100*(correct-base)/count, gains=gains, losses=losses,
                    all_mean_accuracy=mean_correct/count,
                    paired_other_accuracy=sum(c['candidate_correct'] for c in others)/count,
                    delta_vs_other_pp=100*(correct-sum(c['candidate_correct'] for c in others))/count,
                    mean_retained_fraction=statistics.mean(sum(c['retained_per_image'])/sum(r['tokens_per_image']) for c,r in zip(selected,subset)),
                    mean_retained_tokens=statistics.mean(sum(c['retained_per_image']) for c in selected),
                    zero_token_rows=sum(sum(c['retained_per_image'])==0 for c in selected),
                    mean_gold_probability=statistics.mean(c['option_probabilities'][r['gold']] for c,r in zip(selected,subset))))
        return groups

    complete = len(rows) == m['expected']
    if require_complete:
        assert complete, (len(rows), m['expected'])
    result = dict(updated_at=time.strftime('%F %T'), completed=len(rows), expected=m['expected'], complete=complete,
                  overall=metrics(rows),
                  by_option_count={str(n): metrics([r for r in rows if len(r['letters'])==n]) for n in [2,3,4]},
                  by_task={t:metrics([r for r in rows if r['task']==t]) for t in sorted(set(r['task'] for r in rows))})
    write_json(out / 'summary.json', result)
    lines = ['# 仅保留全部候选共同 token 的推理', '',
             f'更新时间：{result["updated_at"]}；完成 {len(rows)}/{m["expected"]}；全量完成：{complete}。', '',
             '交集按每张图计算；其余位置替换为同图原始均值。候选字母 next-token logits argmax，非自由生成。'
             '原比例指取交集前每个选项的选区比例；实际保留比例单独统计。部分结果不能视作全量结论。', '']
    for label, group in [('全部已完成题目', result['overall'])] + [(f'{n} 选一题', result['by_option_count'][str(n)]) for n in [2,3,4]]:
        lines += [f'## {label}', '', '|原选区比例|题数|实际保留比例|交集准确率|同题原图|差值/百分点|同数量随机|全均值|空交集题数|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for v in group:
            if v['kind'] != 'shared_all':
                continue
            lines.append(f'|{v["source_keep_percent"]}%|{v["count"]}|{v["mean_retained_fraction"]:.2%}|{v["accuracy"]:.2%}|{v["baseline_accuracy"]:.2%}|{v["delta_pp"]:+.2f}|{v["paired_other_accuracy"]:.2%}|{v["all_mean_accuracy"]:.2%}|{v["zero_token_rows"]}|')
        lines.append('')
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    tmp = out / 'predictions.csv.tmp'
    with tmp.open('w') as f:
        w = csv.DictWriter(f, fieldnames=['row_index','task','option_count','gold','baseline','all_mean','kind','source_keep_percent','retained_tokens','total_tokens','prediction','correct'])
        w.writeheader()
        for r in rows:
            for c in r['conditions']:
                w.writerow(dict(row_index=r['row_index'],task=r['task'],option_count=len(r['letters']),gold=r['gold'],
                    baseline=r['baseline_full']['predicted_option'],all_mean=r['baseline_all_mean']['predicted_option'],
                    kind=c['kind'],source_keep_percent=c['source_keep_percent'],retained_tokens=sum(c['retained_per_image']),
                    total_tokens=sum(r['tokens_per_image']),prediction=c['predicted_option'],correct=c['candidate_correct']))
    tmp.replace(out / 'predictions.csv')
    return result


def worker(out, shard, smoke_only=False):
    m = verify(out)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    from evaluation.models import Qwen
    from evaluation.protocols import load_rows, sample
    from evaluation.visual_ig import per_image_means
    from scripts.run_visual_ig_ablation import prepare as prepare_inputs, option_letters
    torch.set_num_threads(4)
    adapter = Qwen()
    model = adapter.model
    model.requires_grad_(False)
    write_json(out / 'workers' / f'{os.getpid()}_environment.json', adapter.metadata)
    plan = [json.loads(x) for x in (out / 'plan.jsonl').read_text().splitlines()]
    data = load_rows('spinbench')

    def progress(**kw):
        write_json(out / 'workers' / f'{os.getpid()}.json', dict(pid=os.getpid(),shard=shard,updated_at=time.strftime('%F %T'),**kw))

    def run_row(item):
        index = item['row_index']
        folder = out / 'rows' / f'{index:05d}'
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'row.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            p = folder / 'result.json'
            if p.exists():
                old = read(p)
                assert old['complete'] and old['plan_sha256'] == m['plan_sha256']
                return old
            started = time.monotonic()
            progress(status='running',row_index=index,phase='preparing')
            source = SOURCE / 'rows' / f'{index:05d}' / 'result.json'
            assert sha(source) == item['source_row_sha256']
            original = read(source)
            for percent in PERCENTS:
                sizes, masks = intersect_masks(item['letters'],original['conditions'],percent)
                expected = next(c['indices'] for c in item['conditions'] if c['kind']=='shared_all' and c['source_keep_percent']==percent)
                assert masks == expected and sizes == item['tokens_per_image']
            fp = FEATURES / f'{index:05d}' / 'tokens.pt'
            assert sha(fp) == item['features_sha256']
            saved = torch.load(fp,map_location='cpu',weights_only=True)
            features = tuple(t['original_features'].to(adapter.device) for t in saved)
            assert [len(x) for x in features] == item['tokens_per_image']
            assert option_letters(data[index]['problem']) == item['letters']
            inputs = prepare_inputs(adapter,sample('spinbench',data[index]))
            assert inputs.image_grid_thw.tolist() == [t['image_grid_thw'] for t in saved]
            feed = {k:v for k,v in inputs.items() if k!='pixel_values'}
            with torch.no_grad():
                feed['position_ids'],_ = model.model.get_rope_index(input_ids=inputs.input_ids,
                    mm_token_type_ids=inputs.mm_token_type_ids,image_grid_thw=inputs.image_grid_thw,
                    attention_mask=inputs.attention_mask)
            letters = item['letters']
            encoded = [adapter.processor.tokenizer.encode(c,add_special_tokens=False) for c in letters]
            assert all(len(v)==1 for v in encoded)
            ids = [v[0] for v in encoded]
            assert len(set(ids)) == len(ids)

            def measure(points):
                with torch.no_grad():
                    payload = BaseModelOutputWithPooling(pooler_output=tuple(x.to(features[0].dtype) for x in points))
                    logits = model(**feed,mm_encoder_outputs={'image':payload},use_cache=False,
                                   logits_to_keep=1,return_dict=True).logits[0,-1].float()
                    values = [float(logits[t]) for t in ids]
                    assert all(math.isfinite(v) for v in values)
                    probs = torch.softmax(logits[ids].double(),dim=0).cpu().tolist()
                    vocab_lse = float(torch.logsumexp(logits,dim=0))
                    winner = max(letters,key=lambda a:values[letters.index(a)])
                    assert abs(sum(probs)-1)<1e-10
                    return dict(option_logits=dict(zip(letters,values)),option_probabilities=dict(zip(letters,probs)),
                        full_vocabulary_probabilities={a:math.exp(v-vocab_lse) for a,v in zip(letters,values)},
                        predicted_option=winner,candidate_correct=winner==item['gold'])

            full = measure(features)
            baseline_error = max(abs(full['option_logits'][a]-item['baseline_full']['option_logits'][a]) for a in letters)
            assert baseline_error <= 1e-6, (index,baseline_error)
            means = per_image_means(features)
            all_mean = measure(tuple(mean.expand_as(x) for mean,x in zip(means,features)))
            memo = {tuple(() for _ in features):all_mean}
            conditions = []
            for c in item['conditions']:
                progress(status='running',row_index=index,phase=c['kind'],source_keep_percent=c['source_keep_percent'])
                key = tuple(tuple(s) for s in c['indices'])
                if key not in memo:
                    changed = []
                    for x,mean,indices in zip(features,means,c['indices']):
                        mask = torch.zeros(len(x),dtype=torch.bool,device=x.device)
                        mask[indices] = True
                        y = mean.expand_as(x).clone()
                        y[mask] = x[mask]
                        assert torch.equal(y[mask],x[mask])
                        assert torch.equal(y[~mask],mean.expand_as(x)[~mask])
                        changed.append(y)
                    memo[key] = measure(tuple(changed))
                    del changed, y
                conditions.append(dict(c,retained_per_image=[len(x) for x in c['indices']],
                                       retained_unchanged=True,others_equal_original_mean=True,**memo[key]))
            repeated = measure(features) if index in SMOKE else full
            repeat_error = max(abs(full['option_logits'][a]-repeated['option_logits'][a]) for a in letters)
            assert repeat_error <= 1e-6
            result = dict(row_index=index,task=item['task'],gold=item['gold'],letters=letters,
                          tokens_per_image=item['tokens_per_image'],baseline_full=full,baseline_all_mean=all_mean,
                          conditions=conditions,baseline_cache_max_logit_error=baseline_error,
                          full_repeat_max_logit_error=repeat_error,full_repeat_checked=index in SMOKE,
                          features_sha256=item['features_sha256'],source_row_sha256=item['source_row_sha256'],
                          plan_sha256=m['plan_sha256'],seconds=time.monotonic()-started,complete=True)
            write_json(p,result)
            print(f'row={index} complete seconds={result["seconds"]:.2f} retained={[sum(c["retained_per_image"]) for c in conditions if c["kind"]=="shared_all"]}',flush=True)
            return result

    if smoke_only:
        checked = [run_row(plan[i]) for i in SMOKE]
        assert {len(r['letters']) for r in checked} == {2,3,4}
        for r in checked:
            for c in r['conditions']:
                if sum(c['retained_per_image'])==0:
                    assert c['option_logits']==r['baseline_all_mean']['option_logits']
        write_json(out/'smoke_validation.json',dict(passed=True,indices=SMOKE,
            baseline_cache_exact=True,original_forward_repeat_exact=True,per_image_intersection_verified=True,
            vectors_and_means_verified=True,updated_at=time.strftime('%F %T')))
    else:
        for item in plan[shard::4]:
            run_row(item)
    progress(status='complete')


def controller(out,logs):
    lock = (out/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    verify(out)
    logs.mkdir(parents=True,exist_ok=True)
    (logs/'.active').touch()
    jobs = []
    pending = list(range(4))
    smoke_launched = False
    last_summary = 0

    def state(status,error=None):
        write_json(out/'run_status.json',dict(status=status,controller_pid=os.getpid(),updated_at=time.strftime('%F %T'),
            completed=len(list((out/'rows').glob('*/result.json'))),expected=2739,pending_shards=pending,error=error,
            logs=str(logs),jobs=[dict(info,exit_code=p.poll()) for p,info in jobs]))

    def spawn(gpu,shard,smoke=False):
        log = logs/f'gpu{gpu}-{"smoke" if smoke else "shard"+str(shard)}.log'
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
                   TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True',TMPDIR=str(logs))
        args = [str(PYTHON),str(SCRIPT),'worker','--output',str(out),'--shard',str(shard)]
        if smoke:
            args.append('--smoke-only')
        with log.open('a') as f:
            p = subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append((p,dict(pid=p.pid,gpu=gpu,shard=shard,smoke=smoke,log=str(log))))

    def stop(sig,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    try:
        while True:
            if any(p.poll() not in (None,0) for p,_ in jobs):
                raise RuntimeError('Worker failed; see worker logs')
            passed = (out/'smoke_validation.json').exists() and read(out/'smoke_validation.json')['passed']
            used = {j['gpu'] for p,j in jobs if p.poll() is None}
            raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            for line in raw.splitlines():
                gpu,memory,util = map(int,line.split(','))
                if gpu not in [4,5,6,7] or gpu in used or memory>=1000 or util>=5:
                    continue
                if not passed:
                    if not smoke_launched:
                        spawn(gpu,0,True)
                        smoke_launched = True
                    break
                if pending:
                    spawn(gpu,pending.pop(0))
            state('running' if passed else 'smoke' if jobs else 'waiting_for_gpu')
            if time.monotonic()-last_summary>120:
                summarize(out)
                last_summary = time.monotonic()
            if not pending and all(p.poll() is not None for p,_ in jobs):
                summarize(out,True)
                state('complete')
                break
            time.sleep(5)
    except KeyboardInterrupt:
        state('stopped')
    except BaseException as e:
        state('failed',str(e))
        raise
    finally:
        for p,_ in jobs:
            if p.poll() is None:
                p.terminate()
        for p,_ in jobs:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        (logs/'.active').unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','launch','controller','worker','summarize'])
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--logs',type=Path)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--smoke-only',action='store_true')
    args=parser.parse_args()
    assert 0<=args.shard<4
    if args.action=='prepare':
        print(json.dumps(prepare(args.output)),flush=True)
    elif args.action=='summarize':
        print(json.dumps(summarize(args.output)),flush=True)
    elif args.action=='worker':
        worker(args.output,args.shard,args.smoke_only)
    elif args.action=='controller':
        controller(args.output,args.logs)
    else:
        prepare(args.output)
        launch=args.output/'launch.json'
        if launch.exists():
            pid=read(launch)['controller_pid']
            try:
                os.kill(pid,0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f'Controller {pid} already exists')
        logs=Path(tempfile.mkdtemp(prefix='codex-icml2027-shared-option-tokens-',dir='/tmp'))
        (logs/'.active').touch()
        with (logs/'controller.log').open('a') as f:
            p=subprocess.Popen([str(PYTHON),str(SCRIPT),'controller','--output',str(args.output),'--logs',str(logs)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        info=dict(controller_pid=p.pid,launched_at=time.strftime('%F %T'),logs=str(logs),gpus=[4,5,6,7])
        write_json(launch,info)
        print(json.dumps(info),flush=True)


if __name__=='__main__':
    main()
