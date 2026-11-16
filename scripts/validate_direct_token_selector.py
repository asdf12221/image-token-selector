"""Original-prompt free generation for direct, test-answer-free token masks."""
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/direct-token-selector-20261116'
OUT = None


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def run(args):
    global OUT
    import numpy as np
    import torch
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.visual_ig import per_image_means
    from scripts.run_visual_ig_ablation import prepare,option_letters
    from scripts.analyze_candidate_ig_structure import candidate_scores
    from scripts.validate_candidate_ig_selectors import write
    models.ROOT=protocols.ROOT=Path('/home/jingyue/icml2027')
    torch.set_num_threads(4)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    phase=args.token_phase
    size='full' if args.validation_size==0 else 'validation'
    OUT=ROOT/f'results/direct-token-{phase}-{size}-20261116'
    data=np.load(SOURCE/'features.npz');base=data['base']
    metadata=json.loads((SOURCE/'questions.json').read_text())
    scores={}
    prediction_sources={}
    if phase=='learned':
        for setting in ('sign','mass_weighted'):
            path=SOURCE/f'{setting}-oof.npy'
            scores[setting]=np.load(path)
            training=SOURCE/f'{setting}-training.json'
            prediction_sources[setting]=dict(scores_sha256=digest(path),training_sha256=digest(training))
        methods=('direct_sign_positive','direct_sign_top50','direct_mass_positive','direct_mass_top50')
        if args.validation_size==0:
            methods=('direct_sign_positive',)
    elif phase=='pattern':
        pattern_source=ROOT/'results/direct-token-pattern-decoding-20261116'
        scores['pattern']=np.load(pattern_source/'pattern-oof.npy')
        decoded_path=pattern_source/'predictions.json'
        decoded={r['row_index']:r for r in json.loads(decoded_path.read_text())}
        prediction_sources['pattern']=dict(scores_sha256=digest(pattern_source/'pattern-oof.npy'),decoded_sha256=digest(decoded_path))
        methods=('pattern_positive','decoded_hamming_positive')
    else:
        methods=('intersection_positive','union_positive','native_sign_positive','readout_sign_positive')
        readout_path=ROOT/'results/learned-layer-ig-selector-20261116/predictions.json'
        readout={r['row_index']:r for r in json.loads(readout_path.read_text())}
        prediction_sources['readout_sign_positive']=dict(source=str(readout_path),sha256=digest(readout_path))
    pilot=json.loads((ROOT/'results/layer-readout-ig-mask-validation-20261116/manifest.json').read_text())['indices']
    indices=list(range(2739)) if args.validation_size==0 else pilot[:args.validation_size]
    manifest=dict(indices=indices,phase=phase,methods=list(methods),source_sha256=digest(Path(__file__)),
        feature_source_sha256=digest(SOURCE/'features.npz'),prediction_sources=prediction_sources,
        policy='No test gold used to construct masks. Intersection/union are exact sign-set rules over all candidate IGs. Direct classifiers use image-connected-component-disjoint outer-fold predictions; their features contain native readouts, never previously supervised OOF outputs.',
        warning='Exploratory same-benchmark generation; 256 questions reuse the earlier fixed pilot. Sign guarantees do not guarantee generation accuracy.',
        protocol='Original prompt, greedy BF16/SDPA, 128 new tokens; unselected positions replaced by original per-image mean.')
    if (OUT/'manifest.json').exists(): assert json.loads((OUT/'manifest.json').read_text())==manifest
    else:write(OUT/'manifest.json',manifest)
    history={r['row_index']:r for r in map(json.loads,(ROOT/'results/visual-mean-spinbench-20261101/percent_000/predictions.jsonl').read_text().splitlines())}
    model50={r['row_index']:r for r in map(json.loads,(ROOT/'results/visual-ig-spinbench-50steps-20261102/experiments/model_keep_050/predictions.jsonl').read_text().splitlines())}
    rows=protocols.load_rows('spinbench')
    adapter=models.Qwen();model=adapter.model;model.requires_grad_(False)
    write(OUT/'model_environment.json',adapter.metadata)
    selected=indices[args.shard_index::args.shard_count]
    for ordinal,index in enumerate(selected):
        dest=OUT/f'rows/{index:05d}.json'
        if dest.exists():continue
        pilot_path=ROOT/f'results/direct-token-{phase}-validation-20261116/rows/{index:05d}.json'
        if args.validation_size==0 and pilot_path.exists():
            prior=json.loads(pilot_path.read_text())
            prior['conditions']={name:prior['conditions'][name] for name in (*methods,'full_historical','model50_historical','gold_positive_ORACLE')}
            prior['reused_from']=str(pilot_path);prior['reused_sha256']=digest(pilot_path)
            write(dest,prior)
            continue
        start=time.monotonic()
        row=rows[index]; meta=metadata[index]; assert meta['row_index']==index
        masks={name:[] for name in methods}
        if phase in ('core','pattern'):
            paired=json.loads((ROOT/f'results/ig-gold-wrong-confidence-20261103/rows/{index:05d}/result.json').read_text())
            letters=option_letters(row['problem']); assert letters==paired['letters']
            _,vectors=candidate_scores(index,letters,paired['baseline_full']['option_probabilities'],return_candidates=True)
            if phase=='core':
                assert letters==readout[index]['letters']
                rp=np.asarray(readout[index]['predictions']['layer_readouts']['probabilities'])
        for j,image in enumerate(meta['images']):
            sl=slice(image['start'],image['end']);n=image['end']-image['start']
            if phase=='core':
                vv=base[sl,3]
                masks['intersection_positive'].append(np.flatnonzero(vv==1).tolist())
                masks['union_positive'].append(np.flatnonzero(vv>0).tolist())
                masks['native_sign_positive'].append(np.flatnonzero(base[sl,2]>.5).tolist())
                a=np.asarray([vectors[c][j] for c in letters])
                masks['readout_sign_positive'].append(np.flatnonzero(rp@(a>0)>.5).tolist())
            elif phase=='pattern':
                masks['pattern_positive'].append(np.flatnonzero(scores['pattern'][sl]>.5).tolist())
                target=decoded[index]['targets']['hamming']
                masks['decoded_hamming_positive'].append(np.flatnonzero(np.asarray(vectors[target][j])>0).tolist())
            else:
                for setting,prefix in [('sign','direct_sign'),('mass_weighted','direct_mass')]:
                    if prefix+'_positive' not in masks and prefix+'_top50' not in masks:continue
                    s=scores[setting][sl]
                    if prefix+'_positive' in masks:masks[prefix+'_positive'].append(np.flatnonzero(s>.5).tolist())
                    if prefix+'_top50' in masks:masks[prefix+'_top50'].append(np.argsort(-s,kind='stable')[:n//2].tolist())
        inputs=prepare(adapter,protocols.sample('spinbench',row))
        saved=torch.load(ROOT/f'results/object-region-spinbench-20261103/rows/{index:05d}/tokens.pt',map_location='cpu',weights_only=True)
        features=tuple(r['original_features'].to(adapter.device) for r in saved)
        assert inputs.image_grid_thw.tolist()==[r['image_grid_thw'] for r in saved]
        assert [len(x) for x in features]==[r['end']-r['start'] for r in meta['images']]
        means=per_image_means(features)
        def generate(points,native=False):
            feed=dict(inputs) if native else {k:v for k,v in inputs.items() if k!='pixel_values'}
            if not native:feed['mm_encoder_outputs']={'image':BaseModelOutputWithPooling(pooler_output=points)}
            model.model.rope_deltas=None
            with torch.inference_mode():out=model.generate(**feed,max_new_tokens=128,do_sample=False,use_cache=True)
            tokens=out[0,inputs.input_ids.shape[1]:].cpu().tolist()
            text=adapter.processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
            return dict(prediction=text,generated_token_ids=tokens,budget_exhausted=len(tokens)==128,score=protocols.score('spinbench',row,text))
        smoke=None
        if ordinal<2:
            native=generate(features,True);cached=generate(features)
            assert native['generated_token_ids']==cached['generated_token_ids']
            assert cached['prediction']==history[index]['prediction']
            smoke=dict(native_cached_exact=True,historical_prediction_exact=True)
        conditions={}
        for name,chosen in masks.items():
            points=[]
            for x,m,keep in zip(features,means,chosen):
                changed=m.expand_as(x).clone();changed[keep]=x[keep];points.append(changed)
            result=generate(tuple(points));result['kept_indices']=chosen
            result['retained_fraction']=sum(map(len,chosen))/sum(map(len,features))
            conditions[name]=result
        # Gold-dependent diagnostic is accessed only after every proposed mask.
        conditions['full_historical']=history[index]
        conditions['model50_historical']=model50[index]
        conditions['gold_positive_ORACLE']=json.loads((ROOT/f'results/gold-ig-positive-spinbench-20261115/rows/{index:05d}.json').read_text())['conditions']['main']
        write(dest,dict(row_index=index,task=row['metadata']['task_type'],images=row['images'],counts=[len(x) for x in features],conditions=conditions,smoke=smoke,seconds=time.monotonic()-start))
        write(OUT/f'progress-shard{args.shard_index}.json',dict(completed=ordinal+1,expected=len(selected),row_index=index))
        if (ordinal+1)%20==0:print(f'phase={phase} completed={ordinal+1}/{len(selected)} row={index}',flush=True)
    summarize()


def summarize():
    from scripts.validate_candidate_ig_selectors import write
    rows=[json.loads(p.read_text()) for p in sorted((OUT/'rows').glob('*.json'))]
    manifest=json.loads((OUT/'manifest.json').read_text())
    summary=dict(completed=len(rows),expected=len(manifest['indices']),complete=len(rows)==len(manifest['indices']),conditions={},warning=manifest['warning'])
    for name in rows[0]['conditions']:
        correct=sum(r['conditions'][name]['score']['correct'] for r in rows)
        gained=sum(r['conditions'][name]['score']['correct'] and not r['conditions']['full_historical']['score']['correct'] for r in rows)
        lost=sum(not r['conditions'][name]['score']['correct'] and r['conditions']['full_historical']['score']['correct'] for r in rows)
        summary['conditions'][name]=dict(correct=correct,accuracy=correct/len(rows),gained=gained,lost=lost,delta_pp=100*(gained-lost)/len(rows))
        fractions=[r['conditions'][name]['retained_fraction'] for r in rows if 'retained_fraction' in r['conditions'][name]]
        if fractions:summary['conditions'][name]['question_mean_retained_fraction']=sum(fractions)/len(fractions)
    write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
