"""Replay scores, prompts, decoding, and permutations without using a GPU."""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
RESOURCE=Path('/home/jingyue/icml2027')
sys.path.insert(0,str(ROOT))
from evaluation.image_shuffle_tasks import normalized_metrics,question_key,scene_hints,seed_for,stratum
from scripts.prepare_image_shuffle_confirmation import fingerprints
from scripts.run_visual_ig_ablation import write_json


def explicit_terminal_letter(prediction):
    """Ground-truth-independent, deliberately conservative final-choice extraction."""
    text=prediction.strip()
    tags=re.findall(r'<answer>\s*([A-FYN])\s*</answer>',text,re.I)
    if tags:return tags[-1].upper(),'answer_tag'
    lines=[x.strip()for x in text.splitlines()if x.strip()and not re.fullmatch(r'`{3}(?:\w+)?',x.strip())]
    if lines:
        last=lines[-1].strip('`* ')
        m=re.fullmatch(r'\(?([A-FYN])\)?[.)]?(?:\s*[:\-]\s*.+)?',last)
        if m:return m[1].upper(),'terminal_letter'
        m=re.search(r'\\boxed\{\s*([A-FYN])\s*\}',last)
        if m:return m[1].upper(),'terminal_box'
        matches=list(re.finditer(r'(?:final answer|correct (?:answer|option)|answer|option)\s*(?:is|:)\s*[`*( ]*([A-FYN])\b',last,re.I))
        if matches:return matches[-1][1].upper(),'terminal_conclusion'
    return None,'unresolved'


def audit(args):
    import torch
    from transformers import AutoConfig,AutoTokenizer,GenerationConfig
    import evaluation.protocols as p
    p.ROOT=RESOURCE
    torch.set_num_threads(2)
    out=args.output
    manifest=json.loads((out/'manifest.json').read_text())
    for source,digest in manifest['sources'].items():
        assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==digest,source
    assert hashlib.sha256((RESOURCE/'models/Qwen3.5-9B/config.json').read_bytes()).hexdigest()==manifest['model_config_sha256']
    plan=json.loads((out/f'{args.phase}_plan.json').read_text())
    assert len({(x['task'],x['row_index'])for x in plan})==len(plan)
    tokenizer=AutoTokenizer.from_pretrained(str(RESOURCE/'models/Qwen3.5-9B'),local_files_only=True)
    generation_path=RESOURCE/'models/Qwen3.5-9B/generation_config.json'
    if generation_path.exists():eos=json.loads(generation_path.read_text())['eos_token_id']
    else:eos=GenerationConfig.from_model_config(AutoConfig.from_pretrained(str(generation_path.parent),local_files_only=True)).eos_token_id
    eos=[eos]if isinstance(eos,int)else eos
    conditions=['baseline']+[f'shuffle_{s}'for s in manifest['shuffle_seeds']]
    used_images=defaultdict(set);used_scenes=defaultdict(set)
    if args.phase=='confirm':
        for item in json.loads((out/'screen_plan.json').read_text()):
            r=json.loads((out/'rows'/item['task']/f'{item["row_index"]:06d}.json').read_text())
            used_images[r['task']].update(r['image_hashes']);used_scenes[r['task']].update(r['scene_hints'])
    completed=0;missing=[];counts=defaultdict(lambda:defaultdict(int));anomalies=[];parities=[];digest=hashlib.sha256()
    terminal_disagreements=[];terminal_counts=defaultdict(lambda:defaultdict(int));terminal_records=defaultdict(list)
    for task in manifest['tasks']:
        selected=[x for x in plan if x['task']==task]
        if not selected:continue
        rows=p.load_rows(task)
        for item in selected:
            dest=out/'rows'/task/f'{item["row_index"]:06d}.json'
            if not dest.exists():missing.append(item);continue
            data=dest.read_bytes();digest.update(str(dest.relative_to(out)).encode());digest.update(data)
            r=json.loads(data);row=rows[item['row_index']]
            assert all(r[k]==v for k,v in item.items()),dest
            assert r['stratum']==stratum(task,row) and r['question_id']==question_key(task,row,item['row_index'])
            assert r['scene_hints']==scene_hints(task,row)
            spec=p.sample(task,row)
            if task=='spinbench':spec['content'].append(dict(type='text',text='\n'+manifest['generation']['spinbench_suffix']))
            expected_prompt='\n'.join(x['text']for x in spec['content']if x['type']=='text')
            assert r['prompt_text']==expected_prompt,(dest,'prompt')
            assert r['image_hashes']==fingerprints(p,spec),(dest,'pixels')
            assert set(r['conditions'])==set(conditions)
            assert len(r['tokens_per_image'])==len(r['image_hashes'])==len(r['image_grid_thw'])
            if args.phase=='confirm':
                assert r['image_hashes']==item['holdout_image_hashes'] and r['scene_hints']==item['holdout_scene_hints']
                assert not used_images[task].intersection(r['image_hashes'])
                assert not used_scenes[task].intersection(r['scene_hints'])
            parity=r['native_vs_full_feature_parity']
            if parity:
                assert parity['passed'] and parity['prediction']==r['conditions']['baseline']['prediction']
                parities.append(dict(task=task,row_index=item['row_index']))
            sensitivity=json.loads(json.dumps(r))
            for condition in conditions:
                v=r['conditions'][condition];ct=counts[task+'::'+condition];ct['outputs']+=1
                score=p.score(task,row,v['prediction'])
                # JSON roundtrip accommodates tuples and integer dictionary keys in reference scorers.
                assert json.loads(json.dumps(score))==v['score'],(dest,condition,'native score replay')
                assert normalized_metrics(task,score)==v['metrics'],(dest,condition,'normalized score')
                assert v['attempts'][-1]['prediction']==v['prediction']
                for j,a in enumerate(v['attempts']):
                    ids=a['generated_token_ids'];assert len(ids)<=a['budget']
                    assert a['budget']==manifest['generation']['budgets'][j]
                    assert a['prediction']==tokenizer.decode(ids,skip_special_tokens=True).strip()
                    ended=bool(ids and ids[-1]in eos)
                    assert a['ended_with_eos']==ended
                    assert a['budget_exhausted']==(len(ids)>=a['budget']and not ended)
                    if j:assert v['attempts'][j-1]['budget_exhausted']
                last=v['attempts'][-1]
                assert v['generation']['generated_tokens']==len(last['generated_token_ids'])
                assert v['generation']['budget']==last['budget']
                assert v['generation']['budget_exhausted']==last['budget_exhausted']
                ct['retries']+=len(v['attempts'])>1;ct['truncated']+=last['budget_exhausted']
                ct['empty']+=not bool(v['prediction']);ct['tokens']+=len(last['generated_token_ids'])
                issues=[]
                if last['budget_exhausted']:issues.append('budget_exhausted')
                if not v['prediction']:issues.append('empty')
                if task=='spinbench':
                    tags=re.findall(r'<answer>\s*([ABCDYN])\s*</answer>',v['prediction'],re.I)
                    if len(tags)!=1:issues.append('spin_answer_tag_count_'+str(len(tags)))
                    elif score['parsed']!=tags[-1].upper():issues.append('spin_parsed_tag_disagreement')
                if isinstance(score,dict)and 'parsed'in score and score['parsed']is None:issues.append('native_parser_unresolved')
                if issues:anomalies.append(dict(task=task,row_index=item['row_index'],condition=condition,issues=issues,prediction=v['prediction']))
                if task in ['cv_bench','blink','embspatial','mmsi_bench','3dsrbench','spinbench','mindcube_tinybench','mmvp']:
                    letter,rule=explicit_terminal_letter(v['prediction']);tc=terminal_counts[task+'::'+condition]
                    tc['outputs']+=1;tc['resolved']+=letter is not None
                    if letter is not None:
                        tm=normalized_metrics(task,p.score(task,row,letter))
                        sensitivity['conditions'][condition]['metrics']=tm
                        if tm!=v['metrics']:
                            tc['correctness_disagreements']+=1
                            terminal_disagreements.append(dict(task=task,row_index=item['row_index'],condition=condition,
                                terminal_letter=letter,rule=rule,native_metrics=v['metrics'],terminal_metrics=tm,prediction=v['prediction']))
                if condition!='baseline':
                    seed=int(condition.split('_')[1]);assert len(v['permutation_checks'])==len(r['tokens_per_image'])
                    for image,(n,check)in enumerate(zip(r['tokens_per_image'],v['permutation_checks'])):
                        gen=torch.Generator(device='cpu');gen.manual_seed(seed_for(task,item['row_index'],image,seed))
                        permutation=torch.randperm(n,generator=gen)
                        assert check['tokens']==n and check['inverse_recovers_original_exactly']
                        assert check['permutation_sha256']==hashlib.sha256(permutation.numpy().tobytes()).hexdigest()
                        assert check['fixed_positions']==int((permutation==torch.arange(n)).sum())
            terminal_records[r['group_id']].append(sensitivity)
            completed+=1
        print(task,'audited',sum(v['outputs']for k,v in counts.items()if k.startswith(task+'::')),'outputs',flush=True)
        del rows;gc.collect()
    if args.require_complete:assert not missing,f'{len(missing)} missing'
    result=dict(phase=args.phase,complete=not missing,expected=len(plan),completed=completed,missing=len(missing),
        passed=True,checks=['source hashes','native score replay','metric replay','prompt reconstruction','decoded supplied pixel hashes',
        'token decoding and EOS/budgets','deterministic permutation replay','paired condition coverage','native-cache parity'],
        image_and_known_scene_disjoint_from_screen=True if args.phase=='confirm'else None,
        native_parity_checks=parities,counts=dict(counts),anomalies=anomalies,
        ordered_row_files_sha256=digest.hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(out/f'{args.phase}_audit.json',result)
    from scripts.report_cross_task_image_shuffle import components,group_stats
    by_task=defaultdict(list)
    for records in terminal_records.values():by_task[records[0]['task']].extend(records)
    for task,records in by_task.items():
        for r,label in zip(records,components(records)):r['analysis_cluster']=task+':'+str(label)
    sensitivity_groups=[]
    for gid,records in terminal_records.items():
        sensitivity_groups.append(dict(group_id=gid,task=records[0]['task'],stratum=records[0]['stratum'],
            **group_stats(records,manifest['shuffle_seeds'])))
    sensitivity_groups.sort(key=lambda x:-x['loss_pp'])
    write_json(out/f'{args.phase}_terminal_sensitivity.json',dict(complete=not missing,
        rule='Conservative explicit terminal letter if available, otherwise native scorer; all planned completed rows retained. Auxiliary sensitivity, not official scoring.',
        counts=dict(terminal_counts),correctness_disagreements=terminal_disagreements,groups=sensitivity_groups))
    print(json.dumps({k:v for k,v in result.items()if k not in ['counts','anomalies','native_parity_checks']},ensure_ascii=False),flush=True)
    print('anomalies',len(anomalies),flush=True)
    print('terminal correctness disagreements',len(terminal_disagreements),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['screen','confirm'],default='screen');parser.add_argument('--require-complete',action='store_true')
    audit(parser.parse_args())
