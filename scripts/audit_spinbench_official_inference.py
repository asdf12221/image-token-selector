"""CPU audit of official evaluator compatibility; probes are not engine runs."""
import ast
from collections import Counter
import contextlib
from datetime import datetime
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import types
from typing import Any, Dict, List

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/gold-ig-official-score-audit-20261116'
RESOURCE=Path('/home/jingyue/icml2027')


def main():
    source=OUT/'sources/upstream_vl_benchmark_evaluator.py'
    tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VLBenchmarkEvaluator')
    marker='<fixture-image-token>'
    namespace=dict(json=json,os=os,re=re,List=List,Dict=Dict,Any=Any,datetime=datetime,
        IMAGE_TOKEN=marker,load_image=lambda p:p)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    official=namespace['VLBenchmarkEvaluator'];rows=[json.loads(s)for s in(RESOURCE/'datasets/SpinBench/test.jsonl').read_text().splitlines()]
    base=RESOURCE/'datasets/SpinBench';paths={name for r in rows for name in r['images']}
    missing=sorted(name for name in paths if not (base/name).exists())
    assert not missing
    evaluator=official.__new__(official);evaluator.model_name='Qwen3.5-9B';evaluator.base_image_path=str(base)
    for row in rows:
        prompt,images=evaluator.prepare_prompt_and_images(row)
        assert prompt==row['problem'].replace('<image>',marker)
        assert images==[str(base/name)for name in row['images']]
        assert prompt.count(marker)==len(images)
    # Inspect source behavior under a lowercase folder alias, not actual deployment.
    evaluator.model_name='qwen3.5-9b'
    alias_prompt,alias_images=evaluator.prepare_prompt_and_images(rows[0])
    assert marker not in alias_prompt and len(alias_images)==len(rows[0]['images'])
    # Exercise actual __init__ control flow with a transparent fake lmdeploy API.
    class Config:
        def __init__(self,**kwargs):self.kwargs=kwargs
    class TurboConfig(Config):pass
    class PyTorchConfig(Config):pass
    calls=[]
    def pipeline(path,**kwargs):
        calls.append(dict(path=path,kwargs={k:dict(kind=type(v).__name__,**v.kwargs)for k,v in kwargs.items()}))
        return object()
    fake=types.ModuleType('lmdeploy');fake.PytorchEngineConfig=PyTorchConfig
    previous=sys.modules.get('lmdeploy');sys.modules['lmdeploy']=fake
    namespace.update(pipeline=pipeline,GenerationConfig=Config,TurbomindEngineConfig=TurboConfig)
    try:
        probes={}
        for backend,tp in [('pytorch',1),('pytorch',2),('turbomind',1)]:
            calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):instance=official('Qwen3.5-9B',str(base),tp=tp,backend=backend)
            probes[f'{backend}_tp{tp}']=dict(pipeline_calls=list(calls),generation_kwargs=instance.gen_config.kwargs)
        assert probes['pytorch_tp1']['pipeline_calls'][0]['kwargs']=={}
        assert probes['pytorch_tp2']['pipeline_calls'][0]['kwargs']['backend_config']['kind']=='PyTorchConfig'
    finally:
        if previous is None:sys.modules.pop('lmdeploy',None)
        else:sys.modules['lmdeploy']=previous
    from transformers import AutoProcessor
    processor=AutoProcessor.from_pretrained(str(RESOURCE/'models/Qwen3.5-9B'),local_files_only=True)
    messages=[dict(role='user',content=[dict(type='text',text='Select A or B.')])]
    default=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    nonthinking=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert default.endswith('<think>\n') and nonthinking.endswith('<think>\n\n</think>\n\n')
    official_parse={s:evaluator.extract_answer(s)for s in ['a rear view is visible','The correct answer is B.','Evidence. <answer>D</answer>','No conclusion.']}
    assert official_parse['a rear view is visible']=='A'
    unclear=Counter(r['metadata']['task_type']for r in rows if 'only answer'not in r['problem'].lower())
    task_groups={task:evaluator._parse_task_name(task)for task in sorted({r['metadata']['task_type']for r in rows})}
    scoring_checks={}
    for condition in ['full','gold_ig_positive','gold_ig_top50']:
        native=[json.loads(s)for s in(OUT/f'{condition}.official.jsonl').read_text().splitlines()][1:]
        assert len(native)==2739
        nonmental=[r for r in native if r['task_type']!='infinigen_mental_rotation']
        lowercase=0
        for r in native:
            response=r['model_response']
            if re.search(r'<answer>\s*([ABCDYN])\s*</answer>',response,re.I):continue
            match=re.search(r'\b([ABCDYN])\b',response,re.I)
            lowercase+=bool(match and match[1].islower())
        scoring_checks[condition]=dict(nonmental_count=len(nonmental),nonmental_correct=sum(r['is_correct']for r in nonmental),
            lowercase_letter_fallback=lowercase)
    report=dict(complete=True,scope='Static source audit, fixture input preparation, mocked engine-constructor control flow, real local tokenizer/processor template; NO lmdeploy engine or GPU inference executed',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        lmdeploy_installed=bool(importlib.util.find_spec('lmdeploy')),
        image_order=dict(questions_verified=len(rows),unique_images=len(paths),missing_images=missing,all_native_placeholders_and_image_order_match=True,actual_model_name='Qwen3.5-9B',case_sensitive_alias_drops_placeholders=True),
        engine_constructor_probes=probes,
        local_qwen35_template=dict(unspecified_thinking_suffix=default[-70:],explicit_false_suffix=nonthinking[-70:],different=True),
        official_parse_examples=official_parse,
        tasks_without_single_letter_instruction=dict(unclear),
        tasks_classified_unknown=[t for t,v in task_groups.items()if v['task_type']=='unknown'],
        native_scoring_checks=scoring_checks,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        no_gold_ig_intervention_interface_in_original_script=True,
        compatibility_unverified=['Actual lmdeploy version, model-loading success, effective backend, chat-template behavior, pixel preprocessing and original-vs-feature-path prediction parity.'])
    (OUT/'inference_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (OUT/'sources/audit_spinbench_official_inference.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
