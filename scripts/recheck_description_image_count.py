"""Preserve the original ten-case run; recheck its two single-image captions."""
import ast
import hashlib
import html
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
RESOURCE=Path('/home/jingyue/icml2027')
OUT=ROOT/'results/answer-description-ten-20261116'
sys.path.insert(0,str(ROOT))
from scripts.run_visual_ig_ablation import write_json


def main():
    import torch
    import evaluation.models as models
    import evaluation.protocols as protocols
    from evaluation.entropy_ig_retention import retain_indices
    models.ROOT=protocols.ROOT=RESOURCE
    torch.set_num_threads(4)
    os.environ.update(SHUFFLE_LLM_INPUT_TOKENS='0',SHUFFLE_IMAGE_PATCH_TOKENS='0',TOKENIZERS_PARALLELISM='false')
    source=ROOT/'scripts/run_answer_description_comparison.py'
    tree=ast.parse(source.read_text())
    original_prompt=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Constant)and isinstance(n.value,str)and n.value.startswith('Describe each supplied image separately'))
    prompt='Exactly ONE image is supplied. Describe only Image 1. Do not create an Image 2 or describe images that are not supplied.\n'+original_prompt
    manifest=json.loads((OUT/'manifest.json').read_text())
    plan=[p for p in manifest['plan']if len(p['images'])==1]
    assert len(plan)==2
    adapter=models.Qwen();actual=adapter.model.model.get_image_features
    state={}
    def checked(pixel_values,image_grid_thw=None,**kwargs):
        result=actual(pixel_values,image_grid_thw=image_grid_thw,**kwargs)
        assert len(result.pooler_output)==1
        assert torch.equal(result.pooler_output[0],state['original'][0])
        if state['mean']:result.pooler_output=state['changed']
        return result
    adapter.model.model.get_image_features=checked
    records=[]
    for p in plan:
        i=p['row_index'];saved=torch.load(p['feature_path'],map_location='cpu',weights_only=True)
        original=tuple(s['original_features'].to(adapter.device)for s in saved)
        attr=json.loads(Path(p['attribution_path']).read_text())
        chosen=[[j for j,s in enumerate(ss)if s>0]for ss in attr['scores']]
        changed,audit=retain_indices(original,chosen)
        state.update(original=original,changed=changed)
        spec=dict(content=[dict(type='text',text=prompt),dict(type='text',text='\nImage 1:\n'),dict(type='image',image=str(RESOURCE/'datasets/SpinBench'/p['images'][0]))])
        record=dict(row_index=i,prompt=prompt,conditions={},retention=audit)
        for condition in ['full_description','mean_description']:
            state['mean']=condition.startswith('mean_')
            adapter.model.model.rope_deltas=None
            prediction,info=adapter.generate(spec,2048)
            assert not info['budget_exhausted']
            record['conditions'][condition]=dict(prediction=prediction,generation=info,live_original_features_exactly_equal_cached=True)
            print(i,condition,info,flush=True)
        records.append(record)
        write_json(OUT/'image_count_control.json',dict(complete=len(records)==2,records=records,
            change='Prepend exact image count to the original description prompt; QA not rerun',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    lines=['# 单图描述提示词复核','',
           '原始 40 条输出保留。两道单图题补充显式图数说明，分别重跑原图描述和均值替换描述，共 4 条；其他设置不变。','',
           '```text',prompt,'```','']
    parts=['<!doctype html><meta charset="utf-8"><title>单图描述复核</title><style>body{font:16px system-ui;margin:30px;max-width:1400px}pre{white-space:pre-wrap}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}article{border:1px solid #aaa;padding:16px}</style><h1>单图描述提示词复核</h1><p>原始40条输出保留；这4条仅补充明确输入图数。</p><pre>'+html.escape(prompt)+'</pre>']
    for r in records:
        lines.extend([f'## Row {r["row_index"]}',''])
        parts.append(f'<h2>Row {r["row_index"]}</h2><img width="320" src="thumbnails/{r["row_index"]:05d}_0.jpg"><div class="grid">')
        for c,v in r['conditions'].items():
            lines.extend([f'### {c}','','```text',v['prediction'],'```',''])
            parts.append('<article><h3>'+c+'</h3><pre>'+html.escape(v['prediction'])+'</pre></article>')
        parts.append('</div>')
    (OUT/'image_count_control.md').write_text('\n'.join(lines)+'\n')
    (OUT/'image_count_control.html').write_text('\n'.join(parts))
    (OUT/'sources/scripts/recheck_description_image_count.py').write_bytes(Path(__file__).read_bytes())


if __name__=='__main__':main()
