"""Export original predictions to author judge inputs, without invoking an API."""
import ast
import json
import re
from .protocols import THIRD


def export_judge_inputs(task, rows, records, output):
    if task=='perceptionbench':
        # Extract the author's normalization function verbatim without importing
        # its API client or reading API credentials.
        source=THIRD/'PerceptionBench/eval/eval.py'
        tree=ast.parse(source.read_text())
        fn=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='normalize_escape']
        namespace={'re':re};exec(compile(ast.Module(body=fn,type_ignores=[]),str(source),'exec'),namespace)
        normalize=namespace['normalize_escape']
        template=(THIRD/'PerceptionBench/eval/judge_prompt.txt').read_text()
        with (output/'official_judge_inputs.jsonl').open('w') as f:
            for rec in records:
                row=rows[rec['row_index']];gt=row.get('answer');gt=gt.get('answer') if isinstance(gt,dict) else gt
                prompt=template.replace('{problem}',normalize(str(row.get('problem',''))).strip()).replace('{reference_answer}',normalize(str(gt if gt is not None else '')).strip()).replace('{assistant_answer}',normalize(str(rec['prediction'])).strip())
                f.write(json.dumps({'index':row.get('index'),'error_category':row.get('error_category'),'source_bmk':row.get('source_bmk'),'prediction':rec['prediction'],'judge_model':'gpt-oss-120b','temperature':0.3,'messages':[{'role':'user','content':prompt}],'status':'judge_pending'},ensure_ascii=False)+'\n')
    elif task=='spatialqa':
        raw={};parsed=[]
        for rec in records:
            row=dict(rows[rec['row_index']]);raw[str(row['id'])]=rec['prediction']
            match=re.search(r'<ans>(.*?)</ans>',rec['prediction'],re.DOTALL)
            try: answer=ast.literal_eval(match[1].strip()) if match else None
            except (ValueError,SyntaxError): answer=None
            if isinstance(answer,dict) and 'answer' in answer: answer=answer['answer']
            def serializable(value):
                if isinstance(value,set): return [serializable(v) for v in value]
                if isinstance(value,list): return [serializable(v) for v in value]
                if isinstance(value,dict): return {k:serializable(v) for k,v in value.items()}
                return value
            row['answer']=serializable(answer);parsed.append(row)
        (output/'id_output_0_end.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2)+'\n')
        (output/'0_end.json').write_text(json.dumps(parsed,ensure_ascii=False,indent=2)+'\n')
