"""Run the existing SpinBench protocol through the local Qwen service."""
import argparse
import base64
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--expected-cuda', default='4')
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(args.base_url.rstrip('/') + path, data=data,
                                     headers={'Content-Type': 'application/json'})
        with opener.open(req, timeout=600) as response:
            return json.load(response)

    health = request('/health')
    if health.get('model') != 'Qwen3.5-9B' or health.get('cuda_visible_devices') != args.expected_cuda:
        raise RuntimeError(f'Unexpected model service: {health}')
    from evaluation.protocols import load_rows
    rows = load_rows('spinbench')
    for row in rows:
        if row['problem'].count('<image>') != len(row['images']):
            raise ValueError('Image placeholder count mismatch')
        for name in row['images']:
            if not (ROOT / 'datasets/SpinBench' / name).is_file():
                raise FileNotFoundError(name)

    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [Path(__file__).resolve(), ROOT / 'scripts/serve_qwen35.py',
                        ROOT / 'evaluation/models.py', ROOT / 'datasets/SpinBench/test.jsonl']}
    metadata = {'transport': 'local-http', 'base_url': args.base_url, 'health': health,
                'enable_thinking': False, 'dtype': 'bfloat16', 'attention': 'sdpa',
                'do_sample': False, 'quantization': None, 'source_sha256': hashes,
                'image_transport': 'lossless PNG, original decoded RGB pixels'}
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = args.output / 'api_provenance.json'
    if provenance.exists() and json.loads(provenance.read_text()) != metadata:
        raise RuntimeError('API checkpoint provenance mismatch')
    provenance.write_text(json.dumps(metadata, indent=2) + '\n')

    class RemoteQwen:
        def __init__(self):
            self.metadata = metadata

        def generate(self, spec, budget):
            content = []
            for part in spec['content']:
                if part['type'] == 'text':
                    content.append(dict(part))
                elif part['type'] == 'image':
                    buf = io.BytesIO()
                    part['image'].save(buf, format='PNG')
                    encoded = base64.b64encode(buf.getvalue()).decode()
                    content.append({'type': 'image_url', 'image_url': {
                        'url': 'data:image/png;base64,' + encoded}})
                else:
                    raise ValueError('SpinBench expects images and text')
            messages = []
            if spec.get('system'):
                messages.append({'role': 'system', 'content': spec['system']})
            messages.append({'role': 'user', 'content': content})
            result = request('/v1/chat/completions', {
                'model': 'Qwen3.5-9B', 'messages': messages, 'max_tokens': budget})
            choice = result['choices'][0]
            return choice['message']['content'], {
                'generated_tokens': result['usage']['completion_tokens'],
                'input_tokens': result['usage']['prompt_tokens'],
                'budget_exhausted': choice['finish_reason'] == 'length'}

    import evaluation.models
    evaluation.models.Qwen = RemoteQwen
    sys.argv = [str(ROOT / 'scripts/run_official_evaluation.py'), '--model', 'qwen3_5',
                '--task', 'spinbench', '--output', str(args.output)]
    runpy.run_path(sys.argv[0], run_name='__main__')
    groups = defaultdict(list)
    for line in (args.output / 'predictions.jsonl').read_text().splitlines():
        record = json.loads(line)
        row = rows[record['row_index']]
        task = row.get('metadata', {}).get('task_type', 'unknown')
        groups[task].append(record['score']['correct'])
    by_task = {task: {'count': len(scores), 'correct': sum(scores),
                      'accuracy': sum(scores) / len(scores)}
               for task, scores in sorted(groups.items())}
    (args.output / 'by_task.json').write_text(json.dumps(by_task, indent=2) + '\n')


if __name__ == '__main__':
    main()
