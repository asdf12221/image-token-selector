import sys
from functools import partial
from pathlib import Path
import run_multimodel_reordered_pre_ig as base
import run_cross_arch_pre_ig_controls as idefics
import run_native_pre_ig_paired as native

if __name__ == '__main__':
    model = sys.argv[sys.argv.index('--model')+1]
    out = Path(sys.argv[sys.argv.index('--out')+1])
    if (out/model/'scores').exists():
        for f in (out/model/'scores').glob('*/*.json'):
            import json
            if 'flow' not in json.loads(f.read_text())['conditions']:
                raise ValueError('Choose a separate output directory for flow runs')
            break
    runner = idefics if model.startswith('Idefics3') else base if model.startswith('Qwen') else native
    base.load,base.measure = runner.load,partial(runner.measure,flow=True)
    base.main()
