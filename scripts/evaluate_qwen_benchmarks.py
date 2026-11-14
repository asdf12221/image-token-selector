"""Compatibility entry point; protocol-changing legacy overrides are rejected."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.protocols import BUDGETS
from scripts.run_official_evaluation import main

if __name__ == '__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--frames',type=int,default=128)
    p.add_argument('--max-new-tokens',type=int)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    legacy,remaining=p.parse_known_args()
    if legacy.frames!=128 or legacy.shards!=1 or legacy.shard!=0:
        p.error('Use run_qwen_evaluations.py for automatic GPU scheduling; reference frames=128.')
    task=remaining[remaining.index('--task')+1] if '--task' in remaining else None
    if legacy.max_new_tokens is not None and legacy.max_new_tokens!=BUDGETS.get(task):
        p.error('Output budget must match the task reference configuration.')
    sys.argv=[sys.argv[0],'--model','qwen3_5',*remaining]
    if task=='vsibench':
        from scripts.run_qwen_matched_vsibench import main as run_matched
        run_matched()
    else:
        main()
