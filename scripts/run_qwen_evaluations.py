"""Compatibility entry point for the reference-aligned Qwen campaign."""
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    target=Path(__file__).with_name('supervise_official_evaluations.py')
    os.execv(sys.executable,[sys.executable,str(target),'--models','qwen3_5',*sys.argv[1:]])
