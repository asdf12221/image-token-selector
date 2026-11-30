#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=results/cross-architecture-pre-ig-paired
py=../../.venv-vsibench/bin/python
legacy="$PWD/$out/transformers-4.53"
"$py" -m pip install --no-index --no-deps --find-links "$out/wheels" --target "$legacy" \
    'transformers==4.53.3' 'tokenizers==0.21.4' 'huggingface-hub==0.35.3'
export PYTHONPATH="$legacy${PYTHONPATH:+:$PYTHONPATH}"
"$py" -c 'import transformers; assert transformers.__version__ == "4.53.3"'
runner=run_native_pre_ig_paired.py
bash scripts/launch_native_pre_ig_paired.sh 4 InternVL3_5-4B "$runner" 19000 &
bash scripts/launch_native_pre_ig_paired.sh 5 MiniCPM-V-4_5 "$runner" 19500 &
bash scripts/launch_native_pre_ig_paired.sh 1 LLaVA-OneVision-1.5-4B-Instruct "$runner" 20000 &
status=0
for pid in $(jobs -p); do wait "$pid" || status=1; done
exit "$status"
