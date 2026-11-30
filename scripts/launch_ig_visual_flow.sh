#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=results/ig-visual-flow-50
mkdir -p "$out"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
run() (
    gpu=$1
    model=$2
    exec 8>"results/multimodel-reordered-pre-ig-20261124/gpu$gpu.lock"
    flock 8
    while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)<21500 )); do sleep 20; done
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    if [[ $model == InternVL* ]]; then export PYTHONPATH="$PWD/results/cross-architecture-pre-ig-paired/transformers-4.53${PYTHONPATH:+:$PYTHONPATH}"; fi
    py=../../.venv-vsibench/bin/python
    "$py" -u scripts/run_ig_visual_flow.py --model "$model" --out "$out" --smoke > "$out/$model.smoke.log" 2>&1 || return 1
    "$py" -u scripts/run_ig_visual_flow.py --model "$model" --out "$out" > "$out/$model.log" 2>&1
)
if (( $# )); then run "$@"; exit; fi
run 0 Qwen3-VL-2B-Instruct &
run 1 InternVL3_5-4B &
run 2 gemma-4-E4B-it &
run 3 Idefics3-8B-Llama3 &
status=0
for pid in $(jobs -p); do wait "$pid" || status=1; done
exit "$status"
