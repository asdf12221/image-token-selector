#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=results/cross-architecture-pre-ig-paired
py=${PAIR_PYTHON:-../../.venv-vsibench/bin/python}
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
run() (
    local gpu=$1 model=$2 runner=$3 minimum=$4
    exec 8>"results/multimodel-reordered-pre-ig-20261124/gpu$gpu.lock"
    flock 8
    while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < minimum )); do sleep 20; done
    export CUDA_VISIBLE_DEVICES
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    printf '%s GPU %s %s smoke\n' "$(date -Is)" "$gpu" "$model"
    "$py" -u "scripts/$runner" --model "$model" --out "$out" --smoke > "$out/$model.smoke.log" 2>&1 || return 1
    printf '%s GPU %s %s full\n' "$(date -Is)" "$gpu" "$model"
    "$py" -u "scripts/$runner" --model "$model" --out "$out" > "$out/$model.log" 2>&1
)
if (( $# )); then
    run "$@"
    exit
fi
runner=run_native_pre_ig_paired.py
run 0 MiniCPM-V-4_5 "$runner" 22000 &
run 2 gemma-4-E4B-it "$runner" 22000 &
run 4 InternVL3_5-4B "$runner" 19000 &
run 5 LLaVA-OneVision-1.5-4B-Instruct "$runner" 19000 &
run 0 Qwen3-VL-2B-Instruct run_multimodel_reordered_pre_ig.py 16000 &
status=0
for pid in $(jobs -p); do wait "$pid" || status=1; done
exit "$status"
