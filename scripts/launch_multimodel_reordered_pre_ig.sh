#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=results/multimodel-reordered-pre-ig-20261124
mkdir -p "$out"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_ORDER=PCI_BUS_ID
models=(Qwen3.5-9B Qwen3.5-4B Qwen2.5-VL-7B-Instruct Qwen2.5-VL-3B-Instruct Qwen3-VL-4B-Instruct Qwen3-VL-8B-Instruct)
for i in "${!models[@]}"; do
 (
  model=${models[i]}
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$i" --query-gpu=uuid --format=csv,noheader)
  exec 8>"$out/gpu$i.lock"
  flock -n 8
  py=../../.venv-vsibench/bin/python
  while (( $(nvidia-smi -i "$i" --query-gpu=memory.free --format=csv,noheader,nounits) < 22500 )); do sleep 15; done
  "$py" -u scripts/run_multimodel_reordered_pre_ig.py --model "$model" --out "$out" --smoke >"$out/$model.smoke.log" 2>&1
  "$py" -u scripts/run_multimodel_reordered_pre_ig.py --model "$model" --out "$out" >"$out/$model.log" 2>&1
 ) &
done
for pid in $(jobs -p); do wait "$pid" || echo "Worker $pid failed"; done
