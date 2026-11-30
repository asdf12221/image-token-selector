#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
out=results/cross-architecture-pre-ig-controls
mkdir -p "$out"
python3 scripts/audit_multimodel_pre_ig_pairs.py > "$out/qwen-audit.txt"
test -s "$out/qwen-audit.txt"
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
models=(paligemma2-10b-mix-448 Idefics3-8B-Llama3)
for j in 0 1; do (
  gpu=$((j+2))
  exec 8>"results/multimodel-reordered-pre-ig-20261124/gpu$gpu.lock"
  flock 8
  while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 22000 )); do sleep 20; done
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
  model=${models[j]}
  py=../../.venv-vsibench/bin/python
  "$py" -u scripts/run_cross_arch_pre_ig_controls.py --model "$model" --out "$out" --smoke > "$out/$model.smoke.log" 2>&1
  "$py" -u scripts/run_cross_arch_pre_ig_controls.py --model "$model" --out "$out" > "$out/$model.log" 2>&1
) & done
wait
