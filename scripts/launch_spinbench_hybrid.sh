#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
scope=$1
gpu=$2
out="results/spinbench-q35-hybrid/$scope"
mkdir -p "$out"
exec 8>"results/multimodel-reordered-pre-ig-20261124/gpu$gpu.lock"
flock 8
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits) < 22000 )); do sleep 20; done
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec ../../.venv-vsibench/bin/python -u scripts/spinbench_hybrid_flow.py --model Qwen3.5-9B --scope "$scope" --out "$out"
