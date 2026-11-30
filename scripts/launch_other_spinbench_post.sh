#!/usr/bin/env bash
set -eu
gpu=$1
name=$2
exec 8>"results/multimodel-reordered-pre-ig-20261124/gpu$gpu.lock"
flock 8
while (( $(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)<21000 )); do sleep 10; done
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ $name == InternVL* ]]; then export PYTHONPATH="$PWD/results/cross-architecture-pre-ig-paired/transformers-4.53${PYTHONPATH:+:$PYTHONPATH}"; fi
exec ../../.venv-vsibench/bin/python -u scripts/run_other_spinbench_post.py --model "$name" --out results/spinbench-cross-post-ig
