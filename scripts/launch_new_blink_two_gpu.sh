#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/new-datasets-pre-ig-option-reorder-20261120
if [[ ${1:-} == worker ]]; then
    exec 8>"$out/gpu2.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    gpu2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
    gpu1=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
    [[ $gpu2 == GPU-* && $gpu1 == GPU-* ]]
    for gpu in 1 2; do
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500))
    done
    export CUDA_VISIBLE_DEVICES="$gpu2,$gpu1"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/resume_new_blink_two_gpu.py
fi
nohup setsid bash "$0" worker >>"$out/blink-two-gpu.log" 2>&1 </dev/null &
echo $! >"$out/blink-two-gpu.pid"
