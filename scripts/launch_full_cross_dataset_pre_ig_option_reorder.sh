#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/full-cross-dataset-pre-ig-option-reorder-20261120
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
runner=scripts/run_full_cross_dataset_pre_ig_option_reorder.py
if [[ ${1:-} == worker ]]; then
    gpu=$2
    dataset=$3
    exec 8>"$out/gpu$gpu.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CROSS_DATASET_FULL_GPU="$gpu"
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    while true; do
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500)); then
            break
        fi
        printf '%s waiting on GPU %s (%s MiB free)\n' "$(date -Is)" "$gpu" "$free"
        sleep 20
    done
    exec "$py" -u "$runner" run --task "$dataset"
fi
test -s "$out/manifest.json"
nohup setsid bash "$0" worker 2 cv_bench >"$out/gpu2.log" 2>&1 </dev/null &
echo $! >"$out/gpu2.pid"
nohup setsid bash "$0" worker 3 embspatial >"$out/gpu3.log" 2>&1 </dev/null &
echo $! >"$out/gpu3.pid"
