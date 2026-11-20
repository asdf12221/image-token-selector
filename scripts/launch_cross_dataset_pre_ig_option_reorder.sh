#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/cross-dataset-pre-ig-option-reorder-20261120
runner=scripts/run_cross_dataset_pre_ig_option_reorder.py
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
if [[ ${1:-} == eval ]]; then
    gpu=$2
    task=$3
    exec 8>"$out/gpu$gpu.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
    exec "$py" -u "$runner" run --task "$task" --gpu "$gpu"
fi
if [[ -f $out/gpu1.pid ]]; then
    pid=$(cat "$out/gpu1.pid")
    if [[ $pid =~ ^[0-9]+$ && -r /proc/$pid/cmdline ]]; then
        mapfile -d '' -t args <"/proc/$pid/cmdline"
        if [[ ${args[*]} == "bash $0 worker" && $(readlink "/proc/$pid/cwd") == "$PWD" ]]; then
            kill -TERM "$pid"
        fi
    fi
fi
test -s "$out/manifest.json"
nohup setsid bash "$0" eval 2 cv_bench >"$out/gpu2.log" 2>&1 </dev/null &
echo $! >"$out/gpu2.pid"
nohup setsid bash "$0" eval 3 embspatial >"$out/gpu3.log" 2>&1 </dev/null &
echo $! >"$out/gpu3.pid"
