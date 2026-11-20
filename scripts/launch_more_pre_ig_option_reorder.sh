#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/more-pre-ig-option-reorder-20261120
if [[ ${1:-} == worker ]]; then
    gpu=$2
    task=$3
    exec 8>"$out/gpu$gpu.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID MORE_IG_GPU="$gpu"
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    while true; do
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500)); then break; fi
        printf '%s waiting on GPU %s (%s MiB free)\n' "$(date -Is)" "$gpu" "$free"
        sleep 20
    done
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/run_more_pre_ig_option_reorder.py run --task "$task"
fi
test -s "$out/manifest.json"
nohup setsid bash "$0" worker 0 3dsrbench >"$out/gpu0.log" 2>&1 </dev/null &
echo $! >"$out/gpu0.pid"
nohup setsid bash "$0" worker 7 mmvp >"$out/gpu7.log" 2>&1 </dev/null &
echo $! >"$out/gpu7.pid"
