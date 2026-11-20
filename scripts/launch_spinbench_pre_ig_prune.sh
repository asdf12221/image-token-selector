#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/spinbench-pre-ig-prune-option-reorder-20261120
test -s "$out/manifest.json"
if [[ ${1:-} == worker ]]; then
    exec 8>"$out/queue.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 3 --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    free=$(nvidia-smi -i 3 --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500))
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/run_spinbench_pre_ig_prune.py run
fi
nohup setsid bash "$0" worker >>"$out/gpu3.log" 2>&1 </dev/null &
echo $! >"$out/gpu3.pid"
