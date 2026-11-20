#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/full-pre-ig-option-reorder-20261119
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
runner=scripts/run_full_pre_ig_option_reorder.py
if [[ ${1:-} == worker ]]; then
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[0-9]+$ ]] && (( free >= 22500 ))
    exec "$py" -u "$runner" run
fi
test -s "$out/manifest.json"
nohup setsid bash "$0" worker >"$out/gpu1.log" 2>&1 </dev/null &
echo $! >"$out/gpu1.pid"
