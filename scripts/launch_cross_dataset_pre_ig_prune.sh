#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/full-cross-dataset-pre-ig-prune-20261120
test -s "$out/manifest.json"
if [[ ${1:-} == worker ]]; then
    task=$2
    case "$task" in
        cv_bench) gpu=2 ;;
        embspatial) gpu=3 ;;
        *) exit 1 ;;
    esac
    exec 8>"$out/gpu$gpu.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500))
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/run_cross_dataset_pre_ig_prune.py run --task "$task"
fi
for task in cv_bench embspatial; do
    nohup setsid bash "$0" worker "$task" >>"$out/$task.log" 2>&1 </dev/null &
    echo $! >"$out/$task.pid"
done
