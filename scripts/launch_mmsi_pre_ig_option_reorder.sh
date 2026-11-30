#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/mmsi-pre-ig-option-reorder-20261120
runner=scripts/run_mmsi_pre_ig_option_reorder.py
if [[ ${2:-} == offload || ${1:-} == offload ]]; then
    out=results/mmsi-pre-ig-option-reorder-offload-20261120
    runner=scripts/run_mmsi_pre_ig_option_reorder_offload.py
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
test -s "$out/manifest.json"
gpu_query() { nvidia-smi "$@"; }
if [[ ${1:-} == worker ]]; then
    exec 8>"$out/queue.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(gpu_query -i 7 --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    while true; do
        [[ -s $out/completion.json ]] && exit 0
        active=$(gpu_query --query-compute-apps=pid --format=csv,noheader,nounits)
        count=0
        for path in results/full-pre-ig-option-reorder-20261119/progress.json \
                    results/full-cross-dataset-pre-ig-option-reorder-20261120/progress-{cv_bench,embspatial}.json \
                    results/more-pre-ig-option-reorder-20261120/progress-{3dsrbench,mmvp}.json; do
            pid=$(sed -nE 's/^ *"pid": ([0-9]+),?$/\1/p' "$path")
            if [[ -n $pid ]] && rg -qx "$pid" <<<"$active"; then
                ((count+=1))
            fi
        done
        free=$(gpu_query -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((count < 4)) && [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500)); then break; fi
        printf '%s queued: %s existing evaluations, GPU 7 free %s MiB\n' "$(date -Is)" "$count" "$free"
        sleep 30
    done
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u "$runner" run
fi
nohup setsid bash "$0" worker "${1:-}" >>"$out/gpu7.log" 2>&1 </dev/null &
echo $! >"$out/gpu7.pid"
