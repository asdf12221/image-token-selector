#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/spinbench-post-ig-option-reorder-20261120
test -s "$out/manifest.json"
if [[ ${1:-} == worker ]]; then
    exec 8>"$out/queue.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
    [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
    while true; do
        [[ -s $out/completion.json ]] && exit 0
        active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
        count=0
        for path in results/*option-reorder*/progress*.json results/spinbench-no-options-pre-ig-20261120/progress.json; do
            [[ -s $path && $path != "$out/progress.json" ]] || continue
            pid=$(sed -nE 's/^ *"pid": ([0-9]+),?$/\1/p' "$path")
            if [[ -n $pid ]] && rg -qx "$pid" <<<"$active"; then
                ((count+=1))
            fi
        done
        free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((count < 4)) && [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500)); then break; fi
        printf '%s queued: %s existing evaluations, GPU 1 free %s MiB\n' "$(date -Is)" "$count" "$free"
        sleep 30
    done
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/run_spinbench_post_ig_option_reorder.py run
fi
nohup setsid bash "$0" worker >>"$out/gpu1.log" 2>&1 </dev/null &
echo $! >"$out/gpu1.pid"
