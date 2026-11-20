#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/spinbench-reordered-gold-ig-v2-20261120
test -s "$out/manifest.json"
if [[ ${1:-} == worker ]]; then
    exec 8>"$out/queue.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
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
        free=$(nvidia-smi -i 2 --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((count < 4)) && [[ $free =~ ^[0-9]+$ ]] && ((free >= 22500)); then break; fi
        printf '%s queued: %s existing evaluations, GPU 2 free %s MiB\n' "$(date -Is)" "$count" "$free"
        sleep 30
    done
    exec /home/jingyue/icml2027/.venv-vsibench/bin/python -u scripts/run_spinbench_reordered_gold_ig_v2.py run
fi
nohup setsid bash "$0" worker >>"$out/gpu2.log" 2>&1 </dev/null &
echo $! >"$out/gpu2.pid"
