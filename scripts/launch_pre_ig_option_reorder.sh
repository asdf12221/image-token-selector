#!/usr/bin/env bash
# Layer-shard one BF16 model across physical devices 4,5,6.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/pre-ig-option-reorder-20261119
python=/home/jingyue/icml2027/.venv-vsibench/bin/python
runner=scripts/run_pre_ig_option_reorder.py
if [[ ${1:-} == model ]]; then
    exec 8>"$out/controller.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 4,5,6 --query-gpu=uuid --format=csv,noheader | paste -sd,)
    [[ $CUDA_VISIBLE_DEVICES == GPU-*,GPU-*,GPU-* ]]
    "$python" -u "$runner" run
    "$python" "$runner" report
else
    for gpu in 4 5 6; do
        if [[ -f $out/launcher-gpu$gpu.pid ]]; then
            pid=$(cat "$out/launcher-gpu$gpu.pid")
            if [[ $pid =~ ^[0-9]+$ && -r /proc/$pid/cmdline ]]; then
                mapfile -d '' -t args <"/proc/$pid/cmdline"
                if [[ ${args[*]} == "bash scripts/launch_pre_ig_option_reorder.sh worker $gpu" ]]; then
                    kill -TERM "$pid"
                fi
            fi
        fi
    done
    test -s "$out/manifest.json"
    nohup setsid bash "$0" model >"$out/model-parallel.log" 2>&1 </dev/null &
    echo $! >"$out/controller.pid"
fi
