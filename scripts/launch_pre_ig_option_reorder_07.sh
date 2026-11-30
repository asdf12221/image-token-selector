#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/pre-ig-option-reorder-20261119
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
if [[ ${1:-} == model ]]; then
    exec 8>"$out/controller-07.lock"
    flock -n 8
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0,7 --query-gpu=uuid --format=csv,noheader | paste -sd,)
    [[ $CUDA_VISIBLE_DEVICES == GPU-*,GPU-* ]]
    mapfile -t available < <(nvidia-smi -i 0,7 --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ ${#available[@]} == 2 ]]
    for mb in "${available[@]}"; do
        [[ $mb =~ ^[0-9]+$ ]] && ((mb >= 13000)) || exit 1
    done
    pid=$("$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["pid"] if p["phase"]!="done" and "physical_gpus" not in p else "")' "$out/progress.json")
    if [[ $pid =~ ^[0-9]+$ && -r /proc/$pid/cmdline ]]; then
        mapfile -d '' -t args <"/proc/$pid/cmdline"
        if [[ ${args[*]} == "$py -u scripts/run_pre_ig_option_reorder.py run" && $(readlink "/proc/$pid/cwd") == "$PWD" ]]; then
            kill -TERM "$pid"
        fi
    fi
    exec 9>"$out/model-parallel.lock"
    flock -w 30 9
    flock -u 9
    exec "$py" -u scripts/run_pre_ig_option_reorder_07.py
else
    nohup setsid bash "$0" model >"$out/model-parallel-07.log" 2>&1 </dev/null &
    echo $! >"$out/controller-07.pid"
fi
