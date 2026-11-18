#!/usr/bin/env bash
set -euo pipefail
out=results/pre-ig-speed-20261118
py=/home/jingyue/icml2027/.venv-vsibench/bin/python
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 10; done
done
"$py" scripts/report_pre_ig_speed.py
"$py" -c 'import json; s=json.load(open("results/pre-ig-speed-20261118/summary.json")); assert s["n"]==s["expected"]'
visible=7
while ! nvidia-smi -i "$visible" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1+0<512 && $2+0<5 {free=1} END {exit !free}'; do sleep 30; done
export CUDA_VISIBLE_DEVICES="$visible"
"$py" scripts/run_pre_ig_speed.py timing > "$out/timing.log" 2>&1
"$py" scripts/report_pre_ig_speed.py
"$py" scripts/benchmark_pre_ig_adaptive.py > "$out/adaptive-timing.log" 2>&1
"$py" scripts/report_pre_ig_speed.py
