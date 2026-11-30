cd ~/icml2027/projects/image-token-selector || exit 1
set -eu
out=results/cross-architecture-pre-ig-controls
mkdir -p "$out" 
exec 9>"results/multimodel-reordered-pre-ig-20261124/gpu4.lock"
flock -n 9 || exit 1
while (( $(nvidia-smi -i 4 --query-gpu=memory.free --format=csv,noheader,nounits) < 21500 )); do sleep 30; done
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)
python3 scripts/audit_multimodel_pre_ig_pairs.py > "$out/internvl-audit.txt"
py=../../.venv-vsibench/bin/python
model=InternVL3_5-4B-HF
for mode in smoke scores; do
 args=()
 if [[ "$mode" == smoke ]]; then args+=(--smoke); fi
 "$py" -u scripts/run_internvl_pre_ig_controls.py --model "$model" --out "$out" "${args[@]}" > "$out/$model.$mode.log" 2>&1
done
