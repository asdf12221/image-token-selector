#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_dir="$(mktemp -d /tmp/codex-vsibench-install-XXXXXXXX)"
trap 'rm -rf -- "$task_dir"' EXIT
export TMPDIR="$task_dir"
export PIP_CACHE_DIR="$task_dir/pip-cache"
venv_dir="$project_dir/.venv-vsibench"

# Debian's system Python may omit ensurepip; use the installed system pip
# only to bootstrap pip into the isolated environment.
python3 -m venv --without-pip "$venv_dir"
if ! "$venv_dir/bin/python" -m pip --version >/dev/null 2>&1; then
    PYTHONPATH=/usr/lib/python3/dist-packages "$venv_dir/bin/python" -m pip install \
        --ignore-installed --timeout 30 --retries 1 pip
fi
"$venv_dir/bin/python" -m pip install --upgrade \
    torch torchvision transformers accelerate 'lmms-eval[video]' qwen-vl-utils av
mkdir -p "$project_dir/requirements"
"$venv_dir/bin/python" -m pip freeze > "$project_dir/requirements/vsibench-environment.txt"
printf 'Environment installed: %s\n' "$venv_dir"
