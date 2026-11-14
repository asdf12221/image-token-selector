#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_dir="$(mktemp -d /tmp/codex-icml2027-cambrian-env-XXXXXXXX)"
trap 'rm -rf -- "$task_dir"' EXIT
export TMPDIR="$task_dir"
export PIP_CACHE_DIR="$task_dir/pip-cache"
base_python="$project_dir/.venv-vsibench/bin/python"
venv_dir="$project_dir/.venv-cambrians-official"
"$base_python" -m venv --without-pip "$venv_dir"
base_site="$("$base_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
new_site="$("$venv_dir/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' "$base_site" > "$new_site/shared-evaluation-base.pth"
"$base_python" -m pip --python "$venv_dir/bin/python" install --ignore-installed --no-deps \
    -r "$project_dir/requirements/cambrians-official-overlay.txt"
printf 'Cambrian environment installed: %s\n' "$venv_dir"
