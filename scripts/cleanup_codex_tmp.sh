#!/usr/bin/env bash
set -euo pipefail

tmp_root=/tmp
prefix=codex-icml2027-
current_uid=$(id -u)

# Restrict deletion to immediate child directories with our exact task prefix,
# owned by this user, older than seven days, and without an active marker.
while IFS= read -r -d '' dir; do
    [[ "$(dirname -- "$dir")" == "$tmp_root" ]] || continue
    [[ "$(basename -- "$dir")" == "$prefix"* ]] || continue
    [[ ! -e "$dir/.active" ]] || continue
    [[ ! -L "$dir" ]] || continue
    owner=$(stat -c '%u' -- "$dir")
    [[ "$owner" == "$current_uid" ]] || continue
    python3 - "$dir" "$tmp_root" "$prefix" "$current_uid" <<'PY'
import os
from pathlib import Path
import shutil
import sys

path = Path(sys.argv[1])
root = Path(sys.argv[2])
prefix = sys.argv[3]
uid = int(sys.argv[4])
if (path.parent == root and path.name.startswith(prefix) and not path.is_symlink()
        and not (path / ".active").exists() and path.stat().st_uid == uid):
    shutil.rmtree(path)
PY
done < <(find "$tmp_root" -mindepth 1 -maxdepth 1 -type d -uid "$current_uid" \
    -name 'codex-icml2027-*' -mmin +10080 -print0)
