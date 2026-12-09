#!/usr/bin/env bash
# Custom Zenith entry: freeze or test, writing only to the job's private artifacts.
set +x
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" "$root/scripts/stage1-evaluate.py" "$@"
