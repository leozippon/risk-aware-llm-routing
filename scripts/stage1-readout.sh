#!/usr/bin/env bash
# Run on the single low-priority A100 allocated by the existing Zenith entry:
# ROUTING_ZENITH_CLASS=low_priority scripts/zenith-job.sh start -- scripts/stage1-readout.sh PILOT_ARTIFACTS PHYSICS_JSON
set +x
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset VLLM_API_KEY
exec "${PYTHON:-python3}" "$root/scripts/stage1-readout.py" "$@"
