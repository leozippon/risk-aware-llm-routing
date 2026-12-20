#!/usr/bin/env bash
# Run the Stage 1 slot and memory capacity test in an already allocated zone 5 A100-80GB job.
set +x
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
unset VLLM_API_KEY
exec "${PYTHON:-python3}" -m triage.stage1.capacity "$@"
