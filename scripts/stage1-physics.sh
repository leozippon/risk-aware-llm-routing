#!/usr/bin/env bash
# Custom one-A100 workload for the existing zone 5 zenith-job.sh entry point.
set +x
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
unset VLLM_API_KEY
# Use the new pair only when transfer verification has committed its receipt.
# Do not keep an allocated A100 idle waiting for an unfinished SSH transfer.
if [[ ${1:-} == --staged-pairs ]]; then
    shift
    new=${ROUTING_STAGE1_ROOT:?}; old=/personal_fast_storage/routing-stage0-20261209
    skip=()
    if [[ -f $new/inputs-manifest.json ]]; then
        "${PYTHON:-python3}" - "$new/inputs-manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))['official_inputs']
if [m[k]['revision'] for k in ('models/gate', 'models/specialist')] != [
    '15852e8c16360a2fea060d615a32b45270f8a8fc', 'c202236235762e1c871ad0ccb60c8ee5ba337b9a']:
    raise SystemExit('hybrid model receipt has unexpected revisions')
PY
        sha256sum "$new/inputs-manifest.json" >"${ROUTING_RUN_DIR:?}/hybrid-receipt.sha256"
    else
        skip=(--unavailable-hybrid unverified-weight-transfer)
    fi
    test -s "$old/inputs-manifest.json"
    set -- --gate-weights "$new/models/gate" --specialist-weights "$new/models/specialist" \
        --fallback-gate-weights "$old/models/gate" --fallback-specialist-weights "$old/models/specialist" "${skip[@]}" "$@"
fi
exec "${PYTHON:-python3}" "$root/scripts/stage1-physics.py" "$@"
