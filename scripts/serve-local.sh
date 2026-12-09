#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
env_dir=${ROUTING_VLLM_ENV:-${VIRTUAL_ENV:-}}
[[ -n $env_dir ]] || { echo 'serve-local: set ROUTING_VLLM_ENV or activate the vLLM environment' >&2; exit 2; }
if [[ ! -x "$env_dir/bin/python" || ! -x "$env_dir/bin/vllm" ]]; then
    printf 'serve-local: vLLM environment not found at %s\n' "$env_dir" >&2
    exit 1
fi
cd -- "$root"
export PYTHONPATH="$root/src"
export PATH="$env_dir/bin:$PATH"
exec "$env_dir/bin/python" -m triage.gateway "$@"
