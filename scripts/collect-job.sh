#!/usr/bin/env bash
# Run inside one allocated GPU/container. No benchmark request is sent before its tier probe.
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
collector=("${PYTHON:-python3}" "$root/scripts/collect.py")
run_dir= source_dir= gate_weights= specialist_weights= port=8000 workers=1
prepare=() split=() probe_only=0 offline=0
while (($#)); do
    case "$1" in
        --run-dir) run_dir=${2:?}; shift 2 ;;
        --source-dir) source_dir=${2:?}; shift 2 ;;
        --gate-weights) gate_weights=${2:?}; shift 2 ;;
        --specialist-weights) specialist_weights=${2:?}; shift 2 ;;
        --port) port=${2:?}; shift 2 ;;
        --workers) workers=${2:?}; shift 2 ;;
        --train|--calibration|--test) prepare+=("$1" "${2:?}"); shift 2 ;;
        --development-only) split=("$1"); shift ;;
        --probe-only) probe_only=1; shift ;;
        --offline) offline=1; shift ;;
        --help|-h)
            printf '%s\n' 'Usage: bash scripts/collect-job.sh --run-dir DIR [--source-dir DIR] [--gate-weights DIR] [--specialist-weights DIR]' \
                '       [--offline] [--probe-only] [--development-only] [--train N] [--calibration N] [--test N] [--workers N] [--port N]' \
                'Without --source-dir, stage the pinned download under RUN_DIR/source. --offline requires both local weight directories and a staged source, except that --probe-only needs no source.'
            exit 0 ;;
        *) printf 'collect-job: unknown argument %s\n' "$1" >&2; exit 2 ;;
    esac
done
[[ -n $run_dir ]] || { printf '%s\n' 'collect-job: --run-dir is required' >&2; exit 2; }
# Refuse to create logs in the checkout or in a public directory before any server starts.
run_dir=$(realpath -m -- "$run_dir")
case "$run_dir/" in "$root/"*) printf '%s\n' 'collect-job: use a run directory outside the checkout' >&2; exit 2 ;; esac
mkdir -p -- "$run_dir"
[[ -O $run_dir && $(stat -c %a -- "$run_dir") == 700 ]] || { printf '%s\n' 'collect-job: run directory must be yours and mode 0700' >&2; exit 2; }
exec 9>"$run_dir/.job.lock"
flock -n 9 || { printf '%s\n' 'collect-job: another job uses this run directory' >&2; exit 1; }
if ((offline)); then
    [[ -d $gate_weights && -d $specialist_weights && ( -d $source_dir || $probe_only == 1 ) ]] || {
        printf '%s\n' 'collect-job: offline run needs local weights and source (unless probe-only)' >&2; exit 2;
    }
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
if ((!probe_only)); then
    if [[ -z $source_dir ]]; then
        source_dir="$run_dir/source"
        "${collector[@]}" source --source-dir "$source_dir"
    fi
    "${collector[@]}" prepare --source-dir "$source_dir" --run-dir "$run_dir" "${prepare[@]}"
fi

pid=
stop_server() {
    [[ -n $pid ]] || return 0
    kill -TERM -- "-$pid" 2>/dev/null || true
    for ((tries=0; tries<50; tries++)); do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 0.1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

url="http://127.0.0.1:$port"
for tier in gate specialist; do
    args=()
    weights=$gate_weights
    [[ $tier != specialist ]] || weights=$specialist_weights
    [[ -z $weights ]] || args=(--weights "$weights")
    "${collector[0]}" -c 'import socket, sys; s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", int(sys.argv[1])))' "$port"
    setsid "${collector[@]}" serve "$tier" --port "$port" "${args[@]}" >>"$run_dir/$tier.log" 2>&1 9>&- &
    pid=$!
    deadline=$((SECONDS + ${STARTUP_TIMEOUT:-600}))
    until curl --noproxy '*' --max-time 2 --silent --fail "$url/health" >/dev/null; do
        if ((SECONDS >= deadline)) || ! kill -0 "$pid" 2>/dev/null; then
            printf 'collect-job: %s startup failed; see private log\n' "$tier" >&2
            exit 1
        fi
        sleep 1
    done
    "${collector[@]}" probe "$tier" --base-url "$url"
    if ((!probe_only)); then
        "${collector[@]}" "$tier" --base-url "$url" --run-dir "$run_dir" --workers "$workers" "${split[@]}"
    fi
    stop_server
done
if ((!probe_only)); then
    "${collector[@]}" merge --run-dir "$run_dir" "${split[@]}"
fi
