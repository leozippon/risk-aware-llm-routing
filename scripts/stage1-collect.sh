#!/usr/bin/env bash
# Run inside an existing allocation; this script never submits a job.
set +x
set -euo pipefail
umask 077
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
usage() {
    printf '%s\n' 'Usage: stage1-collect.sh pilot|dev|test --physics-report FILE --questions-dir DIR --gate-weights DIR --specialist-weights DIR' \
        '       stage1-collect.sh probe (--physics-report FILE | --max-model-len N) --gate-weights DIR --specialist-weights DIR' \
        '       [--run-dir DIR (default ROUTING_RUN_DIR)] [--workers 1..8] [--port 8000]' \
        'Reuse or transfer checkpoints between jobs; freeze the completed dev capture before test.'
}
die() { printf 'stage1-collect: %s\n' "$*" >&2; exit 1; }
phase=${1:-}
case $phase in
    --help|-h) usage; exit ;;
    pilot|dev|test|probe) shift ;;
    *) usage >&2; exit 2 ;;
esac
run_dir=${ROUTING_RUN_DIR:-}
questions_dir= gate_weights= specialist_weights= physics= max_model_len= workers=1 port=8000
while (($#)); do
    case "$1" in
        --run-dir) run_dir=${2:?}; shift 2 ;;
        --questions-dir) questions_dir=${2:?}; shift 2 ;;
        --gate-weights) gate_weights=${2:?}; shift 2 ;;
        --specialist-weights) specialist_weights=${2:?}; shift 2 ;;
        --physics-report) physics=${2:?}; shift 2 ;;
        --max-model-len) max_model_len=${2:?}; shift 2 ;;
        --workers) workers=${2:?}; shift 2 ;;
        --port) port=${2:?}; shift 2 ;;
        --help|-h) usage; exit ;;
        *) die "unknown argument $1" ;;
    esac
done
[[ -n $run_dir && -d $gate_weights && -d $specialist_weights ]] || die 'run directory and both local model directories are required'
if [[ $phase != probe ]]; then
    [[ -d $questions_dir && -f $physics && -z $max_model_len ]] || die 'collection requires --questions-dir and --physics-report'
fi
engine=()
if [[ -n $physics && -z $max_model_len ]]; then
    engine=(--physics-report "$(realpath -e -- "$physics")")
elif [[ -n $max_model_len && -z $physics ]]; then
    engine=(--max-model-len "$max_model_len")
else
    die 'provide exactly one --physics-report or --max-model-len (standalone probe only)'
fi
[[ $workers =~ ^[1-8]$ && $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || die 'invalid workers or port'
startup_timeout=${STARTUP_TIMEOUT:-900}
[[ $startup_timeout =~ ^[1-9][0-9]{0,5}$ ]] || die 'STARTUP_TIMEOUT must be positive whole seconds'
run_dir=$(realpath -m -- "$run_dir")
case "$run_dir/" in "$root/"*) die 'run directory must be outside the checkout' ;; esac
mkdir -p -- "$run_dir"
[[ -O $run_dir && $(stat -c %a -- "$run_dir") == 700 ]] || die 'run directory must be yours and mode 0700'
exec 9>"$run_dir/.stage1-job.lock"
flock -n 9 || die 'another job is using this run directory'
gate_weights=$(realpath -- "$gate_weights")
specialist_weights=$(realpath -- "$specialist_weights")
python=$(command -v "${PYTHON:-python3}")
collector=("$python" "$root/scripts/stage1-collect.py")
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
unset VLLM_API_KEY
collect=(--run-dir "$run_dir" --gate-weights "$gate_weights" --specialist-weights "$specialist_weights")
if [[ $phase != probe ]]; then
    collect+=(--questions-dir "$(realpath -- "$questions_dir")" "${engine[@]}")
    "${collector[@]}" prepare "$phase" "${collect[@]}"
fi
pid=
scratch=$(mktemp -d /tmp/routing-stage1-XXXXXXXXXX)
stop_server() {
    [[ -n $pid ]] || return 0
    kill -TERM -- "-$pid" 2>/dev/null || true
    for ((i=0; i<50; i++)); do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 0.1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=
}
cleanup() {
    stop_server
    rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
export STAGE1_LOCAL_SCRATCH="$scratch" XDG_CACHE_HOME="$scratch/xdg" HF_HOME="$scratch/hf"
cd -- "$scratch"

url="http://127.0.0.1:$port"
for tier in gate specialist; do
    if [[ $phase != probe ]]; then
        pending=$("${collector[@]}" pending "$phase" "$tier" "${collect[@]}")
        if [[ $pending == 0 ]]; then continue; fi
    fi
    weights=$gate_weights
    if [[ $tier == specialist ]]; then weights=$specialist_weights; fi
    serve=(--weights "$weights" --port "$port" "${engine[@]}")
    "$python" -c 'import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",int(sys.argv[1])))' "$port"
    setsid "${collector[@]}" serve "$tier" "${serve[@]}" >>"$run_dir/$phase.$tier.server.log" 2>&1 9>&- &
    pid=$!
    deadline=$((SECONDS + startup_timeout))
    until curl --noproxy '*' --max-time 2 --silent --fail "$url/health" >/dev/null; do
        kill -0 "$pid" 2>/dev/null || die "$tier exited before readiness; see private $phase.$tier.server.log"
        ((SECONDS < deadline)) || die "$tier did not become ready in ${startup_timeout}s; see private $phase.$tier.server.log"
        sleep 1
    done
    if [[ $phase == probe ]]; then
        "${collector[@]}" probe "$tier" --weights "$weights" --base-url "$url" "${engine[@]}" >"$run_dir/$phase.$tier.json"
    else
        "${collector[@]}" capture "$phase" "$tier" "${collect[@]}" --base-url "$url" --workers "$workers"
    fi
    stop_server
done
if [[ $phase != probe ]]; then
    "${collector[@]}" merge "$phase" "${collect[@]}"
fi
