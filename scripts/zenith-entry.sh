#!/usr/bin/env bash
# Remote Zenith GPFS helper and in-container workload entrypoint.
set +x
set -euo pipefail
umask 077
unset ZENITH_API_TOKEN ZENITH_IDEMPOTENCY_KEY

die() { printf 'zenith-entry: %s\n' "$*" >&2; exit 1; }

gpfs_mounted() {
    [[ $(findmnt -rn -o TARGET,FSTYPE --target "$1" 2>/dev/null || true) == '/personal_fast_storage gpfs' ]]
}

private_gpfs_dir() {
    [[ -d $1 && ! -L $1 && $(stat -c '%a:%u' -- "$1") == "700:$UID" ]] && gpfs_mounted "$1" ||
        die "expected an owned 0700 directory on mounted personal GPFS: $1"
}

validate_run_path() {
    local root=$1 run=$2 name
    [[ $root == /personal_fast_storage/* && $root != *..* ]] || die "invalid GPFS root: $root"
    name=${run#"$root/runs/"}
    [[ $run == "$root/runs/$name" && $name =~ ^[a-z0-9][a-z0-9-]*-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]{8,12}$ ]] ||
        die "invalid run path: $run"
}

check_quota() {
    local limit_gib=${1:-92}
    [[ $limit_gib =~ ^[1-9][0-9]{0,2}$ ]] || die "invalid quota limit GiB: $limit_gib"
    gpfs_mounted /personal_fast_storage || die '/personal_fast_storage is not mounted as GPFS (wrong zone?)'
    local used_bytes hard_bytes limit_bytes
    used_bytes=$(find /personal_fast_storage -mindepth 1 -maxdepth 1 -not -name '.snapshots' -print0 2>/dev/null | \
        xargs -0 -P 8 -I{} bash -o pipefail -c '
            timeout 600 du -sxB1 "$1" | awk "NR==1 {print \$1}" || {
                printf "quota usage read failed or timed out after 600 seconds\n" >&2
                exit 1
            }' _ {} | \
        awk '{s += $1} END {printf "%.0f\n", s + 0}') ||
        die 'failed to measure /personal_fast_storage usage'
    [[ $used_bytes =~ ^[0-9]+$ ]] || die "unexpected du output: $used_bytes"
    hard_bytes=$((100 * 1024 * 1024 * 1024))
    limit_bytes=$((limit_gib * 1024 * 1024 * 1024))
    awk -v u="$used_bytes" -v h="$hard_bytes" -v l="$limit_bytes" \
        'BEGIN { printf "gpfs_used_bytes=%s gpfs_used_gib=%.2f gpfs_hard_gib=%.0f gpfs_guard_gib=%.0f\n", u, u/1073741824, h/1073741824, l/1073741824 }'
    if (( used_bytes >= limit_bytes )); then
        die "personal GPFS usage (${used_bytes} B) reached safety guard (${limit_gib} GiB / 100 GiB hard limit); clean orphans first"
    fi
}

clean_orphans() {
    local runs_root=$1 apply=${2:-0}
    [[ $runs_root == /personal_fast_storage/*/runs && $runs_root != *..* ]] ||
        die "refusing to scan non-runs path: $runs_root"
    gpfs_mounted /personal_fast_storage || die '/personal_fast_storage is not mounted as GPFS'
    if [[ ! -d $runs_root ]]; then
        printf 'No runs directory at %s\n' "$runs_root"
        return 0
    fi
    local total_bytes=0 count=0 dir art has_data bytes
    shopt -s nullglob
    for dir in "$runs_root"/*; do
        [[ -d $dir && ! -L $dir ]] || continue
        art="$dir/artifacts"
        has_data=0
        if [[ -d $art ]]; then
            # Keep any run holding substantive artifacts or non-empty checkpoints.
            if find "$art" -maxdepth 3 -type f \( \
                -name '*.json' -o -name '*.jsonl' -o -name '*.jsonl.gz' \
                -o -name '*.sqlite3' -o -name '*.parquet' -o -name '*.csv' -o -name '*.svg' \
            \) -size +0c -print -quit | grep -q .; then
                has_data=1
            fi
        fi
        if (( has_data == 0 )); then
            bytes=$(timeout 30 du -sxB1 "$dir" 2>/dev/null | awk 'NR==1 {print $1}' || echo 0)
            total_bytes=$((total_bytes + bytes))
            count=$((count + 1))
            if (( apply == 1 )); then
                rm -rf -- "$dir"
                printf 'REMOVED %12d B  %s\n' "$bytes" "$dir"
            else
                printf 'ORPHAN  %12d B  %s\n' "$bytes" "$dir"
            fi
        fi
    done
    shopt -u nullglob
    awk -v c="$count" -v b="$total_bytes" -v a="$apply" \
        'BEGIN { printf "summary: %s %d orphan run dir(s), %.2f MiB (%d B)\n", (a ? "removed" : "found"), c, b/1048576, b }'
}

mode=run
case ${1:-} in
    --check-quota)
        shift
        check_quota "${1:-92}"
        exit 0
        ;;
    --clean-orphans)
        shift
        [[ $# -ge 1 ]] || die 'usage: --clean-orphans RUNS_ROOT [0|1]'
        clean_orphans "$1" "${2:-0}"
        exit 0
        ;;
    --prepare|--check-run)
        mode=$1
        shift
        ;;
esac

[[ $# -ge 3 ]] || die 'usage: zenith-entry.sh [--prepare|--check-run] REMOTE_ROOT REMOTE_RUN ENTRY [ARGS ...]'
root=$1
run=$2
entry=$3
shift 3

validate_run_path "$root" "$run"

case $mode in
    --prepare)
        gpfs_mounted /personal_fast_storage || die '/personal_fast_storage is not mounted as GPFS (wrong zone?)'
        mkdir -p -- "$root" "$root/runs"
        chmod 700 -- "$root" "$root/runs"
        private_gpfs_dir "$root"
        private_gpfs_dir "$root/runs"
        # Optional staged input checks passed as trailing args: models_root panel_dir judge_dir
        for req_path in "$@"; do
            [[ -z $req_path || -e $req_path ]] || die "expected staged GPFS asset not found: $req_path"
        done
        # Refuse to reuse an existing run directory.
        mkdir -- "$run"
        mkdir -- "$run/checkout" "$run/artifacts"
        exit 0
        ;;
    --check-run)
        private_gpfs_dir "$root"
        private_gpfs_dir "$root/runs"
        private_gpfs_dir "$run"
        private_gpfs_dir "$run/checkout"
        private_gpfs_dir "$run/artifacts"
        exit 0
        ;;
esac

# Normal in-container execution.
private_gpfs_dir "$root"
private_gpfs_dir "$run"
private_gpfs_dir "$run/checkout"
private_gpfs_dir "$run/artifacts"

[[ $entry =~ ^scripts/[A-Za-z0-9][A-Za-z0-9._-]*\.(py|sh)$ &&
    $entry != scripts/zenith-entry.sh && $entry != scripts/zenith-job.sh ]] ||
    die "unsupported entrypoint: $entry"

# Guard against holding GPU allocations for pure CPU offline grading.
if [[ ${ROUTING_ALLOW_CPU_ON_GPU:-0} != 1 ]]; then
    for arg in "$@"; do
        if [[ $arg == --grade-only || $arg == --verify-only ]]; then
            die "refusing CPU-only flag ($arg) inside a GPU container; run locally or set ROUTING_ALLOW_CPU_ON_GPU=1"
        fi
    done
fi

export ROUTING_ROOT="$root"
export ROUTING_RUN_DIR="$run/artifacts"
export ROUTING_MODELS_ROOT="${ROUTING_MODELS_ROOT:-/personal_fast_storage/routing-stage0-20261209/models}"
export ROUTING_GATE_WEIGHTS="${ROUTING_GATE_WEIGHTS:-$ROUTING_MODELS_ROOT/gate}"
export ROUTING_SPECIALIST_WEIGHTS="${ROUTING_SPECIALIST_WEIGHTS:-$ROUTING_MODELS_ROOT/specialist}"
export ROUTING_PANEL_DIR="${ROUTING_PANEL_DIR:-/personal_fast_storage/routing-stage1/stage2-panel}"
export ROUTING_JUDGE_DIR="${ROUTING_JUDGE_DIR:-/personal_fast_storage/routing-stage1/judge-verified-v1}"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_HOST_IP=127.0.0.1
unset VLLM_API_KEY

# Keep temporary caches on container scratch without polluting personal GPFS.
scratch=$(mktemp -d /tmp/routing-job-XXXXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export XDG_CACHE_HOME="$scratch/xdg"
export HF_HOME="$scratch/hf"

exec >>"$ROUTING_RUN_DIR/stdout.log" 2>>"$ROUTING_RUN_DIR/stderr.log"
cd -- "$run/checkout"
export PYTHONPATH="$run/checkout/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$root/pydeps" && ! -L "$root/pydeps" ]]; then
    export PYTHONPATH="$PYTHONPATH:$root/pydeps"
fi

if [[ -f SOURCE_REVISION && ! -L SOURCE_REVISION ]]; then
    cp -- SOURCE_REVISION "$ROUTING_RUN_DIR/SOURCE_REVISION"
fi

[[ -f $entry && ! -L $entry && -r $entry ]] || die "missing entrypoint in checkout: $entry"

if [[ $entry == *.py ]]; then
    exec "${PYTHON:-python3}" "$entry" "$@"
else
    exec bash "$entry" "$@"
fi
