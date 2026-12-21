#!/usr/bin/env bash
# Run the staged workload, with all output kept on personal GPFS.
set +x
set -euo pipefail
umask 077
unset ZENITH_API_TOKEN ZENITH_IDEMPOTENCY_KEY

die() { printf 'zenith-entry: %s\n' "$*" >&2; exit 1; }
private_gpfs_dir() {
    [[ -d $1 && ! -L $1 && $(stat -c '%a:%u' -- "$1") == "700:$UID" &&
        $(findmnt -rn -o TARGET,FSTYPE --target "$1") == '/personal_fast_storage gpfs' ]] ||
        die "expected an owned 0700 directory on the mounted personal GPFS: $1"
}

mode=run
case ${1:-} in --prepare|--check-stage1-run) mode=$1; shift ;; esac
root=$1 run=$2 entry=$3
shift 3
stage1=0
if [[ $root == /personal_fast_storage/routing-stage1 ]]; then
    stage1=1
    private_gpfs_dir "$root"
    name=${run#"$root/runs/"}
    [[ $run == "$root/runs/$name" && $name =~ ^stage[12]-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]{10}$ ]] || die 'invalid Stage 1 or 2 run path'
    [[ $mode == --check-stage1-run || $entry == scripts/stage[12]-*.sh ]] || die 'expected a Stage 1 or 2 workload'
    if [[ $mode == --prepare && ! -e $root/runs && ! -L $root/runs ]]; then
        mkdir -p -- "$root/runs"
    fi
    private_gpfs_dir "$root/runs"
    if [[ $mode != --prepare ]]; then
        private_gpfs_dir "$run"
        private_gpfs_dir "$run/checkout"
        private_gpfs_dir "$run/artifacts"
    fi
elif [[ $mode == --check-stage1-run || $entry == scripts/stage[12]-*.sh ]]; then
    die 'Stages 1 and 2 require their dedicated personal GPFS root'
fi

case $mode in
    --prepare)
        if (( ! stage1 )); then
            [[ -d $root && ! -L $root && -d $root/models/gate && -d $root/models/specialist ]] || die 'missing Stage 0 staged models'
            if [[ $entry == stage0 && ! -d $root/panel && ! -d $root/source/main ]]; then die 'missing Stage 0 source'; fi
            [[ ! -L $root/runs ]] || die 'runs directory must not be a symlink'
            mkdir -p -- "$root/runs"
        fi
        # Do not reuse a run directory, even if it looks empty.
        mkdir -- "$run"
        mkdir -- "$run/checkout" "$run/artifacts"
        exit ;;
    --check-stage1-run) exit ;;
esac

export ROUTING_GATE_WEIGHTS="$root/models/gate"
export ROUTING_SPECIALIST_WEIGHTS="$root/models/specialist"
export ROUTING_SOURCE_DIR="$root/source"
export ROUTING_RUN_DIR="$run/artifacts"
export PYTHONDONTWRITEBYTECODE=1

# A missing mount is fatal; never create fallback directories on the container disk.
[[ -d $ROUTING_RUN_DIR && ! -L $ROUTING_RUN_DIR ]] || exit 1
panel=$root/panel
use_panel=0
if [[ $entry == stage0 && -d $panel ]]; then
    use_panel=1
    shopt -s nullglob dotglob
    existing=("$ROUTING_RUN_DIR"/*)
    shopt -u nullglob dotglob
fi
exec >>"$ROUTING_RUN_DIR/stdout.log" 2>>"$ROUTING_RUN_DIR/stderr.log"
cd -- "$run/checkout"
if (( stage1 )); then
    [[ -f SOURCE_REVISION && ! -L SOURCE_REVISION ]] && IFS= read -r revision < SOURCE_REVISION &&
        [[ $revision =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]] || die 'missing or invalid Stage 1 checkout/SOURCE_REVISION'
    printf '%s\n' "$revision" >"$ROUTING_RUN_DIR/SOURCE_REVISION"
    export ROUTING_STAGE1_ROOT="$root"
    export PYTHONPATH="$run/checkout/src${PYTHONPATH:+:$PYTHONPATH}"
    exec bash "$entry" "$@"
fi
[[ -d $ROUTING_GATE_WEIGHTS && -d $ROUTING_SPECIALIST_WEIGHTS ]] || die 'staged models not found on personal GPFS'
case $entry in
    stage0|probe-only)
        source_dir=$ROUTING_SOURCE_DIR
        if (( use_panel )); then
            (( ${#existing[@]} == 0 )) || die 'cannot install the prepared panel into a nonempty run directory'
            panel_files=("$panel/manifest.json" "$panel/questions.jsonl" "$panel/gold.json")
            for file in "${panel_files[@]}"; do
                [[ -f $file && -r $file ]] || die "missing or unreadable panel file: $file"
            done
            install -m 600 -- "${panel_files[@]}" "$ROUTING_RUN_DIR/"
            # collect-job runs prepare; with its manifest present it does not read Parquet.
            source_dir=$panel
        elif [[ $entry == stage0 && ! -d $source_dir/main ]]; then
            die 'GSM8K source not found on personal GPFS'
        fi
        collect=(bash scripts/collect-job.sh --offline --workers 1 --run-dir "$ROUTING_RUN_DIR"
            --source-dir "$source_dir" --gate-weights "$ROUTING_GATE_WEIGHTS"
            --specialist-weights "$ROUTING_SPECIALIST_WEIGHTS")
        if [[ $entry == probe-only ]]; then exec "${collect[@]}" --probe-only; fi
        "${collect[@]}"
        responses=$ROUTING_RUN_DIR/responses.jsonl
        "${PYTHON:-python3}" scripts/evaluate.py "$responses" --out-dir "$ROUTING_RUN_DIR/sim"
        exec "${PYTHON:-python3}" scripts/calibration_report.py "$responses" --out "$ROUTING_RUN_DIR/calibration-report.json"
        ;;
    *) exec bash "$entry" "$@" ;;
esac
