#!/usr/bin/env bash
# Local Zenith submission and result retrieval. Do not run this in the training image.
set +x
set -euo pipefail
umask 077
unset ZENITH_API_TOKEN ZENITH_IDEMPOTENCY_KEY

usage() {
    cat <<'EOF'
Usage:
  zenith-job.sh [--dry-run] start [--probe-only]
  zenith-job.sh [--dry-run] start -- scripts/ENTRY.sh [ARGS ...]
  zenith-job.sh resume [--retry-submit] RUN_ID
  zenith-job.sh fetch RUN_ID

Stage 0 uses an already running Zenith development machine sharing zone 5 GPFS.
The default is low_priority. Set ROUTING_ZENITH_CLASS=standard only after a recorded
low-priority denial. Start a fresh intent when changing execution class.
The pinned models and either panel/ or source/main/ must already be in
/personal_fast_storage/routing-stage0-20261209. Set ZGCA_INSTANCE if needed.
If present, panel/ must contain manifest.json, questions.jsonl and gold.json.
Only visible .py/.sh files in src/ and scripts/, and pyproject.toml, are uploaded.
By default, start collects the pinned 3 × 96 questions offline with one worker,
then writes paired-response evaluation (sim/) and calibration-report.json.
--probe-only only validates the gate and specialist servers. The separate
scripts/live-zenith.sh check requests two A100s for simultaneous cold tiers;
its argument is the private artifacts directory from a completed collection.
For a custom workload, ENTRY runs under Bash from the private staged checkout
and gets these paths:
  ROUTING_GATE_WEIGHTS, ROUTING_SPECIALIST_WEIGHTS, ROUTING_SOURCE_DIR, ROUTING_RUN_DIR
A scripts/stage1-*.sh or scripts/stage2-*.sh entry instead uses
/personal_fast_storage/routing-stage1 (ROUTING_STAGE1_ROOT) with the same
code-only upload. It does not require staged data or models; pass verified
alternate model paths via ARGS. Stages 1 and 2 use one GPU except
scripts/stage1-live.sh, which uses two. They deploy only the committed HEAD,
which must match origin/main; commit and push first.
Write all output below ROUTING_RUN_DIR; stdout/stderr are saved there. Do not
include credentials in ARGS, source or logs. Dry run does not contact Zenith
or create local/remote state.

Local receipts, diagnostics and results: ${XDG_STATE_HOME:-$HOME/.local/state}/routing/zenith/RUN_ID/
Timeouts (seconds): ROUTING_ZENITH_OPERATION_TIMEOUT (5400), ROUTING_ZENITH_WAIT_TIMEOUT (43200),
ROUTING_ZENITH_JOB_TIMEOUT (21600, in-container runtime, excluding queue time).
For runtime limits over 30 seconds, allow cleanup with SIGTERM 30 seconds before the cap.
ROUTING_ZENITH_RETRY_ADMISSION=1 allows up to two 15-second retries for a
retryable standard_work_pending denial, only before the first jobs POST.
On timeout, interrupt or copy failure, use resume with the printed RUN_ID.
After an ambiguous POST, resume looks up the original key, without creating a
new job. Use --retry-submit only after confirming that no operation exists
for that key; it repeats admission and sends the same key and request.
Use fetch for partial results only after confirming the job has stopped.
EOF
}

die() { printf 'zenith-job: %s\n' "$*" >&2; exit 1; }
valid_id() { [[ $1 =~ ^[A-Za-z0-9_-]{1,128}$ ]]; }
private_dir() { [[ -d $1 && ! -L $1 && $(stat -c '%a:%u' -- "$1") == "700:$UID" ]]; }

if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit; fi
dry_run=0
if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi
mode=${1:-}
[[ -n $mode ]] || { usage >&2; exit 2; }
shift
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
api_root=/pt/api
zone=5
image_name=vllm:v0.22.0-cu129
op_timeout=${ROUTING_ZENITH_OPERATION_TIMEOUT:-5400}
wait_timeout=${ROUTING_ZENITH_WAIT_TIMEOUT:-43200}
job_timeout=${ROUTING_ZENITH_JOB_TIMEOUT:-21600}
for duration in "$op_timeout" "$wait_timeout" "$job_timeout"; do
    [[ $duration =~ ^[1-9][0-9]{0,5}$ ]] || die 'timeouts must be positive whole seconds (up to six digits)'
done
retry_submit=0
stage_name=stage0
gpus=1
case $mode in
    start)
        class=${ROUTING_ZENITH_CLASS:-low_priority}
        case $class in
            low_priority) ;;
            standard) printf 'Requesting standard execution; use only after a recorded low-priority denial.\n' >&2 ;;
            *) die 'ROUTING_ZENITH_CLASS must be low_priority or standard' ;;
        esac
        if (( $# == 0 )) || [[ $# == 1 && $1 == --probe-only ]]; then
            entry=stage0
            if (( $# )); then entry=probe-only; shift; fi
            [[ -f $repo/scripts/collect-job.sh && ! -L $repo/scripts/collect-job.sh ]] || die 'missing collection entrypoint'
            if [[ $entry == stage0 ]]; then
                for report in evaluate.py calibration_report.py; do
                    [[ -f $repo/scripts/$report && ! -L $repo/scripts/$report ]] || die "missing scripts/$report"
                done
            fi
        else
            [[ $# -ge 2 && $1 == -- ]] || die 'expected start [--probe-only] or start -- scripts/ENTRY.sh [ARGS ...]'
            entry=${2#./}
            shift 2
            [[ $entry =~ ^scripts/[A-Za-z0-9][A-Za-z0-9._-]*\.sh$ && $entry != scripts/zenith-entry.sh &&
                $entry != scripts/zenith-job.sh ]] || die 'entry must be a scripts/ENTRY.sh path'
            case $entry in
                scripts/stage1-*.sh) stage_name=stage1 ;;
                scripts/stage2-*.sh) stage_name=stage2 ;;
                *) [[ -f $repo/$entry && ! -L $repo/$entry && -r $repo/$entry ]] ||
                    die 'entry must be a readable regular script in this checkout' ;;
            esac
            case $entry in scripts/live-zenith.sh|scripts/stage1-live.sh) gpus=2 ;; esac
        fi
        if [[ $stage_name == stage0 ]]; then
            [[ -d $repo/src && ! -L $repo/src && -d $repo/scripts && ! -L $repo/scripts &&
                -f $repo/pyproject.toml && ! -L $repo/pyproject.toml &&
                -f $repo/scripts/zenith-entry.sh && ! -L $repo/scripts/zenith-entry.sh ]] || die 'missing local checkout inputs'
        fi
        ;;
    resume|fetch)
        (( ! dry_run )) || die '--dry-run is only supported with start'
        if [[ $mode == resume && ${1:-} == --retry-submit ]]; then retry_submit=1; shift; fi
        [[ $# == 1 && $1 =~ ^(stage[012])-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]{10}$ ]] || die 'expected a Stage 0, 1 or 2 RUN_ID'
        run_id=$1 stage_name=${BASH_REMATCH[1]}
        ;;
    *) usage >&2; exit 2 ;;
esac
remote_root=/personal_fast_storage/routing-stage0-20261209
if [[ $stage_name == stage[12] ]]; then remote_root=/personal_fast_storage/routing-stage1; fi
offering_name=A100-80GB-$gpus
if (( dry_run )); then
    printf 'Dry run: stage src/, scripts/ and pyproject.toml under %s/runs/<%s-ID>/checkout\n' "$remote_root" "$stage_name"
    if [[ $stage_name == stage[12] ]]; then printf 'Source: archive of HEAD matching origin/main (checked on start).\n'; fi
    printf 'Preflight and submit %s (%s GPU(s), %s, zone %s, one replica), then wait and copy private artifacts.\n' \
        "$offering_name" "$gpus" "$class" "$zone"
    printf 'Image: %s. Workload: %s (%s arguments, %ss runtime limit). No requests sent.\n' \
        "$image_name" "$entry" "$#" "$job_timeout"
    exit
fi
for tool in compute jq flock realpath timeout; do
    command -v "$tool" >/dev/null || die "required command not found: $tool"
done
state_root=${XDG_STATE_HOME:-$HOME/.local/state}/routing/zenith
state_path=$(realpath -m -- "$state_root")
[[ $state_path != "$repo" && $state_path != "$repo/"* ]] || die 'local state must be outside the checkout'
if [[ $mode == start ]]; then
    mkdir -p -- "$state_root"
    private_dir "$state_root" || die "local state root must be an owned directory with mode 0700: $state_root"
    state=$(mktemp -d -- "$state_root/$stage_name-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXXXX")
    run_id=${state##*/}
else
    state=$state_root/$run_id
    private_dir "$state_root" && private_dir "$state" || die "no private local run directory: $state"
fi
exec 9>"$state/.lock"
flock -n 9 || die "another process is using run $run_id"
key=routing-$run_id
remote_run=$remote_root/runs/$run_id
printf 'Run: %s\nLocal state: %s\nRemote run: %s\n' "$run_id" "$state" "$remote_run"

snapshot=
on_exit() {
    if [[ -n $snapshot ]]; then rm -rf -- "$snapshot"; fi
    if (( $1 != 0 )); then
        if [[ -f $state/request.json ]]; then
            printf 'Intent retained. Resume with: %q resume %q\n' "$repo/scripts/zenith-job.sh" "$run_id" >&2
        else
            printf 'Staging did not complete; no submission was attempted. Use start for a new run.\n' >&2
        fi
    fi
}
trap 'on_exit "$?"' EXIT

# Capture API results privately, even non-2xx responses (which may carry a receipt).
api_to() {
    local output=$1 rc=0
    shift
    "$@" >"$state/$output.tmp" 2>>"$state/api.stderr" || rc=$?
    mv -f -- "$state/$output.tmp" "$state/$output" || return
    return "$rc"
}
api() { compute zenith api "$@"; }
# The same entry validates GPFS on the development host and in the job image.
dev_entry() {
    compute zenith dev bash -s -- "$1" "$remote_root" "$remote_run" "${2:-}"
}

stage() {
    local offering image entrypoint source_root=$repo revision upstream
    local -a provenance=()
    if [[ $stage_name == stage[12] ]]; then
        revision=$(git --no-replace-objects -C "$repo" rev-parse --verify HEAD) &&
            upstream=$(git --no-replace-objects -C "$repo" rev-parse --verify refs/remotes/origin/main) &&
            [[ $revision == "$upstream" ]] || die "Stage ${stage_name#stage} requires HEAD to match origin/main; commit and push first"
        [[ $(git --no-replace-objects -C "$repo" cat-file -t "$revision:$entry" 2>/dev/null) == blob ]] ||
            die "Stage ${stage_name#stage} entry $entry is not in $revision; commit and push it first"
        snapshot=$(mktemp -d -- "$state/snapshot.XXXXXXXXXX")
        git --no-replace-objects -C "$repo" archive --format=tar "$revision" src scripts pyproject.toml |
            tar -xf - -C "$snapshot" || die "failed to archive committed source $revision"
        source_root=$snapshot
        [[ -f $source_root/$entry && ! -L $source_root/$entry && -r $source_root/$entry ]] ||
            die "Stage ${stage_name#stage} entry $entry must be a regular script included in the commit archive"
        # Do not launch with a committed wrapper predating the provenance contract.
        [[ -f $source_root/scripts/zenith-entry.sh && ! -L $source_root/scripts/zenith-entry.sh ]] &&
            grep -qF 'checkout/SOURCE_REVISION' "$source_root/scripts/zenith-entry.sh" ||
            die "Stage ${stage_name#stage} requires the provenance-aware zenith-entry.sh to be committed and pushed first"
        printf '%s\n' "$revision" >"$state/SOURCE_REVISION"
        install -m 600 -- "$state/SOURCE_REVISION" "$source_root/SOURCE_REVISION"
        provenance=("$source_root/SOURCE_REVISION")
    fi
    local -a watchdog=(timeout --signal=KILL "${job_timeout}s")
    if (( job_timeout > 30 )); then
        watchdog=(timeout --kill-after=30s "$((job_timeout - 30))s")
    fi
    api_to offerings.json api GET "$api_root/compute-offerings" </dev/null || die 'offering lookup failed; see api.stderr'
    offering=$(jq -er --arg name "$offering_name" '[.offerings[] | select(.name==$name) | .id]
        | select(length==1) | .[0] | strings' "$state/offerings.json") && valid_id "$offering" ||
        die "expected one offering named $offering_name"
    api_to images.json api GET "$api_root/compute-offerings/$offering/images?resource_zone=$zone&workload=JOB&q=$image_name" </dev/null ||
        die 'image lookup failed; see api.stderr'
    image=$(jq -er --arg name "$image_name" --arg zone "$zone" '
        [.images[] | select(.name==$name and .resource_zone==$zone)]
        | select(length==1) | .[0].image_id | strings | select(length>0)' "$state/images.json") ||
        die "expected one exact image named $image_name in zone $zone; see images.json"
    # Zenith's public submission API does not enforce a native job runtime limit.
    entrypoint=$(jq -nr --args '$ARGS.positional | select((@sh | length) <= 8192) | @sh' -- \
        "${watchdog[@]}" bash "$remote_run/checkout/scripts/zenith-entry.sh" "$remote_root" "$remote_run" "$entry" "$@")
    [[ -n $entrypoint ]] || die 'entrypoint exceeds the Zenith limit of 8192 characters'

    dev_entry --prepare "$entry" <"$source_root/scripts/zenith-entry.sh" >"$state/staging.log" 2>&1 ||
        die 'could not create private run on GPFS or find staged inputs; see staging.log'
    compute zenith dev copy -rpt --chmod=D700,F600 \
        --exclude='.*' --exclude='__pycache__/' --exclude='*.egg-info/' \
        --exclude='cache/' --exclude='caches/' --exclude='log/' --exclude='logs/' --exclude='docs/' --exclude='data/' \
        --include='*/' --include='*.py' --include='*.sh' --include='/pyproject.toml' --include='/SOURCE_REVISION' --exclude='*' \
        -- "$source_root/src" "$source_root/scripts" "$source_root/pyproject.toml" "${provenance[@]}" \
        "dev:$remote_run/checkout/" >>"$state/staging.log" 2>&1 || die 'checkout copy failed; see staging.log'
    if [[ -n $snapshot ]]; then rm -rf -- "$snapshot"; snapshot=; fi

    printf '%s\n' "$key" >"$state/idempotency-key"
    printf '%s\n' "$offering" >"$state/offering-id"
    jq -n --arg name "$run_id" --arg image "$image" --arg entrypoint "$entrypoint" --arg zone "$zone" --arg class "$class" \
        '{name:$name, image_id:$image, entrypoint:$entrypoint, resource_zone:$zone, execution_class:$class, replicas:1,
          envs:{HF_HUB_OFFLINE:"1", VLLM_ENABLE_CUDA_COMPATIBILITY:"1"}}' >"$state/request.json.tmp"
    mv -- "$state/request.json.tmp" "$state/request.json"
}

submit() {
    local offering rc=0 retries=0
    case ${ROUTING_ZENITH_RETRY_ADMISSION:-0} in
        0) ;;
        1) [[ -e $state/submit-attempted ]] || retries=2 ;;
        *) die 'ROUTING_ZENITH_RETRY_ADMISSION must be 0 or 1' ;;
    esac
    IFS= read -r offering <"$state/offering-id" && valid_id "$offering" || die 'invalid staged offering ID'
    jq '{workload_type:"job", execution_class, resource_zone, replicas}' "$state/request.json" >"$state/admission-request.json"
    until api_to admission.json api POST "$api_root/compute-offerings/$offering/admission" <"$state/admission-request.json" &&
        jq -e --arg zone "$zone" '.status=="allowed" and any(.routes[]; .status=="allowed" and .resource_zone==$zone)' \
            "$state/admission.json" >/dev/null; do
        (( retries > 0 )) && jq -e '.retryable==true and
            ((.status=="blocked" and .reason_code=="standard_work_pending") or .code=="standard_work_pending")' \
            "$state/admission.json" >/dev/null ||
            die 'admission did not allow a zone 5 route; see admission.json and api.stderr; no jobs POST on this attempt'
        retries=$((retries - 1))
        printf 'Admission deferred by standard_work_pending; retrying preview in 15 seconds.\n' >&2
        sleep 15
    done
    : >"$state/submit-attempted"
    ZENITH_IDEMPOTENCY_KEY=$key api_to receipt.json api POST "$api_root/compute-offerings/$offering/jobs" \
        <"$state/request.json" || rc=$?
    operation=$(jq -er '.operation_id | strings' "$state/receipt.json" 2>/dev/null) && valid_id "$operation" ||
        { printf 'zenith-job: no operation ID in the submit response (exit %s); see receipt.json and api.stderr\n' "$rc" >&2; (( rc != 0 )) || rc=1; exit "$rc"; }
}

resolve_job() {
    local deadline=$((SECONDS + op_timeout)) left status rc
    while (( (left = deadline - SECONDS) > 0 )); do
        rc=0
        api_to operation.json timeout "$left" compute zenith api GET "$api_root/operations/$operation" </dev/null || rc=$?
        # A single transport timeout is not the operation deadline. Keep polling the same ID.
        if (( rc != 124 )); then
            (( rc == 0 )) || die 'operation query failed; see operation.json and api.stderr'
            [[ $(jq -er '.operation.operation_id' "$state/operation.json") == "$operation" ]] || die 'operation ID did not match'
            status=$(jq -er '.operation.state' "$state/operation.json")
            if jq -e '.operation.finalization_state=="NEEDS_RECONCILIATION"' "$state/operation.json" >/dev/null; then
                die 'Zenith needs ledger reconciliation; do not submit again; see operation.json'
            fi
            case $status in
                SUCCEEDED)
                    job=$(jq -er '.operation.job_id | strings' "$state/operation.json") && valid_id "$job" ||
                        die 'successful operation has no valid provider job ID'
                    printf '%s\n' "$job" >"$state/job-id.tmp"
                    mv -- "$state/job-id.tmp" "$state/job-id"
                    return ;;
                FAILED|UNKNOWN) die "operation $operation is $status; see operation.json; do not submit again" ;;
                CLAIMED|RUNNING) ;;
                *) die 'unrecognized operation state; see operation.json' ;;
            esac
        fi
        left=$((deadline - SECONDS))
        if (( left > 0 )); then sleep "$((left < 5 ? left : 5))"; fi
    done
    printf 'zenith-job: operation %s is still unresolved after %ss\n' "$operation" "$op_timeout" >&2
    exit 124
}

fetch() {
    if [[ $stage_name == stage[12] ]]; then
        if [[ -f $state/SOURCE_REVISION ]]; then
            local revision
            IFS= read -r revision <"$state/SOURCE_REVISION" && [[ $revision =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]] ||
                die 'invalid saved source revision'
            git --no-replace-objects -C "$repo" show "$revision:scripts/zenith-entry.sh" |
                dev_entry --check-stage1-run >>"$state/fetch.log" 2>&1 || die 'GPFS run validation failed; see fetch.log'
        else
            dev_entry --check-stage1-run <"$repo/scripts/zenith-entry.sh" >>"$state/fetch.log" 2>&1 ||
                die 'GPFS run validation failed; see fetch.log'
        fi
    fi
    mkdir -p -- "$state/artifacts"
    private_dir "$state/artifacts" || die 'local artifacts directory must be owned and have mode 0700'
    compute zenith dev copy -rpt --chmod=D700,F600 -- "dev:$remote_run/artifacts/" "$state/artifacts/" \
        >>"$state/fetch.log" 2>&1 || die 'result copy failed; see fetch.log'
    printf 'Private artifacts: %s\n' "$state/artifacts"
}

if [[ $mode == start ]]; then stage "$@"; fi
[[ -s $state/request.json && $(<"$state/idempotency-key") == "$key" ]] || die 'missing or invalid staged intent'
if [[ $mode == fetch ]]; then fetch; exit; fi
if [[ ! -f $state/job-id ]]; then
    if [[ -f $state/operation-id ]]; then
        IFS= read -r operation <"$state/operation-id" && valid_id "$operation" || die 'invalid saved operation ID'
    else
        if [[ -f $state/receipt.json ]] && operation=$(jq -er '.operation_id | strings' "$state/receipt.json" 2>/dev/null) && valid_id "$operation"; then
            : # The receipt is sufficient to look up the operation.
        elif [[ -f $state/submit-attempted ]]; then
            if ZENITH_IDEMPOTENCY_KEY=$key api_to lookup.json api GET "$api_root/operations/by-key" </dev/null; then
                operation=$(jq -er '.operation.operation_id | strings' "$state/lookup.json") && valid_id "$operation" ||
                    die 'key lookup succeeded but returned no valid operation ID; see lookup.json; do not submit again'
            elif (( retry_submit )); then
                submit
            else
                die 'no operation ID recovered; see lookup.json and api.stderr; do not use a new key'
            fi
        else
            submit
        fi
        printf '%s\n' "$operation" >"$state/operation-id.tmp"
        mv -- "$state/operation-id.tmp" "$state/operation-id"
    fi
    printf 'Zenith operation: %s\n' "$operation"
    resolve_job
fi
IFS= read -r job <"$state/job-id" && valid_id "$job" || die 'invalid saved job ID'
printf 'Zenith job: %s\n' "$job"
if [[ ! -f $state/wait.ok ]]; then
    if compute wait zenith --id "$job" --timeout "$wait_timeout" >>"$state/wait.log" 2>&1; then
        : >"$state/wait.ok"
    else
        rc=$?
        printf 'zenith-job: wait did not confirm success (exit %s); see wait.log\n' "$rc" >&2
        exit "$rc"
    fi
fi
fetch
