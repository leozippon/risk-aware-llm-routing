#!/usr/bin/env bash
# Local Zenith low-priority GPU job submission, monitoring, cancellation, and GPFS management.
# Do not run this inside a training container.
set +x
set -euo pipefail
umask 077
unset ZENITH_API_TOKEN ZENITH_IDEMPOTENCY_KEY

usage() {
    cat <<'EOF'
Usage:
  zenith-job.sh [OPTIONS] start -- scripts/ENTRY.(py|sh) [ARGS ...]
  zenith-job.sh [OPTIONS] resume [--retry-submit] RUN_ID
  zenith-job.sh [OPTIONS] fetch RUN_ID
  zenith-job.sh [OPTIONS] cancel RUN_ID
  zenith-job.sh [OPTIONS] clean-orphans [--apply] [--runs-root GPFS_RUNS_PATH]
  zenith-job.sh [OPTIONS] zone5-check

Options (before subcommand):
  --dry-run                  Print planned Zenith request and GPFS paths without mutating state
  --gpus 1|2|4               A100-80GB GPU count (default: 1; auto-2 for run-routing.py --mode live)
  --image NAME               Zone 5 preset image (default: vllm:v0.22.0-cu129)
  --remote-root PATH         Personal GPFS study root (default: /personal_fast_storage/routing)
  --models-root PATH         Staged model weights root (default: /personal_fast_storage/routing-stage0-20261209/models)
  --panel-dir PATH           Staged benchmark panel (deadline runs default to REMOTE_ROOT/panel)
  --judge-dir PATH           Staged WASI judge dir (default: /personal_fast_storage/routing-stage1/judge-verified-v1)
  --mount-public-dataset     Attach read-only /public-dataset disk (bnp5k86ldnxyms6ognbdjvxm5)
  --quota-limit-gib N        Abort staging if /personal_fast_storage >= N GiB (default: 92, hard limit: 100)
  --require-pushed           Require git HEAD == origin/main and stage clean git archive
  --auto-start-sync          If no zone-5 dev instance is running, try starting CPU sync box ft9swp9ac7m2alpe6tnuzkir2
  --allow-cpu-workload       Allow submitting CPU-only scripts/flags onto GPU offerings (discouraged)

Environment variables:
  ZGCA_INSTANCE                      Pin a specific RUNNING zone-5 (volcengine) dev instance for GPFS staging/fetching
  ROUTING_ZENITH_CLASS               low_priority (default; required for personal student accounts) or standard
  ROUTING_ZENITH_OPERATION_TIMEOUT   Seconds to wait for job creation operation (default: 5400)
  ROUTING_ZENITH_WAIT_TIMEOUT        Seconds for compute wait zenith (default: 43200)
  ROUTING_ZENITH_JOB_TIMEOUT         In-container runtime cap in seconds (default: 21600)

Notes:
  - Enforces zone-5 (volcengine) dev instance verification before any `compute zenith dev` call, preventing accidental
    connections to zone-10 Baidu instances.
  - Runs preflight admission BEFORE staging files to GPFS so refused submissions create zero orphan directories.
  - Omits project_id and mount_personal/mount_public on /jobs (Zenith configures default personal mounts; never writes to /public_fast_storage).
  - Retries transient admission (standard_work_pending, evaluate_candidate_routes) and 502/503 submission errors.
  - Backs off operation polling to 30-60s while QUEUED and auto-fetches partial artifacts if preempted (STOPPED).
EOF
}

die() { printf 'zenith-job: %s\n' "$*" >&2; exit 1; }
valid_id() { [[ $1 =~ ^[A-Za-z0-9_-]{1,128}$ ]]; }
private_dir() { [[ -d $1 && ! -L $1 && $(stat -c '%a:%u' -- "$1") == "700:$UID" ]]; }

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
api_root=/pt/api
zone=5
public_dataset_disk_id=bnp5k86ldnxyms6ognbdjvxm5
preferred_sync_cpu_id=ft9swp9ac7m2alpe6tnuzkir2

dry_run=0
gpus=
image_name=vllm:v0.22.0-cu129
remote_root=/personal_fast_storage/routing
models_root=/personal_fast_storage/routing-stage0-20261209/models
panel_dir=
judge_dir=/personal_fast_storage/routing-stage1/judge-verified-v1
mount_public_dataset=0
quota_limit_gib=92
require_pushed=0
auto_start_sync=0
allow_cpu_workload=0

while (( $# > 0 )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --dry-run) dry_run=1; shift ;;
        --gpus) gpus=${2:?missing value for --gpus}; shift 2 ;;
        --image) image_name=${2:?missing value for --image}; shift 2 ;;
        --remote-root) remote_root=${2:?missing value for --remote-root}; shift 2 ;;
        --models-root) models_root=${2:?missing value for --models-root}; shift 2 ;;
        --panel-dir) panel_dir=${2:?missing value for --panel-dir}; shift 2 ;;
        --judge-dir) judge_dir=${2:?missing value for --judge-dir}; shift 2 ;;
        --mount-public-dataset) mount_public_dataset=1; shift ;;
        --quota-limit-gib) quota_limit_gib=${2:?missing value for --quota-limit-gib}; shift 2 ;;
        --require-pushed) require_pushed=1; shift ;;
        --auto-start-sync) auto_start_sync=1; shift ;;
        --allow-cpu-workload) allow_cpu_workload=1; shift ;;
        --) break ;;
        -*) die "unknown option: $1" ;;
        *) break ;;
    esac
done

mode=${1:-}
[[ -n $mode ]] || { usage >&2; exit 2; }
shift

op_timeout=${ROUTING_ZENITH_OPERATION_TIMEOUT:-5400}
wait_timeout=${ROUTING_ZENITH_WAIT_TIMEOUT:-43200}
job_timeout=${ROUTING_ZENITH_JOB_TIMEOUT:-21600}
for duration in "$op_timeout" "$wait_timeout" "$job_timeout"; do
    [[ $duration =~ ^[1-9][0-9]{0,5}$ ]] || die 'timeouts must be positive whole seconds (up to six digits)'
done
[[ $quota_limit_gib =~ ^[1-9][0-9]{0,2}$ && $quota_limit_gib -le 99 ]] ||
    die '--quota-limit-gib must be between 1 and 99 (hard GPFS quota is 100 GiB)'

class=${ROUTING_ZENITH_CLASS:-low_priority}
case $class in
    low_priority) ;;
    standard) printf 'zenith-job: WARNING: standard execution is rejected for personal student accounts on Zenith.\n' >&2 ;;
    *) die 'ROUTING_ZENITH_CLASS must be low_priority or standard' ;;
esac

retry_submit=0
clean_apply=0
clean_runs_root="$remote_root/runs"
entry=
run_tag=routing

case $mode in
    start)
        [[ $# -ge 2 && $1 == -- ]] || die 'expected: start -- scripts/ENTRY.(py|sh) [ARGS ...]'
        entry=${2#./}
        shift 2
        [[ $entry =~ ^scripts/[A-Za-z0-9][A-Za-z0-9._-]*\.(py|sh)$ &&
            $entry != scripts/zenith-entry.sh && $entry != scripts/zenith-job.sh ]] ||
            die 'entry must be a scripts/ENTRY.py or scripts/ENTRY.sh path'
        [[ -f $repo/$entry && ! -L $repo/$entry && -r $repo/$entry ]] ||
            die "entry not found or not readable: $entry"
        # Prevent accidental GPU waste on CPU-only workloads.
        if (( ! allow_cpu_workload )); then
            case $entry in
                scripts/setup-judge.py|scripts/build-benchmark.py|scripts/compute-phase-map.py)
                    die "$entry is CPU-only; run it locally (or pass --allow-cpu-workload to override)" ;;
            esac
            prev_arg=
            for a in "$@"; do
                if [[ $a == --grade-only || $a == --verify-only ]]; then
                    die "$entry $a is CPU-only; run it locally to avoid burning A100 card-hours"
                fi
                if [[ $entry == scripts/run-routing.py && ( $a == --mode=sim || ( $prev_arg == --mode && $a == sim ) ) ]]; then
                    die 'run-routing.py --mode sim is CPU-only; run it locally'
                fi
                prev_arg=$a
            done
        fi
        if [[ $entry == scripts/run-deadlines.py ]]; then
            panel_dir=${panel_dir:-$remote_root/panel}
        else
            panel_dir=${panel_dir:-/personal_fast_storage/routing-stage1/stage2-panel}
        fi
        # Auto-select 2 GPUs for live two-tier serving unless explicitly overridden.
        if [[ -z $gpus ]]; then
            gpus=1
            prev_arg=
            for a in "$@"; do
                if [[ $entry == scripts/run-routing.py && ( $a == --mode=live || ( $prev_arg == --mode && $a == live ) ) ]]; then
                    gpus=2
                    break
                fi
                prev_arg=$a
            done
        fi
        [[ $gpus =~ ^(1|2|4)$ ]] || die '--gpus must be 1, 2, or 4'
        base_name=${entry#scripts/}
        base_name=${base_name%.*}
        run_tag=$(printf '%s' "$base_name" | tr '[:upper:]_' '[:lower:]-' | sed 's/[^a-z0-9-]//g' | cut -c1-20)
        [[ -n $run_tag ]] || run_tag=routing
        ;;
    resume)
        (( ! dry_run )) || die '--dry-run is only supported with start'
        if [[ ${1:-} == --retry-submit ]]; then retry_submit=1; shift; fi
        [[ $# == 1 && $1 =~ ^[a-z0-9][a-z0-9-]*-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]{8,12}$ ]] ||
            die 'expected a valid RUN_ID'
        run_id=$1
        ;;
    fetch|cancel)
        (( ! dry_run )) || die '--dry-run is only supported with start'
        [[ $# == 1 && $1 =~ ^[a-z0-9][a-z0-9-]*-[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]{8,12}$ ]] ||
            die 'expected a valid RUN_ID'
        run_id=$1
        ;;
    clean-orphans)
        while (( $# > 0 )); do
            case $1 in
                --apply) clean_apply=1; shift ;;
                --runs-root) clean_runs_root=${2:?missing value for --runs-root}; shift 2 ;;
                *) die "unknown clean-orphans option: $1" ;;
            esac
        done
        ;;
    zone5-check)
        [[ $# == 0 ]] || die 'zone5-check takes no arguments'
        ;;
    *) usage >&2; exit 2 ;;
esac

offering_name="A100-80GB-${gpus:-1}"

if (( dry_run )); then
    printf 'Dry run (no API calls, no GPFS writes):\n'
    printf '  Offering:       %s (zone %s, execution_class=%s, replicas=1)\n' "$offering_name" "$zone" "$class"
    printf '  Image:          %s\n' "$image_name"
    printf '  Storage:        mount_personal=true, mount_public=false, public_dataset=%s\n' \
        "$( (( mount_public_dataset )) && echo "$public_dataset_disk_id" || echo none )"
    printf '  Remote root:    %s/runs/<%s-TIMESTAMP-ID>/\n' "$remote_root" "$run_tag"
    printf '  Staged assets:  models=%s | panel=%s | judge=%s\n' "$models_root" "$panel_dir" "$judge_dir"
    printf '  Workload:       %s (%d args, %ss job cap, require_pushed=%d)\n' "$entry" "$#" "$job_timeout" "$require_pushed"
    exit 0
fi

for tool in compute jq flock realpath timeout python3; do
    command -v "$tool" >/dev/null || die "required command not found: $tool"
done

api() { compute zenith api "$@"; }

# Verify that ZGCA_INSTANCE (or the sole RUNNING zone-5 instance) is a zone-5 volcengine box.
# Never silently route `compute zenith dev` to a zone-10 Baidu instance.
resolve_zone5_instance() {
    local json inst_id
    json=$(api GET "$api_root/ai/instances" </dev/null) || die 'failed to list Zenith dev instances'
    inst_id=$(python3 - "$json" "${ZGCA_INSTANCE:-}" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
want = sys.argv[2].strip()
rows = data.get("instances", [])
z5 = [r for r in rows if r.get("vendor") == "volcengine"]
if want:
    match = [r for r in rows if r.get("id") == want]
    if not match:
        sys.exit(f"ERROR: ZGCA_INSTANCE={want} not found")
    r = match[0]
    if r.get("vendor") != "volcengine":
        sys.exit(f"ERROR: ZGCA_INSTANCE={want} ({r.get('name')}) is vendor={r.get('vendor')}, not zone-5 volcengine")
    if r.get("unified_status") != "RUNNING":
        sys.exit(f"STOPPED:{want}")
    print(want)
    sys.exit(0)
running_z5 = [r for r in z5 if r.get("unified_status") == "RUNNING"]
if len(running_z5) == 1:
    print(running_z5[0]["id"])
    sys.exit(0)
if len(running_z5) > 1:
    # Prefer CPU sync box over GPU dev box if multiple zone-5 boxes are running.
    cpus = [r for r in running_z5 if not r.get("gpu_count")]
    if len(cpus) == 1:
        print(cpus[0]["id"])
        sys.exit(0)
    ids = ", ".join(f"{r['id']}({r.get('name')})" for r in running_z5)
    sys.exit(f"ERROR: multiple RUNNING zone-5 instances ({ids}); set ZGCA_INSTANCE explicitly")
print("NONE_RUNNING")
for r in z5:
    spec = f"{r.get('gpu_type') or 'CPU'}x{r.get('gpu_count') or r.get('vcpu')}"
    print(f"  zone5: {r['id']}  {r.get('unified_status')}  {spec}  zone={r.get('zone_id')}  {r.get('name')}", file=sys.stderr)
PY
    ) || die "$inst_id"

    if [[ $inst_id == NONE_RUNNING || $inst_id == STOPPED:* ]]; then
        local target_id=${inst_id#STOPPED:}
        if [[ $inst_id == NONE_RUNNING ]]; then
            target_id=$preferred_sync_cpu_id
        fi
        if (( auto_start_sync )); then
            printf 'zenith-job: starting zone-5 sync instance %s ...\n' "$target_id" >&2
            if ZGCA_INSTANCE="$target_id" compute zenith instance start >&2; then
                export ZGCA_INSTANCE="$target_id"
                return 0
            fi
            die "failed to auto-start $target_id (if CPU queue in cn-beijing-a has 0 vCPU, briefly start a zone-5 A100 box or create a new C3A CPU box and re-run with ZGCA_INSTANCE=<id>)"
        fi
        die "no RUNNING zone-5 (volcengine) dev instance available. Start one explicitly, e.g.:\n  ZGCA_INSTANCE=$target_id compute zenith instance start\n  (or pass --auto-start-sync; never target zone-10 Baidu instances)"
    fi
    export ZGCA_INSTANCE="$inst_id"
}

dev_entry() {
    compute zenith dev bash -s -- "$@" <"$repo/scripts/zenith-entry.sh"
}

if [[ $mode == zone5-check ]]; then
    compute zenith instance hours || true
    printf '\n=== Zone-5 (volcengine) dev instances ===\n'
    api GET "$api_root/ai/instances" </dev/null | jq -r '
        .instances[] | select(.vendor == "volcengine") |
        (if (.gpu_count // 0) > 0 then "\(.gpu_type)x\(.gpu_count)" else "CPUx\(.vcpu // 0)" end) as $spec |
        "\(.id)  \(.unified_status)  \($spec)  zone=\(.zone_id // "-")  \(.name)"'
    if z5_id=$(resolve_zone5_instance >/dev/null 2>&1 && printf '%s' "$ZGCA_INSTANCE"); then
        export ZGCA_INSTANCE="$z5_id"
        printf '\n=== GPFS quota check via %s ===\n' "$ZGCA_INSTANCE"
        dev_entry --check-quota "$quota_limit_gib"
    else
        printf '\n(No zone-5 dev instance is RUNNING; start one with ZGCA_INSTANCE=<id> compute zenith instance start to inspect live GPFS usage.)\n'
    fi
    exit 0
fi

if [[ $mode == clean-orphans ]]; then
    resolve_zone5_instance
    printf 'Using zone-5 instance %s to %s orphans under %s\n' \
        "$ZGCA_INSTANCE" "$( (( clean_apply )) && echo remove || echo list )" "$clean_runs_root"
    dev_entry --clean-orphans "$clean_runs_root" "$clean_apply"
    exit 0
fi

state_root=${XDG_STATE_HOME:-$HOME/.local/state}/routing/zenith
state_path=$(realpath -m -- "$state_root")
[[ $state_path != "$repo" && $state_path != "$repo/"* ]] || die 'local state must be outside the checkout'

if [[ $mode == start ]]; then
    mkdir -p -- "$state_root"
    private_dir "$state_root" || die "local state root must be owned with mode 0700: $state_root"
    state=$(mktemp -d -- "$state_root/$run_tag-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXXXX")
    run_id=${state##*/}
else
    state=$state_root/$run_id
    private_dir "$state_root" && private_dir "$state" || die "no private local run directory: $state"
    if [[ -f $state/remote-root ]]; then
        IFS= read -r remote_root <"$state/remote-root"
    fi
fi

exec 9>"$state/.lock"
flock -n 9 || die "another process is using run $run_id"
remote_run="$remote_root/runs/$run_id"
printf 'Run: %s\nLocal state: %s\nRemote run: %s\n' "$run_id" "$state" "$remote_run"

snapshot=
on_exit() {
    local code=$1
    if [[ -n $snapshot ]]; then rm -rf -- "$snapshot"; fi
    if (( code != 0 )) && [[ $mode == start || $mode == resume ]]; then
        if [[ -f $state/request.json ]]; then
            printf 'Intent retained. Resume with: %q resume %q\n' "$repo/scripts/zenith-job.sh" "$run_id" >&2
        else
            printf 'Preflight/staging did not submit any job. Fix the issue and run start again.\n' >&2
        fi
    fi
}
trap 'on_exit "$?"' EXIT

api_to() {
    local output=$1 rc=0
    shift
    "$@" >"$state/$output.tmp" 2>>"$state/api.stderr" || rc=$?
    mv -f -- "$state/$output.tmp" "$state/$output" || return
    return "$rc"
}

check_admission() {
    local offering=$1 attempt=0 delay
    local -a delays=(15 30 45 60)
    jq -n --arg zone "$zone" --arg class "$class" \
        '{workload_type:"job", execution_class:$class, resource_zone:$zone, replicas:1}' >"$state/admission-request.json"
    while true; do
        if api_to admission.json api POST "$api_root/compute-offerings/$offering/admission" <"$state/admission-request.json" &&
            jq -e --arg zone "$zone" '.status=="allowed" and any(.routes[]; .status=="allowed" and .resource_zone==$zone)' \
                "$state/admission.json" >/dev/null; then
            return 0
        fi
        if (( attempt < ${#delays[@]} )) &&
            jq -e '.retryable==true and (
                (.status=="blocked" and (.reason_code=="standard_work_pending" or .reason_code=="evaluate_candidate_routes")) or
                .code=="standard_work_pending" or .code=="queue_snapshot_unavailable"
            )' "$state/admission.json" >/dev/null 2>&1; then
            delay=${delays[$attempt]}
            attempt=$((attempt + 1))
            printf 'zenith-job: admission deferred (retry %d/%d in %ds); see admission.json\n' "$attempt" "${#delays[@]}" "$delay" >&2
            sleep "$delay"
            continue
        fi
        die "admission did not allow a zone $zone $class route; see $state/admission.json and api.stderr (no GPFS dir created)"
    done
}

prepare_and_stage() {
    local offering image entrypoint source_root=$repo revision upstream dirty=""
    local -a watchdog

    # 1. Resolve offering & image BEFORE touching GPFS.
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

    # 2. Run preflight admission BEFORE creating any remote GPFS directories!
    check_admission "$offering"

    # 3. Verify zone-5 dev instance & GPFS quota BEFORE staging.
    resolve_zone5_instance
    dev_entry --check-quota "$quota_limit_gib" >"$state/quota.log" 2>&1 ||
        die "GPFS quota/mount check failed; see $state/quota.log"

    # 4. Prepare source revision & optional clean archive.
    revision=$(git --no-replace-objects -C "$repo" rev-parse --verify HEAD 2>/dev/null || echo "unknown")
    if (( require_pushed )); then
        upstream=$(git --no-replace-objects -C "$repo" rev-parse --verify refs/remotes/origin/main) &&
            [[ $revision == "$upstream" ]] || die '--require-pushed: HEAD must match origin/main; commit and push first'
        snapshot=$(mktemp -d -- "$state/snapshot.XXXXXXXXXX")
        git --no-replace-objects -C "$repo" archive --format=tar "$revision" src scripts pyproject.toml |
            tar -xf - -C "$snapshot" || die "failed to archive committed source $revision"
        source_root=$snapshot
    else
        if [[ -n $(git -C "$repo" status --porcelain -- src scripts pyproject.toml 2>/dev/null) ]]; then
            dirty="-dirty"
        fi
    fi
    printf '%s%s\n' "$revision" "$dirty" >"$state/SOURCE_REVISION"

    # 5. Build watchdog-wrapped entrypoint.
    if (( job_timeout > 30 )); then
        watchdog=(timeout --kill-after=30s "$((job_timeout - 30))s")
    else
        watchdog=(timeout --signal=KILL "${job_timeout}s")
    fi
    entrypoint=$(jq -nr --args '$ARGS.positional | select((@sh | length) <= 8192) | @sh' -- \
        "${watchdog[@]}" bash "$remote_run/checkout/scripts/zenith-entry.sh" "$remote_root" "$remote_run" "$entry" "$@")
    [[ -n $entrypoint ]] || die 'entrypoint exceeds Zenith 8192-char limit'

    # 6. Create remote run dir and upload code-only checkout.
    local -a assets=("$models_root")
    if [[ $entry == scripts/run-deadlines.py ]]; then
        assets+=("$panel_dir/manifest.json" "$panel_dir/heldout/questions.jsonl" "$panel_dir/heldout/labels.json" "$judge_dir")
    fi
    dev_entry --prepare "$remote_root" "$remote_run" "$entry" "${assets[@]}" >"$state/staging.log" 2>&1 ||
        die "could not prepare GPFS run dir; see $state/staging.log"
    compute zenith dev copy -rpt --chmod=D700,F600 \
        --exclude='.*' --exclude='__pycache__/' --exclude='*.egg-info/' \
        --exclude='cache/' --exclude='caches/' --exclude='log/' --exclude='logs/' --exclude='docs/' --exclude='data/' \
        --include='*/' --include='*.py' --include='*.sh' --include='/pyproject.toml' --exclude='*' \
        -- "$source_root/src" "$source_root/scripts" "$source_root/pyproject.toml" \
        "dev:$remote_run/checkout/" >>"$state/staging.log" 2>&1 || die "checkout copy failed; see $state/staging.log"
    compute zenith dev put "$remote_run/checkout/SOURCE_REVISION" <"$state/SOURCE_REVISION" \
        >>"$state/staging.log" 2>&1 || die "SOURCE_REVISION upload failed; see $state/staging.log"
    if [[ -n $snapshot ]]; then rm -rf -- "$snapshot"; snapshot=; fi

    printf '%s\n' "$remote_root" >"$state/remote-root"
    printf '%s\n' "$offering" >"$state/offering-id"
    printf 'routing-%s\n' "$run_id" >"$state/idempotency-key"

    local mount_disks='[]'
    if (( mount_public_dataset )); then
        mount_disks=$(jq -n --arg d "$public_dataset_disk_id" '[$d]')
    fi
    jq -n \
        --arg name "$run_id" \
        --arg image "$image" \
        --arg entrypoint "$entrypoint" \
        --arg zone "$zone" \
        --arg class "$class" \
        --arg models_root "$models_root" \
        --arg panel_dir "$panel_dir" \
        --arg judge_dir "$judge_dir" \
        --argjson mount_disks "$mount_disks" \
        '{
            name: $name,
            image_id: $image,
            entrypoint: $entrypoint,
            resource_zone: $zone,
            execution_class: $class,
            replicas: 1,
            envs: {
                HF_HUB_OFFLINE: "1",
                TRANSFORMERS_OFFLINE: "1",
                VLLM_ENABLE_CUDA_COMPATIBILITY: "1",
                ROUTING_MODELS_ROOT: $models_root,
                ROUTING_PANEL_DIR: $panel_dir,
                ROUTING_JUDGE_DIR: $judge_dir
            }
        } + (if ($mount_disks | length) > 0 then {mount_disk_ids: $mount_disks} else {} end)' \
        >"$state/request.json.tmp"
    mv -- "$state/request.json.tmp" "$state/request.json"
}

submit_once() {
    local offering key rc=0
    IFS= read -r offering <"$state/offering-id" && valid_id "$offering" || die 'invalid staged offering ID'
    IFS= read -r key <"$state/idempotency-key" && [[ -n $key ]] || die 'invalid staged idempotency key'
    : >"$state/submit-attempted"
    ZENITH_IDEMPOTENCY_KEY=$key api_to receipt.json api POST "$api_root/compute-offerings/$offering/jobs" \
        <"$state/request.json" || rc=$?
    operation=$(jq -er '.operation_id | strings' "$state/receipt.json" 2>/dev/null) && valid_id "$operation" || {
        printf 'zenith-job: no operation ID in submit response (exit %s); see %s/receipt.json\n' "$rc" "$state" >&2
        (( rc != 0 )) || rc=1
        return "$rc"
    }
    printf '%s\n' "$operation" >"$state/operation-id.tmp"
    mv -- "$state/operation-id.tmp" "$state/operation-id"
}

# Resolve operation -> job_id with adaptive backoff (5s initially, 30s-60s once QUEUED).
# Returns 0 on SUCCEEDED (sets $job), 10 on retryable terminal FAILED (502 STORAGE_INTENT / 503 queue_snapshot_unavailable).
resolve_job() {
    local deadline=$((SECONDS + op_timeout)) started=$SECONDS left status rc sub_state sleep_s http_status err_code
    while (( (left = deadline - SECONDS) > 0 )); do
        rc=0
        api_to operation.json timeout "$left" compute zenith api GET "$api_root/operations/$operation" </dev/null || rc=$?
        if (( rc != 124 )); then
            if (( rc != 0 )); then
                printf 'zenith-job: operation query returned exit %s; retrying after 15s\n' "$rc" >&2
                sleep "$((left < 15 ? left : 15))"
                continue
            fi
            [[ $(jq -er '.operation.operation_id' "$state/operation.json") == "$operation" ]] || die 'operation ID mismatch'
            status=$(jq -er '.operation.state' "$state/operation.json")
            if jq -e '.operation.finalization_state=="NEEDS_RECONCILIATION"' "$state/operation.json" >/dev/null; then
                die 'Zenith reports NEEDS_RECONCILIATION; do NOT generate a new key; see operation.json'
            fi
            case $status in
                SUCCEEDED)
                    job=$(jq -er '.operation.job_id | strings' "$state/operation.json") && valid_id "$job" ||
                        die 'successful operation has no valid provider job ID'
                    printf '%s\n' "$job" >"$state/job-id.tmp"
                    mv -- "$state/job-id.tmp" "$state/job-id"
                    return 0
                    ;;
                FAILED)
                    http_status=$(jq -r '.operation.http_status // 0' "$state/operation.json")
                    err_code=$(jq -r '.operation.code // ""' "$state/operation.json")
                    if [[ $http_status == 502 || $http_status == 503 || $err_code == queue_snapshot_unavailable ]]; then
                        return 10
                    fi
                    die "operation $operation FAILED (http=$http_status code=$err_code); see $state/operation.json"
                    ;;
                UNKNOWN)
                    die "operation $operation is UNKNOWN; see $state/operation.json; do not submit again"
                    ;;
                CLAIMED|RUNNING) ;;
                *) die "unrecognized operation state ($status); see $state/operation.json" ;;
            esac
        fi
        sub_state=$(jq -r '.operation.submission_state // ""' "$state/operation.json" 2>/dev/null || true)
        if [[ $sub_state == QUEUED ]]; then
            sleep_s=60
        elif (( SECONDS - started > 60 )); then
            sleep_s=30
        else
            sleep_s=5
        fi
        left=$((deadline - SECONDS))
        if (( left > 0 )); then sleep "$((left < sleep_s ? left : sleep_s))"; fi
    done
    printf 'zenith-job: operation %s still unresolved after %ss\n' "$operation" "$op_timeout" >&2
    exit 124
}

fetch_artifacts() {
    resolve_zone5_instance
    dev_entry --check-run "$remote_root" "$remote_run" "fetch" >>"$state/fetch.log" 2>&1 ||
        die "GPFS run validation failed; see $state/fetch.log"
    mkdir -p -- "$state/artifacts"
    private_dir "$state/artifacts" || die 'local artifacts dir must be owned with mode 0700'
    compute zenith dev copy -rpt --chmod=D700,F600 -- "dev:$remote_run/artifacts/" "$state/artifacts/" \
        >>"$state/fetch.log" 2>&1 || die "result copy failed; see $state/fetch.log"
    printf 'Private artifacts: %s\n' "$state/artifacts"
}

cancel_job() {
    local ckey="cancel-${run_id}-$(date -u +%Y%m%dT%H%M%SZ)"
    if [[ -f $state/job-id ]]; then
        local jid
        IFS= read -r jid <"$state/job-id" && valid_id "$jid" || die 'invalid saved job-id'
        printf 'Cancelling Zenith job %s (key=%s)...\n' "$jid" "$ckey"
        ZENITH_IDEMPOTENCY_KEY=$ckey api_to cancel.json api POST "$api_root/ai/jobs/by-id/$jid/cancel" <<<'{}' ||
            die "cancel request failed; see $state/cancel.json and api.stderr"
        cat "$state/cancel.json"
        printf '\n'
    elif [[ -f $state/operation-id ]]; then
        local oid
        IFS= read -r oid <"$state/operation-id" && valid_id "$oid" || die 'invalid saved operation-id'
        printf 'Cancelling pending Zenith operation %s (key=%s)...\n' "$oid" "$ckey"
        ZENITH_IDEMPOTENCY_KEY=$ckey api_to cancel.json api POST "$api_root/operations/$oid/cancel-job" <<<'{}' ||
            die "cancel-job request failed; see $state/cancel.json and api.stderr"
        cat "$state/cancel.json"
        printf '\n'
    else
        die "no job-id or operation-id recorded in $state"
    fi
}

if [[ $mode == cancel ]]; then
    cancel_job
    exit 0
fi

if [[ $mode == start ]]; then
    prepare_and_stage "$@"
fi

[[ -s $state/request.json && -s $state/idempotency-key ]] || die 'missing or invalid staged intent'

if [[ $mode == fetch ]]; then
    fetch_artifacts
    exit 0
fi

# Submit & resolve with bounded retries for terminal 502/503 submission errors.
if [[ ! -f $state/job-id ]]; then
    submit_try=1
    max_submit_tries=3
    while true; do
        if [[ -f $state/operation-id ]]; then
            IFS= read -r operation <"$state/operation-id" && valid_id "$operation" || die 'invalid saved operation-id'
        elif [[ -f $state/receipt.json ]] &&
            operation=$(jq -er '.operation_id | strings' "$state/receipt.json" 2>/dev/null) && valid_id "$operation"; then
            printf '%s\n' "$operation" >"$state/operation-id"
        elif [[ -f $state/submit-attempted ]]; then
            IFS= read -r key <"$state/idempotency-key"
            if ZENITH_IDEMPOTENCY_KEY=$key api_to lookup.json api GET "$api_root/operations/by-key" </dev/null; then
                operation=$(jq -er '.operation.operation_id | strings' "$state/lookup.json") && valid_id "$operation" ||
                    die 'key lookup returned no valid operation ID; see lookup.json; do not submit again'
                printf '%s\n' "$operation" >"$state/operation-id"
            elif (( retry_submit )); then
                submit_once
            else
                die 'no operation ID recovered via by-key; see lookup.json (pass resume --retry-submit only after confirming no op exists)'
            fi
        else
            submit_once
        fi
        printf 'Zenith operation: %s\n' "$operation"
        rc=0
        resolve_job || rc=$?
        if (( rc == 0 )); then
            break
        elif (( rc == 10 && submit_try < max_submit_tries )); then
            submit_try=$((submit_try + 1))
            printf 'zenith-job: transient terminal FAILED (502/503); rotating key for attempt %d/%d in 20s...\n' \
                "$submit_try" "$max_submit_tries" >&2
            sleep 20
            rm -f -- "$state/operation-id" "$state/receipt.json" "$state/submit-attempted"
            printf 'routing-%s-r%d\n' "$run_id" "$submit_try" >"$state/idempotency-key"
            continue
        else
            die "operation failed after $submit_try attempt(s); see $state/operation.json"
        fi
    done
fi

IFS= read -r job <"$state/job-id" && valid_id "$job" || die 'invalid saved job-id'
printf 'Zenith job: %s\n' "$job"

if [[ ! -f $state/wait.ok ]]; then
    if compute wait zenith --id "$job" --interval 60 --timeout "$wait_timeout" >>"$state/wait.log" 2>&1; then
        : >"$state/wait.ok"
    else
        rc=$?
        printf 'zenith-job: wait ended with exit %s (likely preempted/STOPPED or FAILED); see %s/wait.log\n' "$rc" "$state" >&2
        if [[ $rc -eq 1 ]]; then
            printf 'zenith-job: attempting automatic partial artifact fetch for checkpoints...\n' >&2
            if ( fetch_artifacts ); then
                printf 'zenith-job: partial checkpoints fetched to %s/artifacts\n' "$state" >&2
            else
                printf 'zenith-job: partial fetch skipped/failed; run "%q fetch %q" once a zone-5 dev box is running.\n' \
                    "$repo/scripts/zenith-job.sh" "$run_id" >&2
            fi
        fi
        exit "$rc"
    fi
fi

fetch_artifacts
