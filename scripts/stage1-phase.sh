#!/usr/bin/env bash
# Run one phase in a fresh, private Zenith job. Prior artifacts remain immutable.
set +x
set -euo pipefail
umask 077
die() { printf 'stage1-phase: %s\n' "$*" >&2; exit 1; }
if [[ ${1:-} == --judge-dir ]]; then
    export ROUTING_STAGE1_JUDGE_DIR=${2:?expected a private WASI runtime directory}
    shift 2
fi
if [[ $# -lt 2 || $# -gt 3 ]]; then
    printf '%s\n' 'usage: stage1-phase.sh [--judge-dir DIR] pilot|dev|test PHYSICS_JSON [PRIOR_PHASE_ARTIFACTS]' \
        'Set ROUTING_STAGE1_JUDGE_DIR to override the staged judge runtime.' >&2
    exit 2
fi
phase=$1 physics=$(realpath -e -- "$2") prior=${3:-}
out=${ROUTING_RUN_DIR:?} study=${ROUTING_STAGE1_ROOT:?}
case $phase:$# in pilot:2|dev:3|test:3) ;; *) echo 'pilot takes no prior; dev needs pilot and test needs frozen dev' >&2; exit 2 ;; esac
[[ $phase == pilot || -n $prior ]] || die 'prior phase directory is required'
judge=${ROUTING_STAGE1_JUDGE_DIR-"$study/judge"}
[[ -n $judge && -d $judge ]] || die 'a staged Stage 1 judge runtime is required'
judge=$(realpath -e -- "$judge")
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1
python=${PYTHON:-python3}
# Do not copy model files or infer the selected pair from a model name.
for tier in gate specialist; do
    if ! weight=$("$python" -c 'import json,sys
with open(sys.argv[1], "rb") as f: p=json.load(f)
w=p["tiers"][sys.argv[2]]["weights"]
if p.get("compatible") is not True or not isinstance(w,str) or not w.startswith("/") or "\n" in w or "\0" in w:
    sys.exit(1)
print(w)' "$physics" "$tier" 2>/dev/null); then
        die 'a compatible measured tier pair is required'
    fi
    [[ -d $weight ]] || die "missing measured $tier snapshot"
    if [[ $tier == gate ]]; then gate=$weight; else spec=$weight; fi
done
# Check the explicitly selected runtime before spending GPU time; scoring re-verifies it.
"$python" scripts/stage1-judge-setup.py --runtime-dir "$judge" --verify-only >/dev/null 2>&1 ||
    die 'Stage 1 judge runtime verification failed'
if [[ -n $prior ]]; then
    prior=$(realpath -e -- "$prior")
    [[ $prior == "$study"/runs/*/artifacts && $prior != "$out" ]] || die 'invalid prior phase directory'
    if [[ $phase == test ]]; then
        # Validate the entire dev-only freeze before collection can open held-out questions.
        "$python" scripts/stage1-evaluate.py verify "$out" --dev "$prior/dev.scored.jsonl" \
            --physics "$physics" --frozen-dir "$prior" >/dev/null 2>&1 || die 'development freeze verification failed'
    fi
    "$python" - "$phase" "$prior" "$out" <<'PY'
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import os
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory

from triage.stage1 import inference, panel

phase, prior, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])

def source(name):
    path = prior / name
    if path.is_symlink() or not path.is_file():
        raise ValueError
    return path

def digest(raw):
    return sha256(raw).hexdigest()

def encode(value):
    # SQLite stores the collector's canonical JSON (without a trailing newline).
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)

def reuse_pilot():
    score = json.loads(source('pilot.scoring.json').read_bytes())
    manifest_raw = source('pilot.manifest.json').read_bytes()
    response_raw = source('pilot.responses.jsonl').read_bytes()
    manifest = json.loads(manifest_raw)
    bindings = manifest['bindings']
    count = panel.PROBE_COUNT * len(panel.DOMAINS)
    response_hash = digest(response_raw)
    outputs = {name: digest(source(name).read_bytes()) for name in ('pilot.scored.jsonl', 'pilot.report.json')}
    inputs = score['inputs_sha256']
    if (type(score['schema']) is not int or score['schema'] != 1 or score['phase'] != 'pilot'
            or score['rows_by_split'] != {'calibration': count} or score['outputs_sha256'] != outputs
            or inputs['capture_manifest'] != digest(manifest_raw) or inputs['raw_responses'] != response_hash
            or manifest['phase'] != 'pilot' or manifest['scored'] is not False or manifest['rows'] != count
            or manifest['response_sha256'] != response_hash or bindings['settings'] != manifest['settings']
            or bindings['questions.calibration.sha256'] != manifest['question_sha256']['calibration']):
        raise ValueError
    rows = [json.loads(line) for line in response_raw.splitlines()]
    expected = {}
    for row in rows:
        arms = [('gate', 0, row['gate']), *(
            ('specialist', depth, row['specialist'][str(depth)]) for depth in inference.DEPTHS
        )]
        for tier, depth, result in arms:
            if result['capture_phase'] != 'pilot':
                raise ValueError
            expected[row['id'], tier, depth] = encode(result)
    if len(rows) != count or len(expected) != count * (1 + len(inference.DEPTHS)):
        raise ValueError

    # Verify the exact copy dev will use; never open the prior SQLite for writes.
    name = 'development.sqlite3'
    with TemporaryDirectory(dir=out) as temp:
        copy = Path(temp) / name
        shutil.copyfile(source(name), copy)
        with closing(sqlite3.connect(copy.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            actual_bindings = dict(db.execute('SELECT key, value FROM bindings'))
            actual = {(row_id, tier, depth): result for row_id, tier, depth, result in
                      db.execute('SELECT id, tier, depth, result FROM responses')}
        if actual_bindings != {key: encode(value) for key, value in bindings.items()} or actual != expected:
            raise ValueError
        os.link(copy, out / name)  # Publish only the checked copy; never replace an existing checkpoint.

def install_freeze():
    header = source('policy.header.json').read_bytes()
    manifest_raw = source('load-manifest.json').read_bytes()
    marker_raw = source('frozen.json').read_bytes()
    marker = json.loads(marker_raw)
    if (header != manifest_raw or marker['policy_header_sha256'] != digest(header)
            or type(marker['schema']) is not int or marker['schema'] != 1
            or marker['dev_responses_sha256'] != json.loads(manifest_raw)['scoring']['dev_raw_responses_sha256']):
        raise ValueError
    for name, raw in (('policy.header.json', header), ('frozen.json', marker_raw)):
        with (out / name).open('xb') as file:
            file.write(raw)

try:
    (reuse_pilot if phase == 'dev' else install_freeze)()
except (KeyError, OSError, TypeError, ValueError, sqlite3.Error):
    kind = 'pilot scoring or checkpoint' if phase == 'dev' else 'frozen policy header or capture marker'
    sys.exit(f'stage1-phase: invalid or mismatched {kind}')
PY
fi
bash scripts/stage1-collect.sh "$phase" --run-dir "$out" --questions-dir "$study/panel" --physics-report "$physics" \
    --gate-weights "$gate" --specialist-weights "$spec" --workers 8
"$python" scripts/stage1-score.py "$phase" --capture-dir "$out" --panel-dir "$study/panel" --runtime-dir "$judge" --out-dir "$out"
case $phase in
    dev)
        "$python" scripts/stage1-evaluate.py freeze "$out" --physics "$physics"
        "$python" scripts/stage1-collect.py freeze --run-dir "$out" --policy-header "$out/load-manifest.json" ;;
    test)
        "$python" scripts/stage1-evaluate.py test "$out" --physics "$physics" --dev "$prior/dev.scored.jsonl" --frozen-dir "$prior" ;;
esac
