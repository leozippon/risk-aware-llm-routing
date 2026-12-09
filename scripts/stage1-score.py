#!/usr/bin/env python3
"""Verify and score one private Stage 1 capture; never fit a controller."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage.stage1 import inference, panel, scoring  # noqa: E402

PHASE_SPLITS = {"pilot": ("calibration",), "dev": ("train", "calibration"), "test": ("test",)}
REPORT_NAMES = {"pilot": "pilot.report.json", "dev": "calibration.report.json"}
QUESTION_FIELDS = {"id", "split", "domain", "question"}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _encode(value) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _object(raw: bytes, where: str) -> dict:
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate JSON key")
        return result

    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    except (ValueError, RecursionError):
        raise ValueError(f"invalid UTF-8 JSON or duplicate key in {where}") from None
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {where}")
    return value


def _lines(raw: bytes, name: str) -> list[dict]:
    return [_object(line, f"{name}:{i}") for i, line in enumerate(raw.splitlines(), 1)]


def _private_dir(path: Path, *, create: bool = False) -> Path:
    if path.is_symlink():
        raise ValueError("refusing a private directory symlink")
    path = path.resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("keep private Stage 1 inputs and outputs outside the checkout")
    if create:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.stat()
    if not (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700):
        raise ValueError("private Stage 1 directories must be owned by you and mode 0700")
    return path


def _read(directory: Path, name: str) -> bytes:
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular Stage 1 file: {name}")
    return path.read_bytes()


def _freeze(capture: Path, settings: dict, bindings: dict) -> dict:
    raw = _read(capture, "frozen.json")
    marker = _object(raw, "frozen.json")
    header_raw = _read(capture, "policy.header.json")
    marker_hash, header_hash = _sha(raw), _sha(header_raw)
    dev_hash = marker.get("dev_responses_sha256")
    if (type(marker.get("schema")) is not int or marker["schema"] != 1 or marker.get("settings") != settings
            or marker.get("policy_header_sha256") != header_hash or not _object(header_raw, "policy.header.json")
            or not isinstance(dev_hash, str) or re.fullmatch(r"[a-f0-9]{64}", dev_hash) is None
            or bindings.get("freeze_sha256") != marker_hash):
        raise ValueError("test capture is not bound to the frozen marker, settings and policy header")
    return {"frozen_capture_sha256": marker_hash, "policy_header_sha256": header_hash, "frozen_dev_responses_sha256": dev_hash}


def _capture_inputs(phase: str, capture: Path) -> tuple[dict, list[dict], dict]:
    manifest_name = f"{phase}.manifest.json"
    manifest_raw = _read(capture, manifest_name)
    manifest = _object(manifest_raw, manifest_name)
    settings, bindings, hashes = (manifest.get(k) for k in ("settings", "bindings", "question_sha256"))
    if (manifest.get("phase") != phase or manifest.get("scored") is not False
            or not isinstance(settings, dict) or settings.get("protocol") != inference.protocol_manifest()
            or settings.get("pilot_per_domain") != panel.PROBE_COUNT
            or not isinstance(bindings, dict) or bindings.get("settings") != settings
            or not isinstance(hashes, dict) or hashes.keys() != set(PHASE_SPLITS[phase])
            or any(bindings.get(f"questions.{split}.sha256") != digest for split, digest in hashes.items())):
        raise ValueError("capture manifest phase, protocol, or checkpoint bindings do not match")
    freeze = _freeze(capture, settings, bindings) if phase == "test" else {}
    name = f"{phase}.responses.jsonl"
    raw = _read(capture, name)
    checksum = _sha(raw)
    if checksum != manifest.get("response_sha256"):
        raise ValueError("raw response SHA-256 mismatch")
    rows = _lines(raw, name)
    if type(manifest.get("rows")) is not int or manifest["rows"] != len(rows):
        raise ValueError("raw response count does not match the manifest")
    return manifest, rows, {"capture_manifest": _sha(manifest_raw), "raw_responses": checksum, **freeze}


def _panel_input(path: Path, inventory: dict, name: str) -> tuple[bytes, str]:
    raw = _read(path, name)
    digest = _sha(raw)
    if inventory.get(name) != {"bytes": len(raw), "sha256": digest}:
        raise ValueError(f"panel manifest byte count or SHA-256 mismatch: {name}")
    return raw, digest


def _panel_inputs(phase: str, directory: Path, hashes: dict) -> tuple[list[tuple[dict, dict]], set[str], dict]:
    raw = _read(directory, "manifest.json")
    manifest = _object(raw, "panel manifest.json")
    if (manifest.get("protocol") != panel.SALT or manifest.get("counts_per_domain") != panel.COUNTS
            or manifest.get("calibration_probe_per_domain") != panel.PROBE_COUNT):
        raise ValueError("panel manifest does not match the registered design")
    inventory, splits = manifest.get("files"), manifest.get("splits")
    if not isinstance(inventory, dict) or not isinstance(splits, dict):
        raise ValueError("panel manifest is missing its split or file inventory")
    selected: list[tuple[dict, dict]] = []
    seen_ids, seen_questions, probe_ids = set(), set(), set()
    checksums = {"panel_manifest": _sha(raw), "panel_questions": {}, "panel_labels": {}}
    for split in PHASE_SPLITS[phase]:
        info = splits.get(split)
        if not isinstance(info, dict):
            raise ValueError(f"panel manifest missing split: {split}")
        question_file = f"{split}.questions.jsonl"
        data, digest = _panel_input(directory, inventory, question_file)
        if digest != hashes[split]:
            raise ValueError(f"capture does not match the panel questions: {split}")
        checksums["panel_questions"][split] = digest
        rows = _lines(data, question_file)
        ids: list[str] = []
        by_domain = {domain: [] for domain in panel.DOMAINS}
        for row in rows:
            if (row.keys() != QUESTION_FIELDS or any(not isinstance(v, str) or not v.strip() for v in row.values())
                    or row["split"] != split or row["domain"] not in by_domain):
                raise ValueError(f"invalid panel question in {question_file}")
            identity, normalized = row["id"], panel.normalize_question(row["question"])
            if identity in seen_ids or normalized in seen_questions:
                raise ValueError("duplicate panel ID or normalized question within this phase")
            seen_ids.add(identity)
            seen_questions.add(normalized)
            ids.append(identity)
            by_domain[row["domain"]].append(identity)
        if info.get("ids") != ids or any(len(group) != panel.COUNTS[split] for group in by_domain.values()):
            raise ValueError(f"panel question IDs or domain quotas differ from the manifest: {split}")
        if split == "calibration":
            probe = {domain: ids[:panel.PROBE_COUNT] for domain, ids in by_domain.items()}
            if info.get("development_probe_ids") != probe:
                raise ValueError("pilot IDs are not the first registered calibration questions per domain")
            probe_ids.update(x for group in probe.values() for x in group)
        label_file = f"{split}.labels.json"
        raw_labels, digest = _panel_input(directory, inventory, label_file)
        checksums["panel_labels"][split] = digest
        labels = _object(raw_labels, label_file)
        if labels.keys() != set(ids):
            raise ValueError(f"panel label IDs do not match all split questions: {split}")
        selected.extend((row, labels[row["id"]]) for row in rows if phase != "pilot" or row["id"] in probe_ids)
    return selected, probe_ids, checksums


def _probe_summary(bindings: dict) -> dict:
    expected = {"gate": {"none": (0, 4)}, "specialist": {"none": (0, 4), "forced_end": (2, 6)}}
    summary = {}
    for tier, arms in expected.items():
        measured = bindings.get(f"{tier}.probe.pilot")
        if not isinstance(measured, dict) or measured.keys() != arms.keys():
            raise ValueError(f"pilot missing {tier} synthetic boundary evidence")
        summary[tier] = {}
        for arm, (reasoning, final) in arms.items():
            tokens = reasoning + bool(reasoning) + final
            counts = {"reasoning_tokens": reasoning, "final_tokens": final, "tokens": tokens, "cached_prompt_tokens": 0}
            result = measured[arm]
            if (not isinstance(result, dict) or any(type(result.get(k)) is not int or result[k] != v for k, v in counts.items())
                    or not isinstance((ids := result.get("output_token_ids")), list) or len(ids) != tokens):
                raise ValueError(f"pilot {tier} synthetic {arm} did not verify token boundaries")
            summary[tier][arm] = counts
    return summary


def _verify_wasi(runtime_dir: Path) -> str:
    # The setup script checks the trusted pinned inventory and executes only a synthetic smoke.
    command = [sys.executable, str(ROOT / "scripts/stage1-judge-setup.py"), "--runtime-dir", str(runtime_dir), "--verify-only"]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=120)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise scoring.GradeError("WASI runtime verification/smoke failed; run stage1-judge-setup.py --verify-only") from None
    return _sha(_read(runtime_dir, "SHA256SUMS"))


def _score(phase: str, capture: Path, panel_dir: Path, runtime: Path) -> dict[str, bytes]:
    manifest, captured, inputs = _capture_inputs(phase, capture)
    selected, probe_ids, panel_checksums = _panel_inputs(phase, panel_dir, manifest["question_sha256"])
    if len(captured) != len(selected):
        raise ValueError("capture does not cover exactly the selected panel questions")
    paired = []
    for line, (row, (question, label)) in enumerate(zip(captured, selected, strict=True), 1):
        if row.keys() != QUESTION_FIELDS | {"gate", "specialist"} or any(row[key] != val for key, val in question.items()):
            raise ValueError(f"capture row {line} does not match the exact panel order, ID, split, domain and question")
        paired.append((question, row, label))
    probes = _probe_summary(manifest["bindings"]) if phase == "pilot" else None
    runtime_hash = _verify_wasi(runtime)
    rows = scoring.score_rows(paired, phase=phase, probe_ids=probe_ids, runtime_dir=runtime)

    scored_name = f"{phase}.scored.jsonl"
    files = {scored_name: b"".join(map(_encode, rows))}
    if phase != "test":
        calibration = [row for row in rows if row["split"] == "calibration"]
        report = scoring.calibration_report(calibration, phase=phase, scored_sha256=_sha(files[scored_name]))
        report["scored_file"] = scored_name
        if probes is not None:
            report["synthetic_boundary_checks"] = probes
        files[REPORT_NAMES[phase]] = _encode(report)
    files[f"{phase}.scoring.json"] = _encode({
        "schema": 1, "phase": phase, "inputs_sha256": {**inputs, **panel_checksums, "wasi_inventory": runtime_hash},
        "outputs_sha256": {name: _sha(data) for name, data in files.items()},
        "rows_by_split": dict(Counter(row["split"] for row in rows)),
    })
    return files


def _run(phase: str, capture: Path, panel_dir: Path, runtime: Path, out: Path) -> None:
    capture, panel_dir, out = _private_dir(capture), _private_dir(panel_dir), _private_dir(out, create=True)
    marker = f"{phase}.scoring.json"
    names = [f"{phase}.scored.jsonl", marker]
    if phase in REPORT_NAMES:
        names.append(REPORT_NAMES[phase])
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(os.path.lexists(out / name) for name in names):
            raise ValueError("refusing to overwrite Stage 1 scoring artifacts")
        files = _score(phase, capture, panel_dir, runtime.expanduser().resolve(strict=True))
        with TemporaryDirectory(dir=out, prefix=".score-") as temporary:
            staging = Path(temporary)
            for name, data in files.items():
                with os.fdopen(os.open(staging / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                    file.write(data)
                    file.flush()
                    os.fsync(file.fileno())
            # Make data files durable before publishing the aggregate commit marker.
            for name in files.keys() - {marker}:
                (staging / name).replace(out / name)
            os.fsync(fd)
            (staging / marker).replace(out / marker)
            os.fsync(fd)
    finally:
        os.close(fd)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Writes PHASE.scored.jsonl and PHASE.scoring.json in the private output directory. "
        "Pilot additionally writes pilot.report.json; dev writes calibration.report.json. Test writes no calibration report.",
    )
    parser.add_argument("phase", choices=PHASE_SPLITS)
    for flag in ("capture", "panel", "runtime", "out"):
        parser.add_argument(f"--{flag}-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        _run(args.phase, args.capture_dir, args.panel_dir, args.runtime_dir, args.out_dir)
    except (OSError, ValueError, TypeError, KeyError, scoring.GradeError) as exc:
        parser.exit(1, f"stage1-score {args.phase}: {exc}\n")
    print(f"stage1-score {args.phase}: complete")


if __name__ == "__main__":
    main()
