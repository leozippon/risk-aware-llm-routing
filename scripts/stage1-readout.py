#!/usr/bin/env python3
"""Run the registered calibration-only numeric readout on the saved Stage 1 pilot."""

import argparse
from contextlib import contextmanager, suppress
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from triage.stage1 import inference, panel  # noqa: E402

TIER = "specialist"
MODEL = inference.served_name(TIER)
PILOT_COUNT = 8
FINAL_CAP = 256
STARTUP_SECONDS = 900
CUE = "\nReply with only the number: an integer, decimal, or fraction. No explanation.\n"
INTEGER = r"[+-]?[0-9]+"
NUMERIC_REGEX = rf"({INTEGER}([.][0-9]+|/[+-]?0*[1-9][0-9]*)?|[+-]?[.][0-9]+)"
# A hard length stop can expose a valid but incomplete prefix, not a full match.
INCOMPLETE = re.compile(rf"[+-]?[.]?|{INTEGER}([.]|/[+-]?0*)")
QUESTION_FIELDS = {"id", "split", "domain", "question"}


class ReadoutError(ValueError):
    """An error safe to include in a job log (no input or output content)."""


def _private_dir(path):
    if path.is_symlink():
        raise ReadoutError("refusing a private directory symlink")
    path = path.resolve(strict=True)
    info = path.stat()
    if path.is_relative_to(ROOT) or not (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
                                         and stat.S_IMODE(info.st_mode) == 0o700):
        raise ReadoutError("private directories must be outside the checkout, owned by you, and mode 0700")
    return path


def _read(directory, name):
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ReadoutError(f"missing regular input file: {name}")
    return path.read_bytes()


def _sha(raw):
    return sha256(raw).hexdigest()


def _object(raw):
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ReadoutError("invalid JSON in a private input") from exc
    if not isinstance(value, dict):
        raise ReadoutError("expected a JSON object in a private input")
    return value


def _write(path, value, *, lines=False):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        for row in value if lines else (value,):
            file.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def _panel_file(directory, manifest, name):
    raw = _read(directory, name)
    if manifest["files"][name] != {"bytes": len(raw), "sha256": _sha(raw)}:
        raise ReadoutError(f"panel manifest does not bind {name}")
    return raw


def _load_pilot(pilot, panel_dir):
    """Validate the fixed cohort using only calibration questions and raw pilot files."""
    panel_raw = _read(panel_dir, "manifest.json")
    design = _object(panel_raw)
    questions_raw = _panel_file(panel_dir, design, "calibration.questions.jsonl")
    capture_raw = _read(pilot, "pilot.manifest.json")
    capture = _object(capture_raw)
    responses_raw = _read(pilot, "pilot.responses.jsonl")
    hashes = {"capture_manifest": _sha(capture_raw), "raw_responses": _sha(responses_raw),
              "panel_manifest": _sha(panel_raw), "panel_questions": {"calibration": _sha(questions_raw)}}
    questions = [_object(line) for line in questions_raw.splitlines()]
    ids = [row["id"] for row in questions]
    split = design["splits"]["calibration"]
    if (design["protocol"] != panel.SALT or design["calibration_probe_per_domain"] != PILOT_COUNT
            or design["counts_per_domain"]["calibration"] != panel.COUNTS["calibration"]
            or len(set(ids)) != len(ids) or split["ids"] != ids
            or any(row.keys() != QUESTION_FIELDS or row["split"] != "calibration" or row["domain"] not in panel.DOMAINS
                   or not all(isinstance(value, str) and value.strip() for value in row.values()) for row in questions)):
        raise ReadoutError("invalid calibration panel questions or manifest")
    domain_ids = {d: [row["id"] for row in questions if row["domain"] == d] for d in panel.DOMAINS}
    probe_ids = {d: group[:PILOT_COUNT] for d, group in domain_ids.items()}
    if (any(len(group) != panel.COUNTS["calibration"] for group in domain_ids.values())
            or split["development_probe_ids"] != probe_ids):
        raise ReadoutError("pilot questions differ from the first eight calibration questions per domain")
    probes = {i for group in probe_ids.values() for i in group}
    expected = [q for q in questions if q["id"] in probes]
    rows = [_object(line) for line in responses_raw.splitlines()]
    settings, bindings = capture["settings"], capture["bindings"]
    if (capture["phase"] != "pilot" or capture["scored"] is not False
            or capture["rows"] != len(expected) or len(rows) != len(expected)
            or capture["response_sha256"] != hashes["raw_responses"]
            or capture["question_sha256"] != hashes["panel_questions"]
            or settings["protocol"] != inference.protocol_manifest() or settings["pilot_per_domain"] != PILOT_COUNT
            or bindings["settings"] != settings
            or bindings["questions.calibration.sha256"] != hashes["panel_questions"]["calibration"]):
        raise ReadoutError("pilot capture manifest or content does not match the registered calibration panel")
    math_rows = []
    for question, row in zip(expected, rows, strict=True):
        if (row.keys() != QUESTION_FIELDS | {"gate", TIER} or any(row[k] != v for k, v in question.items())
                or row[TIER].keys() != {str(d) for d in inference.DEPTHS}):
            raise ReadoutError("pilot rows, order, or paired arms do not match the calibration panel")
        if row["domain"] == "math":
            math_rows.append(row)
    return math_rows, ids, design, hashes, settings


def _replay(prompt, question, depth, saved):
    original = prompt.render(question, "math", bool(depth))
    reasoning, final, ids = (saved[k] for k in ("reasoning_tokens", "final_tokens", "output_token_ids"))
    final_cap = inference.FINAL_TOKENS["math"]
    if any(type(saved[k]) is not int for k in ("prompt_tokens", "reasoning_tokens", "final_tokens", "tokens")):
        raise ReadoutError("pilot token counts must be integers")
    prefix_count = reasoning + bool(depth)
    blocked = {*prompt.stops, *prompt.blocked, prompt.begin, prompt.end}
    if (saved["prompt_tokens"] != len(original) or saved["capture_phase"] != "pilot"
            or saved["correct"] is not None or saved["cached_prompt_tokens"] != 0
            or saved["reasoning_budget"] != depth or saved["final_budget"] != final_cap
            or not 0 <= reasoning <= depth or not 1 <= final <= final_cap
            or saved["reasoning_closed"] is not bool(depth)
            or saved["reasoning_budget_reached"] is not bool(depth and reasoning == depth)
            or saved["final_budget_reached"] is not (final == final_cap)
            or saved["finish_reason"] not in ("stop", "length")
            or (saved["finish_reason"] == "length" and final != final_cap)
            or not isinstance(ids, list) or saved["tokens"] != len(ids) or len(ids) != prefix_count + final
            or any(type(token) is not int or token < 0 for token in ids)
            or ids[-1] not in (prompt.stops if final < final_cap else (prompt.eos,))
            or (depth and ids[reasoning] != prompt.end)
            or not blocked.isdisjoint(ids[:reasoning] + ids[prefix_count:-1])
            or saved["text"] != prompt.decode(ids[prefix_count:-1])):
        raise ReadoutError("pilot token counts, final text, or saved reasoning boundary did not match")
    # Never decode and retokenize the reasoning. Replay exactly through its saved close.
    return original + ids[:prefix_count]


def _request(prompt, closed_ids, context, regex=NUMERIC_REGEX):
    cue_ids = prompt.tokenizer.encode(CUE, add_special_tokens=False)
    ids = closed_ids + cue_ids
    if [token for token in ids if token in (prompt.begin, prompt.end)] != [prompt.begin, prompt.end]:
        raise ReadoutError("numeric readout requires one already-closed reasoning block")
    if len(ids) + FINAL_CAP > context:
        raise ReadoutError("readout exceeds the measured context; refusing to truncate or change the budget")
    # Source: https://github.com/vllm-project/vllm/tree/v0.22.0/vllm
    # completion/protocol.py forwards structured_outputs and the 0
    # thinking budget to SamplingParams. V1 structured_output/__init__.py calls
    # qwen3.is_reasoning_end on prompt_token_ids before masking the first token;
    # thinking_budget_state.py likewise leaves an already closed block inactive.
    # The measured server's auto backend tries XGrammar regex first (see
    # sampling_params.py and backend_xgrammar.py). No unconstrained retry.
    return {**inference.DECODING, "model": MODEL, "prompt": ids, "thinking_token_budget": 0,
            "max_tokens": FINAL_CAP, "stop_token_ids": list(prompt.stops), "structured_outputs": {"regex": regex}}


def _result(client, body):
    start = monotonic()
    response = client._json("/v1/completions", body)
    seconds = monotonic() - start
    choice, = response["choices"]
    usage, prompt = response["usage"], client.prompt
    prompt_tokens, final_tokens = usage["prompt_tokens"], usage["completion_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ids, finish, raw = choice["token_ids"], choice["finish_reason"], choice["text"]
    if (response["model"] != MODEL or choice["prompt_token_ids"] != body["prompt"]
            or type(cached) is not int or cached != 0 or type(prompt_tokens) is not int or prompt_tokens != len(body["prompt"])
            or type(final_tokens) is not int or not 1 <= final_tokens <= FINAL_CAP
            or type(usage["total_tokens"]) is not int or usage["total_tokens"] != prompt_tokens + final_tokens
            or not isinstance(ids, list) or final_tokens != len(ids)
            or any(type(token) is not int or token < 0 for token in ids) or not isinstance(raw, str)
            or finish not in ("stop", "length")
            or (finish == "stop" and ids[-1] not in prompt.stops)
            or (finish == "length" and final_tokens != FINAL_CAP)):
        raise ReadoutError("invalid cold vLLM completion usage, echoed prompt, or finish evidence")
    text_ids = ids[:-1] if finish == "stop" else ids
    if not {*prompt.blocked, *prompt.stops, prompt.begin, prompt.end}.isdisjoint(text_ids):
        raise ReadoutError("readout completion emitted reasoning or another control token")
    text = prompt.decode(text_ids)
    complete = re.fullmatch(body["structured_outputs"]["regex"], text) is not None
    partial = finish == "length" and body["structured_outputs"]["regex"] == NUMERIC_REGEX and INCOMPLETE.fullmatch(text)
    if raw != text or not (complete or partial):
        raise ReadoutError("completion violated the native numeric constraint or token/text agreement")
    return {"prompt_tokens": prompt_tokens, "cached_prompt_tokens": cached, "final_tokens": final_tokens,
            "total_tokens": usage["total_tokens"], "reasoning_tokens": 0, "finish_reason": finish, "stop_reason": choice.get("stop_reason"),
            "final_budget_reached": final_tokens == FINAL_CAP, "constraint_complete": complete,
            "text": text, "output_token_ids": ids, "seconds": seconds}


def _capture(client, requests):
    """Only takes tokenized requests; no labels, original answers or scoring files."""
    prompt = client.prompt
    question = "What is two plus three?"
    closed = {
        "no_reasoning": prompt.render(question, "math", False),
        "replayed_reasoning": (prompt.render(question, "math", True)
                               + prompt.tokenizer.encode("\nTwo plus three is five.\n", add_special_tokens=False)
                               + [prompt.end]),
    }
    probes = {}
    for name, prefix in closed.items():
        # Same prompt, same greedy controls, disjoint regexes. An ignored schema
        # cannot pass both. Also exercise the exact production regex in each phase.
        evidence = []
        for regex, expected in (("[-]7/3", "-7/3"), ("[+]0[.]25", "+0.25"), (NUMERIC_REGEX, None)):
            result = _result(client, _request(prompt, prefix, client.max_model_len, regex))
            if expected is not None and (result["text"] != expected or result["finish_reason"] != "stop"):
                raise ReadoutError("closed-prompt disjoint native regex probe failed")
            evidence.append({"regex": regex, **result})
        probes[name] = evidence
    rows = [{"id": identity, "depth": depth, **_result(client, body)}
            for (identity, depth), body in requests.items()]
    return rows, probes


@contextmanager
def _server(out, weights, physics):
    # Reuse the measured specialist engine, exact vLLM build check, GPFS
    # safetensors prefetch, and node-local caches from stage1-collect.py serve.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, str(ROOT / "scripts/stage1-collect.py"), "serve", TIER,
               "--weights", str(weights), "--physics-report", str(physics), "--port", str(port)]
    with TemporaryDirectory(prefix="routing-stage1-readout-", dir="/tmp") as scratch, (out / "server.log").open("xb") as log:
        env = {**os.environ, "STAGE1_LOCAL_SCRATCH": scratch, "VLLM_HOST_IP": "127.0.0.1"}
        env.pop("VLLM_API_KEY", None)
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = monotonic() + STARTUP_SECONDS
            while monotonic() < deadline and proc.poll() is None:
                conn = HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/health")
                    if conn.getresponse().status == 200:
                        break
                except (HTTPException, OSError):
                    pass
                finally:
                    conn.close()
                sleep(1)
            else:
                raise ReadoutError("specialist exited or missed the 900s readiness deadline; see private server.log")
            yield f"http://127.0.0.1:{port}"
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _compare(originals, completions, labels):
    keys = {(row["id"], row["depth"]) for row in completions}
    if len(completions) != PILOT_COUNT * len(inference.DEPTHS) or keys != originals.keys():
        raise ReadoutError("readout does not cover exactly the original eight math questions at all four depths")
    groups = {depth: [] for depth in inference.DEPTHS}
    for new in completions:
        identity, depth = new["id"], new["depth"]
        answer = labels[identity]["answer"]
        if not isinstance(answer, str):
            raise ReadoutError("invalid calibration math label")
        old = originals[identity, depth]

        def measures(result):
            text = result["text"]
            return {"parseable": panel.extract_math_answer(text) is not None, "correct": panel.score_math(text, answer),
                    "final_cap_hits": result["final_budget_reached"]}

        groups[depth].append((measures(old), measures(new), old, new))
    summary = {}
    for depth, group in groups.items():
        entry = {"pairs": len(group), "original": {}, "readout": {}, "paired": {},
                 "extra_cold_prefill_tokens": sum(new["prompt_tokens"] for _, _, _, new in group)}
        for metric in ("parseable", "correct", "final_cap_hits"):
            pairs = [(old[metric], new[metric]) for old, new, _, _ in group]
            entry["original"][metric] = sum(old for old, _ in pairs)
            entry["readout"][metric] = sum(new for _, new in pairs)
            entry["paired"][metric] = {"up": sum(not old and new for old, new in pairs),
                                       "down": sum(old and not new for old, new in pairs)}
        entry["original"]["reasoning_cap_hits"] = sum(old["reasoning_budget_reached"] for _, _, old, _ in group)
        summary[str(depth)] = entry
    return summary


def _run(pilot, physics, panel_dir, run_dir):
    pilot, panel_dir, run_dir = map(_private_dir, (pilot, panel_dir, run_dir))
    if run_dir.is_relative_to(pilot) or run_dir.is_relative_to(panel_dir):
        raise ReadoutError("use a fresh run directory, not a pilot or panel input directory")
    physics = physics.resolve(strict=True)
    rows, panel_ids, design, hashes, settings = _load_pilot(pilot, panel_dir)
    physics_raw = physics.read_bytes()
    hashes["physics"] = _sha(physics_raw)
    if settings["physics_sha256"] != hashes["physics"]:
        raise ReadoutError("physical report is not the one bound to the pilot capture")
    report = _object(physics_raw)
    weights = Path(report["tiers"][TIER]["weights"])
    model = inference.model_manifest(weights)
    engine = inference.physics_tier(report, model, TIER)
    if model != settings["models"][TIER] or engine != settings["engines"][TIER]:
        raise ReadoutError("measured specialist snapshot or engine settings differ from the pilot")
    context = engine["max_model_len"]
    prompt = inference.QwenPrompt.load(weights)
    originals, requests = {}, {}
    for row in rows:
        for depth in inference.DEPTHS:
            key = row["id"], depth
            saved = row[TIER][str(depth)]
            requests[key] = _request(prompt, _replay(prompt, row["question"], depth, saved), context)
            originals[key] = saved
    out = run_dir / "calibration-readout"
    try:
        out.mkdir(mode=0o700)
    except FileExistsError:
        raise ReadoutError("calibration-readout already exists; use a fresh run directory") from None
    with _server(out, weights, physics) as url:
        client = inference.Generator(url, weights, TIER, prompt, max_model_len=context)
        observed = client.check_server()
        measured = engine["vllm_version"]
        if observed not in (measured, measured.partition("+")[0]):
            raise ReadoutError("HTTP vLLM version differs from measured specialist build")
        completions, probes = _capture(client, requests)
    for result in completions:
        saved = originals[result["id"], result["depth"]]
        result["pilot_prompt_tokens"] = saved["prompt_tokens"]
        result["replayed_reasoning_tokens"] = saved["reasoning_tokens"]
        result["replayed_reasoning_close_tokens"] = 1 if saved["reasoning_closed"] else 0
    data = out / "responses.jsonl"
    _write(data, completions, lines=True)
    _write(out / "probe.json", {"vllm_http_version": observed, "vllm_measured_build": measured, "cases": probes})

    # Labels and the scoring receipt are only opened after all generation and
    # specialist shutdown. Never open the pilot scored outputs or any test file.
    labels_raw = _panel_file(panel_dir, design, "calibration.labels.json")
    labels = _object(labels_raw)
    receipt = _object(_read(pilot, "pilot.scoring.json"))
    hashes["panel_labels"] = {"calibration": _sha(labels_raw)}
    if (labels.keys() != set(panel_ids) or receipt["phase"] != "pilot" or receipt["schema"] != 1
            or receipt["rows_by_split"] != {"calibration": PILOT_COUNT * len(panel.DOMAINS)}
            or any(receipt["inputs_sha256"][k] != v for k, v in hashes.items() if k != "physics")):
        raise ReadoutError("pilot scoring receipt does not bind these calibration inputs")
    summary = _compare(originals, completions, labels)
    _write(out / "report.json", {
        "schema": 1, "scope": "Stage 1 calibration-only counterfactual; not a primary policy experiment",
        "notes": ["Each readout is an extra cold prefill of the original prompt, saved reasoning through closure (if any), and a fixed cue.",
                  "No results are counted toward original policy outcomes or used to choose budgets or routes.",
                  "A changed answer does not establish that the original reasoning had solved the question.",
                  "Final cap hits count all generated tokens, including any EOS. A cap hit is not proof of truncation."],
        "original_final_cap": inference.FINAL_TOKENS["math"], "readout_final_cap": FINAL_CAP, "readout_thinking_cap": 0,
        "numeric_regex": NUMERIC_REGEX, "cue": CUE, "by_depth": summary, "inputs_sha256": hashes,
        "responses_sha256": _sha(data.read_bytes()),
    })
    print("Stage 1 calibration-only readout complete; see calibration-readout/report.json in private artifacts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Uses ROUTING_STAGE1_ROOT/panel and writes only to a fresh calibration-readout directory under ROUTING_RUN_DIR.")
    parser.add_argument("pilot_artifacts", type=Path, metavar="PILOT_ARTIFACTS")
    parser.add_argument("physics_json", type=Path, metavar="PHYSICS_JSON")
    args = parser.parse_args()
    os.umask(0o077)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, terminate)
    try:
        _run(args.pilot_artifacts, args.physics_json, Path(os.environ["ROUTING_STAGE1_ROOT"]) / "panel",
             Path(os.environ["ROUTING_RUN_DIR"]))
    except (ReadoutError, inference.ProtocolError) as exc:
        parser.exit(1, f"stage1-readout: {exc}\n")
    except (AttributeError, ImportError, OSError, KeyError, TypeError, ValueError):
        parser.exit(1, "stage1-readout: invalid private inputs, environment, or vLLM response; no successful report produced\n")


if __name__ == "__main__":
    main()
