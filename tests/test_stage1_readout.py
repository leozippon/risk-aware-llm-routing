"""CPU-only request-contract and synthetic pilot checks for the readout."""

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from triage.stage1 import inference, panel
from triage.stage1.physics import FULL_OUTPUT

SPEC = importlib.util.spec_from_file_location("stage1_readout", Path(__file__).resolve().parents[1] / "scripts/stage1-readout.py")
assert SPEC is not None and SPEC.loader is not None
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


class Tokenizer:
    controls = dict(zip((inference.START, inference.END, inference.EOM, inference.END_OF_TEXT), range(1000, 1004)))
    eos_token_id = controls[inference.EOM]
    all_special_tokens = list(controls)
    all_special_ids = list(controls.values())

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt
        return "\n".join(m["content"] for m in messages) + (
            "\n<|im_start|>assistant\n<think>\n" if enable_thinking else "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return [self.controls[s] if s in self.controls else ord(s) for s in re.findall(r"</?think>|<\|im_end\|>|<\|endoftext\|>|[\s\S]", text)]

    def decode(self, ids, **kwargs):
        names = {v: k for k, v in self.controls.items()}
        return "".join(names.get(i, chr(i)) for i in ids)


class Client:
    def __init__(self, prompt):
        self.prompt = prompt
        self.max_model_len = 8192
        self.sent = []

    def check_server(self):
        return inference.VLLM_VERSION

    def _json(self, endpoint, body):
        assert endpoint == "/v1/completions"
        self.sent.append(body)
        text = {"[-]7/3": "-7/3", "[+]0[.]25": "+0.25"}.get(body["structured_outputs"]["regex"], "5")
        if len(self.sent) > 6:
            question_index = (len(self.sent) - 7) // len(inference.DEPTHS)
            text = {0: "+1/2", 2: "+.5", 3: "1" * 254 + "/0"}.get(question_index, "2")
        return self.response(body, text, finish="length" if len(text) == CLI.FINAL_CAP else "stop")

    def response(self, body, text, *, finish="stop"):
        ids = self.prompt.tokenizer.encode(text) + ([self.prompt.eos] if finish == "stop" else [])
        prefill = len(body["prompt"])
        return {"model": CLI.MODEL, "usage": {"prompt_tokens": prefill, "completion_tokens": len(ids),
                                            "total_tokens": prefill + len(ids)},
                "choices": [{"prompt_token_ids": body["prompt"], "token_ids": ids,
                             "text": text, "finish_reason": finish}]}


def _json(value):
    return (json.dumps(value) + "\n").encode()


def _saved(prompt, question, depth, text):
    request = inference._request(prompt, question, "math", "specialist", depth, max_model_len=8192)
    ids = (prompt.tokenizer.encode("old reasoning") + [prompt.end] if depth else []) + prompt.tokenizer.encode(text) + [prompt.eos]
    result = Client(prompt).response(request, text)
    result["choices"][0].update(token_ids=ids, text=prompt.decode(ids[:-1]))
    result["usage"]["completion_tokens"] = len(ids)
    return {**inference._decode(result, request, prompt, "math", 0.1), "capture_phase": "pilot"}


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.prompt = inference.QwenPrompt(Tokenizer(), "qwen3_5")
        self.client = Client(self.prompt)

    def test_numeric_language_is_ascii_and_denominator_nonzero(self):
        for valid in ("0", "+3", "-2", "-3.0", "+.5", "-2/+0003", "2/-2"):
            self.assertIsNotNone(re.fullmatch(CLI.NUMERIC_REGEX, valid), valid)
        for invalid in ("", "-", "1/0", "-2/-000", "1e2", "NaN", "1.", "12/", "1 2", "1\n", "−2", "٣", r"\boxed{7}"):
            self.assertIsNone(re.fullmatch(CLI.NUMERIC_REGEX, invalid), invalid)

    def test_exact_prefix_and_phase_boundary(self):
        question = "Synthetic problem"
        for depth in inference.DEPTHS:
            saved = _saved(self.prompt, question, depth, "42")
            base = self.prompt.render(question, "math", bool(depth))
            closed = CLI._replay(self.prompt, question, depth, saved)
            self.assertEqual(closed, base + (saved["output_token_ids"][:saved["reasoning_tokens"] + 1] if depth else []))
            body = CLI._request(self.prompt, closed, 8192)
            self.assertEqual(body["prompt"], closed + self.prompt.tokenizer.encode(CLI.CUE))
            self.assertEqual(body["thinking_token_budget"], 0)
            self.assertEqual(body["max_tokens"], 256)
            self.assertEqual(body["temperature"], 0)
            self.assertNotIn("vllm_xargs", body)
            self.assertNotIn("allowed_token_ids", body)
            with self.assertRaisesRegex(CLI.ReadoutError, "measured context"):
                CLI._request(self.prompt, closed, len(body["prompt"]) + 255)
            for key, value in (("prompt_tokens", 1), ("reasoning_closed", not bool(depth)),
                               ("reasoning_tokens", saved["reasoning_tokens"] + 1),
                               ("output_token_ids", [9 if token == self.prompt.end else token for token in saved["output_token_ids"]]
                                if depth else [self.prompt.begin, *saved["output_token_ids"][1:]])):
                with self.subTest(depth=depth, key=key), self.assertRaises(CLI.ReadoutError):
                    CLI._replay(self.prompt, question, depth, {**saved, key: value})

    def test_probe_refuses_ignored_schema_even_if_output_is_numeric(self):
        def ignore(_endpoint, body):
            return self.client.response(body, "-7/3")

        with patch.object(self.client, "_json", side_effect=ignore) as send, self.assertRaisesRegex(CLI.ReadoutError, "constraint"):
            CLI._capture(self.client, {("would be private", 0): None})
        self.assertEqual(send.call_count, 2)
        left, right = (call.args[1] for call in send.call_args_list)
        self.assertEqual(left["prompt"], right["prompt"])
        self.assertNotEqual(left["structured_outputs"], right["structured_outputs"])

    def test_response_contract_fails_closed(self):
        body = CLI._request(self.prompt, self.prompt.render("Synthetic", "math", False), 8192)
        for mutate in (
            lambda r: r["usage"].update(prompt_tokens=3),
            lambda r: r["usage"].update(prompt_tokens_details={"cached_tokens": 1}),
            lambda r: r["choices"][0].update(prompt_token_ids=[9]),
            lambda r: r["choices"][0].update(token_ids=[self.prompt.end, self.prompt.eos]),
            lambda r: r["choices"][0].update(finish_reason="length"),
            lambda r: r["choices"][0].update(text="different"),
        ):
            response = self.client.response(body, "1")
            mutate(response)
            with patch.object(self.client, "_json", return_value=response), self.assertRaises(CLI.ReadoutError):
                CLI._result(self.client, body)
        cap = self.client.response(body, "1" * 255)  # EOS itself occupies the last token.
        with patch.object(self.client, "_json", return_value=cap):
            result = CLI._result(self.client, body)
        self.assertTrue(result["final_budget_reached"])
        self.assertEqual(result["finish_reason"], "stop")

    def test_end_to_end_never_reads_labels_until_server_is_gone(self):
        with TemporaryDirectory() as tmp:
            self._exercise(Path(tmp))

    def _exercise(self, tmp):
        pilot_dir, panel_dir, weights, out = (tmp / name for name in ("pilot", "panel", "weights", "out"))
        for directory in (pilot_dir, panel_dir, weights, out):
            directory.mkdir(mode=0o700)
        (weights / "config.json").write_bytes(_json({"model_type": "qwen3_5"}))
        (weights / "model.safetensors").touch()
        model = inference.model_manifest(weights)
        context = 8192
        budget = 10
        measured = {"weights": str(weights), "max_model_len": context, "kv_cache_memory_bytes": budget,
                    "config_sha256": model["json_template_sha256"]["config.json"], "max_num_seqs": inference.MAX_NUM_SEQS,
                    "engine_env": {"VLLM_USE_V2_MODEL_RUNNER": "0"}, "engine_args": inference.engine_args("qwen3_5", context, budget)}
        physics_data = {"tiers": {"specialist": measured}, "vllm_version": "0.22.0+cu129", "compatible": True,
                        "max_model_len": context, "max_prompt_tokens": context - FULL_OUTPUT}
        physics = tmp / "physics.json"
        physics.write_bytes(_json(physics_data))
        settings = {"protocol": inference.protocol_manifest(), "pilot_per_domain": 8, "physics_sha256": CLI._sha(physics.read_bytes()),
                    "models": {"specialist": model}, "engines": {"specialist": inference.physics_tier(physics_data, model, "specialist")}}
        questions, captured, labels = [], [], {}
        original = {}
        for index in range(panel.COUNTS["calibration"]):
            for domain in panel.DOMAINS:
                identity = f"{domain}-{index}"
                question = dict(id=identity, split="calibration", domain=domain, question=f"Synthetic {domain} {index}")
                questions.append(question)
                labels[identity] = {"answer": "0.5"} if domain == "math" else {"cases": "NOT-FOR-GENERATION"}
                if index < 8:
                    text = "x" * 511 if index == 0 else r"\boxed{1/2}" if index in (1, 2) else r"\boxed{4}"
                    arms = {str(d): _saved(self.prompt, question["question"], d, text) if domain == "math" else {}
                            for d in inference.DEPTHS}
                    captured.append({**question, "gate": {}, "specialist": arms})
                    if domain == "math":
                        original.update({(identity, int(d)): saved for d, saved in arms.items()})
        q_raw, l_raw = b"".join(map(_json, questions)), _json(labels)
        files = {"calibration.questions.jsonl": q_raw, "calibration.labels.json": l_raw}
        for name, raw in files.items():
            (panel_dir / name).write_bytes(raw)
        design = {"protocol": panel.SALT, "counts_per_domain": panel.COUNTS, "calibration_probe_per_domain": 8,
                  "files": {name: {"bytes": len(raw), "sha256": CLI._sha(raw)} for name, raw in files.items()},
                  "splits": {"calibration": {"ids": list(labels), "development_probe_ids": {
                      d: [f"{d}-{i}" for i in range(8)] for d in panel.DOMAINS}}}}
        panel_raw, r_raw = _json(design), b"".join(map(_json, captured))
        (panel_dir / "manifest.json").write_bytes(panel_raw)
        (pilot_dir / "pilot.responses.jsonl").write_bytes(r_raw)
        capture = {"phase": "pilot", "scored": False, "rows": len(captured), "response_sha256": CLI._sha(r_raw),
                   "question_sha256": {"calibration": CLI._sha(q_raw)}, "settings": settings,
                   "bindings": {"settings": settings, "questions.calibration.sha256": CLI._sha(q_raw)}}
        (pilot_dir / "pilot.manifest.json").write_bytes(_json(capture))
        receipt = {"schema": 1, "phase": "pilot", "rows_by_split": {"calibration": 16}, "inputs_sha256": {
            "capture_manifest": CLI._sha(_json(capture)), "raw_responses": CLI._sha(r_raw), "panel_manifest": CLI._sha(panel_raw),
            "panel_questions": {"calibration": CLI._sha(q_raw)}, "panel_labels": {"calibration": CLI._sha(l_raw)}}}
        (pilot_dir / "pilot.scoring.json").write_bytes(_json(receipt))
        active = False
        opened = []
        read = CLI._read

        @contextmanager
        def server(*_):
            nonlocal active
            active = True
            try:
                yield "http://127.0.0.1:1"
            finally:
                active = False

        def audited_read(directory, name):
            opened.append(name)
            if name in ("calibration.labels.json", "pilot.scoring.json"):
                self.assertFalse(active)
                self.assertEqual(len(self.client.sent), 38)
            return read(directory, name)

        with (patch.object(inference.QwenPrompt, "load", return_value=self.prompt),
              patch.object(inference, "Generator", return_value=self.client),
              patch.object(CLI, "_server", side_effect=server),
              patch.object(CLI, "_read", side_effect=audited_read)):
            CLI._run(pilot_dir, physics, panel_dir, out)
        self.assertCountEqual(opened, ["calibration.questions.jsonl", "calibration.labels.json", "manifest.json",
                                      "pilot.responses.jsonl", "pilot.manifest.json", "pilot.scoring.json"])
        out = out / "calibration-readout"
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
        actual = [json.loads(line) for line in (out / "responses.jsonl").read_bytes().splitlines()]
        self.assertEqual({(r["id"], r["depth"]) for r in actual}, original.keys())
        self.assertEqual(len(actual), 32)
        for case, request in zip(actual, self.client.sent[6:], strict=True):
            saved = original[case["id"], case["depth"]]
            closed = CLI._replay(self.prompt, f"Synthetic math {case['id'].split('-')[-1]}", case["depth"], saved)
            self.assertEqual(request["prompt"][:len(closed)], closed)
            self.assertEqual(request["structured_outputs"], {"regex": CLI.NUMERIC_REGEX})
            self.assertEqual(case["prompt_tokens"], len(request["prompt"]))
        summary = json.loads((out / "report.json").read_bytes())
        self.assertIn("counterfactual", summary["scope"])
        for group in summary["by_depth"].values():
            self.assertEqual(group["pairs"], 8)
            for arm in ("original", "readout"):
                self.assertEqual({k: group[arm][k] for k in ("correct", "parseable", "final_cap_hits")},
                                 {"correct": 2, "parseable": 7, "final_cap_hits": 1})
            self.assertEqual(group["paired"]["correct"], {"up": 1, "down": 1})
        with self.assertRaisesRegex(CLI.ReadoutError, "exactly"):
            CLI._compare(original, actual[:-1] + [actual[0]], labels)


if __name__ == "__main__":
    unittest.main()
