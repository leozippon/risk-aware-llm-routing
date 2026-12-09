import unittest
from unittest.mock import patch

from triage import inference as inf  # type: ignore[import-not-found]


def reply(body, text, ids, *, logprobs=None, cached=None):
    tier = body["vllm_xargs"][inf.TIER_ARG]
    prompt_ids = [1, inf.THINK_START if tier == "specialist" else 2]
    usage: dict[str, object] = {"completion_tokens": len(ids), "prompt_tokens": len(prompt_ids)}
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return {
        "model": body["model"],
        "usage": usage,
        "choices": [{
            "text": text, "token_ids": ids, "prompt_token_ids": prompt_ids,
            "finish_reason": "stop", "logprobs": logprobs,
        }],
    }


class InferenceTests(unittest.TestCase):
    def test_gate_checks_generated_digits_not_rationale_or_gold(self):
        gate = inf.Generator("http://127.0.0.1:8000/v1/", "gate", "gate")
        pieces = ["2 + 3 = 5. ", "<final>", "4", "2", "</final>", "<|im_end|>"]
        probs = [-5.0, -5.0, -0.1, -0.2, -5.0, -0.1]

        def send(path, body):
            self.assertEqual(path, "/v1/completions")
            self.assertTrue(body["prompt"].endswith("<think>\n\n</think>\n\n"))
            self.assertIn("A simple question", body["prompt"])
            self.assertNotIn("gold", body)
            self.assertEqual(body["max_tokens"], 128)
            self.assertNotIn("thinking_token_budget", body)
            return reply(body, "".join(pieces[:-1]), [1] * 5 + [inf.EOS],
                         logprobs={"tokens": pieces, "token_logprobs": probs}, cached=0)

        with patch.object(gate, "_json", side_effect=send):
            answer = gate.generate("A simple question")
            self.assertEqual(answer["answer"], "42")
            self.assertEqual(answer["tokens"], 6)
            self.assertGreater(answer["seconds"], 0)
            self.assertFalse(answer["unresolved"])
            probs[3] = -1.0
            self.assertTrue(gate.generate("A simple question")["unresolved"])

    def test_gate_rejects_ambiguous_or_incomplete_terminal_answer(self):
        request = inf._request("Question", "gate", "gate", None)
        for text in ("7", "<final>7", "<final>1</final><final>7</final>", "<final>7</final> extra"):
            result = inf._decode(reply(request, text, [1]), request, "gate", 0.1)
            self.assertEqual(result["answer"], "")
            self.assertTrue(result["unresolved"])
        with self.assertRaisesRegex(inf.ProtocolError, "cache"):
            inf._decode(reply(request, "", [1], cached=4), request, "gate", 0.1)

    def test_specialist_caps_and_does_not_extract_truncated_reasoning(self):
        request = inf._request("Question", "specialist", "specialist", 64)
        self.assertTrue(request["prompt"].endswith("<think>"))
        self.assertEqual(request["thinking_token_budget"], 64)
        self.assertEqual(request["max_tokens"], 97)
        text = "guess <final>1</final>\n</think>\n2 + 3. <final>5</final>"
        ids = [1] * 64 + [inf.THINK_END, 4, 5, inf.EOS]
        actual = inf._decode(reply(request, text, ids), request, "specialist", 0.1)
        self.assertEqual((actual["answer"], actual["tokens"], actual["reasoning_tokens"], actual["final_tokens"]), ("5", 68, 64, 3))
        actual = inf._decode(reply(request, "let's try <final>1</final>", [1] * 63 + [inf.EOS]), request, "specialist", 0.1)
        self.assertEqual(actual["answer"], "")
        self.assertFalse(actual["reasoning_closed"])
        for ids in ([1] * 65 + [inf.THINK_END], [inf.THINK_END] + [1] * 33):
            with self.assertRaisesRegex(inf.ProtocolError, "token budget"):
                inf._decode(reply(request, text, ids), request, "specialist", 0.1)

    def test_logit_mask_starts_at_final_boundary_including_reserved_eos(self):
        class Scores(dict):
            forced = False

            def fill_(self, value):
                self.forced = value < 0

        scores = inf._boundary_logits("specialist", [1] * 63, Scores())
        self.assertFalse(scores.forced)
        self.assertNotIn(inf.THINK_END, scores)
        closed = [1, inf.THINK_END]
        self.assertFalse(inf._boundary_logits("specialist", closed + [1] * 30, Scores()).forced)
        bounded = inf._boundary_logits("specialist", closed + [1] * 31, Scores())
        self.assertTrue(bounded.forced)
        self.assertEqual(bounded[inf.EOS], 0)

    def test_specialist_probes_default_request_and_separate_hard_boundaries(self):
        client = inf.Generator("http://127.0.0.1:8000", "specialist", "specialist")

        def send(_path, body):
            if "logit_bias" not in body:
                return reply(body, "</think><final>5</final>", [inf.THINK_END, 1, inf.EOS])
            ids = [16, inf.THINK_END] + [16] * 31 + [inf.EOS]
            return reply(body, "1</think>" + "1" * 31, ids)

        with patch.object(client, "_json", side_effect=send) as post:
            client.probe()
            self.assertEqual(post.call_count, 2)
