from collections import Counter
import base64
from fractions import Fraction
import hashlib
from io import BytesIO
import json
from typing import Literal
import zlib

import pytest  # type: ignore[import-not-found]

from triage.stage1 import panel


@pytest.mark.parametrize(("literal", "expected"), [
    (r"$\dfrac{-4}{-8}$", Fraction(1, 2)),
    (r"\(-\frac1{8}\)", Fraction(-1, 8)),
    (r"\tfrac12", Fraction(1, 2)),
    ("−.125", Fraction(-1, 8)),
    ("1.250 / -2", Fraction(-5, 8)),
    (r"1{,}234.00", Fraction(1234)),
    (r"\frac{1}{0}", None),
    (r"\frac{\sqrt{4}}{2}", None),
    ("1, 2", None),
    ("1 2", None),
    ("2 + 3", None),
    ("1e9", None),
    ("0.125 kg", None),
    ("1" * 257, None),
])
def test_exact_scalar_literals(literal, expected):
    assert panel.parse_math_answer(literal) == expected


def test_math_uses_last_balanced_box_and_no_prose_guesses():
    assert panel.last_boxed(r"\boxed{1}, \boxed {\frac{2}{4}} and \boxed{unfinished") == r"\frac{2}{4}"
    assert panel.last_boxed(r"\boxed{\{\text{a{b}}\}}") == r"\{\text{a{b}}\}"
    assert panel.last_boxed(r"escaped \\boxed{2} \boxed{3}") == "3"
    assert panel.score_math(r"\boxed{0} then \boxed{\frac{2}{4}}", "1/2")
    assert panel.score_math("work\nFinal answer: $0.50$", "1/2")
    assert not panel.score_math(r"\boxed{1/2} then \boxed{1,2}", "1/2")
    assert not panel.score_math("there are 2 ways", "2")
    with pytest.raises(ValueError, match="invalid math label"):
        panel.score_math("2", "2 or 3")


def _wire(raw):
    return base64.b64encode(zlib.compress(raw)).decode()


def _string_envelope(text, *, frame):
    data = text.encode()
    atom = (b"\x8c" + bytes([len(data)]) if len(data) <= 255 else b"X" + len(data).to_bytes(4, "little"))
    body = atom + data + b"\x94."
    return b"\x80\x04" + (b"\x95" + len(body).to_bytes(8, "little") if frame else b"") + body


def _case(stdin, stdout):
    return {"input": stdin, "output": stdout, "testtype": "stdin"}


@pytest.mark.parametrize("frame,padding", [(True, 0), (True, 512), (False, 65536)])
def test_private_wire_is_only_a_json_string(frame, padding):
    raw = json.dumps([_case("7\n", "4\n")]) + " " * padding
    assert panel._case_rows(_wire(_string_envelope(raw, frame=frame)), private=True) == [{"input": "7\n", "output": "4\n"}]
    assert panel._case_rows(raw, private=True) == [{"input": "7\n", "output": "4\n"}]


def test_private_wire_rejects_extra_ops_trailing_streams_and_excess_data(monkeypatch):
    good = _string_envelope(json.dumps([_case("0", "1")]), frame=True)
    # GLOBAL/REDUCE, a valid string followed by additional opcodes, and a wrong frame length.
    for raw in (b"\x80\x04cbuiltins\nprint\n)R.", good + b")R.", good[:3] + b"\x00" * 8 + good[11:]):
        with pytest.raises(ValueError, match="private case"):
            panel._case_rows(_wire(raw), private=True)
    with pytest.raises(ValueError, match="one complete zlib stream"):
        panel._case_rows(base64.b64encode(zlib.compress(good) * 2).decode(), private=True)
    monkeypatch.setattr(panel, "_MAX_CASE_JSON_BYTES", len(good) - 1)
    with pytest.raises(ValueError, match="exceeds limit"):
        panel._case_rows(_wire(good), private=True)


def _code_row(question_id, day, *, question=None, hidden=None):
    return {"platform": "atcoder", "question_id": question_id,
            "question_content": question if question is not None else f"Compute a value for code {question_id}.",
            "contest_date": day, "difficulty": "medium", "starter_code": "", "metadata": "{}",
            "public_test_cases": json.dumps([_case("0 1", "1")]),
            "private_test_cases": json.dumps(hidden if hidden is not None else [_case(str(i), str(i + 1)) for i in range(1, 21)])}


def test_code_eligibility_hidden_only_and_literal_stdout_comparison():
    rejected = Counter()
    hidden = [_case("0\n 1", "1"), _case(" \n", "1"), _case("90", "\n"), _case("1 " * 40000, "1")]
    hidden += [_case(f"{i}\n", str(i + 1)) for i in range(1, 24)]
    hidden += [_case("1  \r\n", " 2 \n")]
    row = _code_row("synthetic", "2024-10-01T01:00:00+02:00", hidden=hidden)
    item = panel._code_item(row, rejected)
    assert item is not None and item.pool == "train"  # UTC, not local midnight.
    assert item.label is not None and "cases" in item.label
    assert item.label["case_source"] == "livecodebench_private"
    cases = item.label["cases"]
    assert len(cases) == panel.CODE_MAX_CASES
    assert all(case["input"].strip().isdigit() and case["output"].strip() for case in cases)
    assert cases == panel._code_cases(row["public_test_cases"], json.dumps(hidden[:-1]))
    outputs = [f" \t{case['output']}\r\n" for case in cases]
    assert panel.score_code_outputs(outputs, cases)
    assert not panel.score_code_outputs(outputs[:-1], cases)
    assert not panel.score_code_outputs(outputs[::-1], cases)
    assert not panel.score_code_outputs([], [])
    assert panel.score_stdout("01  2.0", "1 2")
    assert not panel.score_stdout("1\n2", "1 2")
    assert not panel.score_stdout("0.99999", "1")

    short = panel._code_item(_code_row("short", "2024-10-02", hidden=hidden[:4] + hidden[4:11]), rejected)
    assert short is not None and short.label is None  # Seven admissible hidden inputs; public cannot fill the gap.
    special = panel._code_item(_code_row("special", "2024-10-02", question="Print any valid ordering."), rejected)
    assert special is not None and special.label is None
    assert rejected == {"code/calibration/insufficient_hidden_cases": 1, "code/calibration/not_fixed_stdout": 1}
    with pytest.raises(ValueError, match="conflicting stdout"):
        panel._code_cases(row["public_test_cases"], hidden + [_case("1", "0")])


def test_question_size_gate_uses_utf8_before_gold(monkeypatch):
    monkeypatch.setattr(panel, "QUESTION_MAX_UTF8_BYTES", 20)
    question = "é" * 11
    rejected = Counter()
    math_train = next(s for s in panel.SOURCES if s.component == "math_train")
    math = panel._math_item({"problem": question, "type": "Algebra", "level": "Level 5"}, math_train, 0, rejected)
    code = panel._code_item({"platform": "atcoder", "question_id": "long", "difficulty": "medium",
                             "contest_date": "2025-02-01", "question_content": question}, rejected)
    assert math.label is None and code is not None and code.label is None
    assert math.question == code.question == question
    assert rejected == {"math/math_dev/question_too_long": 1, "code/test/question_too_long": 1}


def _jsonl(rows):
    return b"".join((json.dumps(row) + "\n").encode() for row in rows)


def test_full_synthetic_panel_split_contract_and_pinned_bytes(monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    train = [{"problem": f"Compute MATH train problem {i}.", "type": "Algebra",
              "level": f"Level {4 + i % 2}", "solution": r"\boxed{0.5}"} for i in range(50)]
    parquet = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(train), parquet)
    math_test = [{"unique_id": f"test/algebra/{i}.json", "problem": f"Compute MATH test problem {i}.",
                  "subject": "Algebra", "level": 5, "answer": r"\frac12"} for i in range(32)]
    math_test.append({**math_test[0], "unique_id": "test/algebra/exclude.json", "level": 3,
                      "problem": "COMPUTE   MATH TRAIN PROBLEM 1."})
    # An ineligible heldout row still blocks leakage from the official train source.
    code = [_code_row(f"{split}-{i}", day) for split, day, count in (
        ("train", "2024-09-30", 24), ("calibration", "2024-10-01", 24), ("test", "2025-02-01", 32),
    ) for i in range(count)]
    code.extend([_code_row("dup-old", "2024-09-01", question="Duplicate coding task."),
                 _code_row("dup-new", "2025-03-01", question="DUＰLICATE CODING TASK.")])
    data = {"math_train": parquet.getvalue().to_pybytes(), "math_test": _jsonl(math_test), "code": _jsonl(code)}
    paths: tuple[tuple[Literal["math_train", "math_test", "code"], str], ...] = (
        ("math_train", "algebra/train.parquet"), ("math_test", "test.jsonl"), ("code", "test3.jsonl"),
    )
    sources = tuple(panel.Source(component, "stub/repo", "0" * 40, path, len(data[component]),
                                 hashlib.sha256(data[component]).hexdigest()) for component, path in paths)
    monkeypatch.setattr(panel, "SOURCES", sources)

    def open_source(source):
        return BytesIO(data[source.component])

    result = panel.build_panel(open_source)
    assert panel.build_panel(open_source) == result
    assert [entry["sha256"] for entry in result.manifest["sources"]] == [s.expected_sha256 for s in sources]
    ids = set()
    for split, count in panel.COUNTS.items():
        questions = result.questions[split]
        assert Counter(row["domain"] for row in questions) == {"math": count, "code": count}
        assert all(set(row) == {"id", "domain", "split", "question"} and row["split"] == split for row in questions)
        assert [row["id"] for row in questions] == result.manifest["splits"][split]["ids"]
        assert {row["id"] for row in questions} == result.labels[split].keys()
        for domain in panel.DOMAINS:
            texts = [row["question"] for row in questions if row["domain"] == domain]
            assert result.manifest["splits"][split]["question_lengths"][domain] == {
                "max_utf8_bytes": max(len(text.encode()) for text in texts), "max_chars": max(map(len, texts)),
            }
        for row in questions:
            assert row["id"] not in ids
            ids.add(row["id"])
            if row["domain"] == "math":
                assert result.labels[split][row["id"]] == {"answer": "1/2"}
                assert (split == "test") == row["id"].startswith("math:math500:")
        if split == "calibration":
            assert result.manifest["splits"][split]["development_probe_ids"] == {
                domain: [row["id"] for row in questions if row["domain"] == domain][:8] for domain in panel.DOMAINS
            }
    assert "math:hendrycks:algebra:1" not in ids
    assert ids.isdisjoint({"code:atcoder:dup-old", "code:atcoder:dup-new"})
    assert result.manifest["exclusions"]["math/math_dev/cross_split_question"] == 1

    # Length-preserving tampering, still valid JSON, cannot publish a panel.
    data["code"] = data["code"].replace(b"Compute", b"Compare", 1)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        panel.build_panel(open_source)


def test_quota_and_conflicting_id_fail_explicitly():
    with pytest.raises(ValueError, match="train quota 24 per domain not met"):
        panel._choose([], Counter(), panel.COUNTS)
    row = panel._code_item(_code_row("same", "2024-09-30"), Counter())
    changed = panel._code_item(_code_row("same", "2024-10-01"), Counter())
    assert row is not None and changed is not None
    with pytest.raises(ValueError, match="conflicting rows for source ID"):
        panel._eligible([row, changed], Counter())
