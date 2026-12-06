"""Run:  python3 tests/test_vtf.py   (or: pytest tests)"""
import hashlib
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vtf.generator import generate  # noqa: E402
from vtf.questions import (QTYPES, make_question, twin_values, answer_from_values,  # noqa: E402
                           parse_answer, verify_question)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_reproducible():
    d = tempfile.mkdtemp()
    for level in (1, 5, 10):
        a = generate(level, 123, f"{d}/a{level}.png")
        b = generate(level, 123, f"{d}/b{level}.png")
        assert a["values"] == b["values"] and a["labels"] == b["labels"]
        assert _sha(a["image"]) == _sha(b["image"]), "same (level, seed) must give identical image bytes"


def test_answer_logic_by_hand():
    labels, values = ["A", "B", "C", "D"], [10.0, 40.0, 30.0, 20.0]
    assert answer_from_values({"type": "tallest"}, labels, values) == "B"
    assert answer_from_values({"type": "shortest"}, labels, values) == "A"
    assert answer_from_values({"type": "second_tallest"}, labels, values) == "C"
    assert answer_from_values({"type": "count_above", "threshold": 25}, labels, values) == "2"
    assert answer_from_values({"type": "compare", "a": "D", "b": "C"}, labels, values) == "no"
    q = {"type": "count_above", "threshold": 25}
    assert parse_answer(q, "There are 02 bars.", labels) == "2"
    assert parse_answer({"type": "compare", "a": "A", "b": "B"}, "No, it is not.", labels) == "no"


def test_verifier_and_twins():
    d = tempfile.mkdtemp()
    made = ok = twins = 0
    for level in range(1, 11):
        for seed in range(10):
            gt = generate(level, 5000 + seed, f"{d}/g.png")
            rng = random.Random(seed)
            for qt in QTYPES:
                q = make_question(qt, gt["labels"], gt["values"], rng)
                if q is None:
                    continue
                made += 1
                ok += verify_question(gt, q)["verified"]
                tv = twin_values(q, gt["labels"], gt["values"])
                if tv is not None:
                    twins += 1
                    assert (answer_from_values(q, gt["labels"], tv)
                            != answer_from_values(q, gt["labels"], gt["values"])), (qt, "twin must change the answer")
    print(f"questions built: {made}, pixel-verified: {ok} ({ok / made:.1%}), twins checked: {twins}")
    assert ok / made >= 0.97


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
