"""Question types with exact answers.

Every answer is computed by ONE function (answer_from_values). The same function is
applied to the true values and to the values re-measured from the rendered pixels, so a
task is kept only if an independent reading of the image gives the same answer.
"""
import re

from .verify import read_values_blind

QTYPES = ["tallest", "shortest", "second_tallest", "count_above", "compare"]
LABEL_Q = {"tallest", "shortest", "second_tallest"}

_TEXT = {
    "tallest": "Which bar is the tallest? Reply ONLY with the exact label.",
    "shortest": "Which bar is the shortest? Reply ONLY with the exact label.",
    "second_tallest": "Which bar is the second tallest? Reply ONLY with the exact label.",
}


def question_text(q):
    t = q["type"]
    if t == "count_above":
        return f"How many bars have a value above {q['threshold']}? Reply ONLY with a whole number."
    if t == "compare":
        return f"Is the bar '{q['a']}' taller than the bar '{q['b']}'? Reply ONLY with Yes or No."
    return _TEXT[t]


def answer_from_values(q, labels, values):
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    t = q["type"]
    if t == "tallest":
        return labels[order[0]]
    if t == "shortest":
        return labels[order[-1]]
    if t == "second_tallest":
        return labels[order[1]]
    if t == "count_above":
        return str(sum(v > q["threshold"] for v in values))
    if t == "compare":
        return "yes" if values[labels.index(q["a"])] > values[labels.index(q["b"])] else "no"
    raise ValueError(t)


def make_question(qtype, labels, values, rng):
    """Build a question only if it is unambiguous (clear gaps). Returns dict or None."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i], reverse=True)
    v = [values[i] for i in order]  # descending
    if qtype == "tallest":
        return {"type": qtype} if v[0] - v[1] >= 2 else None
    if qtype == "shortest":
        return {"type": qtype} if v[-2] - v[-1] >= 2 else None
    if qtype == "second_tallest":
        return {"type": qtype} if n >= 3 and v[0] - v[1] >= 2 and v[1] - v[2] >= 2 else None
    if qtype == "count_above":
        asc = sorted(values)
        gaps = [(asc[i + 1] - asc[i], (asc[i] + asc[i + 1]) / 2) for i in range(n - 1)]
        good = [m for g, m in gaps if g >= 6]
        if not good:
            return None
        thr = int(round(rng.choice(good)))
        if min(abs(x - thr) for x in values) < 2.5:
            return None
        return {"type": qtype, "threshold": thr}
    if qtype == "compare":
        for _ in range(30):
            i, j = rng.sample(range(n), 2)
            if abs(values[i] - values[j]) >= 6:
                return {"type": qtype, "a": labels[i], "b": labels[j]}
        return None
    raise ValueError(qtype)


def twin_values(q, labels, values):
    """Same chart with two bars swapped so that the correct answer CHANGES (None = not applicable)."""
    v = list(values)
    order = sorted(range(len(v)), key=lambda i: v[i], reverse=True)
    t = q["type"]
    if t in ("tallest", "second_tallest"):
        i, j = order[0], order[1]
    elif t == "shortest":
        i, j = order[-1], order[-2]
    elif t == "compare":
        i, j = labels.index(q["a"]), labels.index(q["b"])
    else:
        return None
    v[i], v[j] = v[j], v[i]
    return v


def parse_answer(q, text, labels):
    """Normalise a model reply to the same format as answer_from_values (None if unparseable)."""
    if not text:
        return None
    t = q["type"]
    low = text.lower()
    if t in LABEL_Q:
        best, pos = None, 10 ** 9
        for l in labels:
            i = low.find(l.lower())
            if i != -1 and i < pos:
                best, pos = l, i
        return best
    if t == "count_above":
        m = re.search(r"\d+", text)
        return str(int(m.group(0))) if m else None
    m = re.search(r"\b(yes|no)\b", low)
    return m.group(1) if m else None


def verify_question(gt, q, tol=2.5):
    """Independent check: re-measure the bars from the pixels ALONE (blind reader, no generator
    geometry) and recompute the answer. Unreadable charts are rejected, never guessed."""
    px = read_values_blind(gt["image"], len(gt["labels"]))
    if px is None:
        return {"verified": False, "reason": "reader_failed"}
    err = max(abs(a - b) for a, b in zip(px, gt["values"]))
    agree = answer_from_values(q, gt["labels"], px) == answer_from_values(q, gt["labels"], gt["values"])
    return {"pixel_values": px, "max_abs_err": round(float(err), 2),
            "answer_agrees": agree, "verified": bool(err <= tol and agree)}
