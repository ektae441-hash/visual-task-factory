"""Prompts, answer parsing and the failure-diagnosis rules.

Probe A    (image): read every bar value                  -> PERCEPTION
Probe Q    (image): the question (tallest, count, ...)    -> the real task
Probe C    (text) : same data as a table, same question   -> pure REASONING
Twin Q     (image): two bars swapped, answer changes      -> SHORTCUT / guessing
"""
import json
import re

from .questions import question_text

A_PROMPT = ("This image is a bar chart with {n} bars. The bar labels from left to right are: "
            "{labels}. Estimate the y-axis value of every bar. "
            "Reply ONLY with JSON like {{\"Label\": 12.5, ...}}.")

A_TOL = 6.0  # a reading is "perceptually fine" if every bar is within 6 axis units (axis max 110)


def prompt_a(gt):
    return A_PROMPT.format(n=len(gt["labels"]), labels=", ".join(gt["labels"]))


def image_prompt(labels, q):
    return (f"This image is a bar chart. The bar labels from left to right are: "
            f"{', '.join(labels)}. {question_text(q)}")


def text_prompt(labels, values, q):
    table = "\n".join(f"{l}: {v:g}" for l, v in zip(labels, values))
    return f"Here is a table of values:\n{table}\n{question_text(q)}"


def parse_values(text, labels):
    """Return {label: float} or None if the answer cannot be parsed."""
    if not text:
        return None
    try:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            d = json.loads(m.group(0))
            return {k: float(v) for k, v in d.items()}
    except Exception:
        pass
    out = {}
    for l in labels:
        m = re.search(re.escape(l) + r"\W+(-?\d+(?:\.\d+)?)", text)
        if m:
            out[l] = float(m.group(1))
    return out or None


def score_a(pred, gt):
    if not pred:
        return False, None
    errs = [abs(pred.get(l, 1e9) - v) for l, v in zip(gt["labels"], gt["values"])]
    return max(errs) <= A_TOL, round(sum(errs) / len(errs), 2)


def diagnose(a_ok, q_ok, c_ok, same_as_twin):
    """Failure cause. 'ok' when the main task is right.

    shortcut_guess = answer did not change although the chart changed (the model is not
    looking at the bars). Note: a model that cannot read the bars at all can look the
    same, so this label means "insensitive to the change", not proof of memorisation.
    """
    if q_ok:
        return "ok"
    if same_as_twin:
        return "shortcut_guess"
    if not a_ok:
        return "perception_fail"
    if c_ok:
        return "visual_reasoning_fail"
    return "reasoning_fail"
