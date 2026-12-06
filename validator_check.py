"""Validate the validator: how small a rendering bug can the pixel verifier catch?

We silently change one bar in the rendered image by `delta` axis units while keeping the recorded
(original) values, then ask the verifier whether it notices. Also: a swap of the two tallest bars
(the answer flips). Detection rate vs delta is the verifier's resolution.

  python validator_check.py            # writes validator_check.json
"""
import json
import random
import tempfile

from vtf.generator import generate, MAX_LEVEL
from vtf.questions import make_question, verify_question

DELTAS = [1, 2, 3, 5, 8, 15]
SEEDS_PER_LEVEL = 12


def main():
    d = tempfile.mkdtemp()
    hits = {x: [0, 0] for x in DELTAS}       # delta -> [detected, total]
    swap = [0, 0]
    clean = [0, 0]                           # unmodified charts wrongly rejected
    for level in range(1, MAX_LEVEL + 1):
        for s in range(SEEDS_PER_LEVEL):
            seed = 31000 + level * 100 + s
            rng = random.Random(seed)
            gt = generate(level, seed, f"{d}/good.png")
            q = make_question("tallest", gt["labels"], gt["values"], rng)
            if q is None:
                continue
            clean[1] += 1
            clean[0] += not verify_question(gt, q)["verified"]
            for delta in DELTAS:
                vals = list(gt["values"])
                i = rng.randrange(len(vals))
                vals[i] = vals[i] - delta if vals[i] - delta > 5 else vals[i] + delta
                bad = generate(level, seed, f"{d}/bad.png", values=vals, labels=gt["labels"], style_seed=seed)
                claim = dict(bad, values=gt["values"], labels=gt["labels"], tallest=gt["tallest"])  # recorded truth
                hits[delta][1] += 1
                hits[delta][0] += not verify_question(claim, q)["verified"]
            order = sorted(range(len(gt["values"])), key=lambda i: gt["values"][i], reverse=True)
            v = list(gt["values"])
            v[order[0]], v[order[1]] = v[order[1]], v[order[0]]
            sw = generate(level, seed, f"{d}/swap.png", values=v, labels=gt["labels"], style_seed=seed)
            claim = dict(sw, values=gt["values"], labels=gt["labels"], tallest=gt["tallest"])
            swap[1] += 1
            swap[0] += not verify_question(claim, q)["verified"]
    res = {"clean_charts_wrongly_rejected": f"{clean[0]}/{clean[1]}",
           "detection_rate_by_bar_error_in_axis_units": {str(k): round(v[0] / v[1], 3) for k, v in hits.items()},
           "answer_flip_by_swapping_top_two_detected": f"{swap[0]}/{swap[1]}",
           "note": "axis range is 0-110; tolerance is 2.5 units"}
    print(json.dumps(res, indent=1))
    with open("validator_check.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
