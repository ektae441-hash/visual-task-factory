"""Visual Task Factory - end-to-end pipeline.

  python run_pipeline.py --model mock --per-level 20 --out results
  export GEMINI_API_KEY=...            # free key: aistudio.google.com
  python run_pipeline.py --list-models # confirm the model name your key can use
  python run_pipeline.py --model gemini --gemini-model gemini-2.5-flash --per-level 12 --out results_gemini

Steps: generate charts -> build an unambiguous question -> verify the answer from pixels ->
ask the model (A: read values, Q: the question, C: same data as text, twin: changed chart) ->
diagnose failures -> find the failure level -> write results, summary, maps and samples.
An interrupted Gemini run can simply be started again: answered calls come from the cache.
"""
import argparse
import json
import os
import random
import shutil
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vtf.generator import generate, MAX_LEVEL
from vtf.models import MockModel, GeminiModel, list_gemini_models
from vtf.probes import prompt_a, image_prompt, text_prompt, parse_values, score_a, diagnose
from vtf.questions import (QTYPES, make_question, twin_values, answer_from_values,
                           parse_answer, question_text, verify_question)
from vtf.report import level_table, findings, write_report, ci_plot

CAUSES = ["perception_fail", "visual_reasoning_fail", "reasoning_fail", "shortcut_guess"]
BUCKETS = {"easy 1-3": (1, 3), "medium 4-7": (4, 7), "hard 8-10": (8, 10)}


def run_one(model, level, seed, img_dir):
    base = os.path.join(img_dir, f"L{level:02d}_{seed}")
    gt = generate(level, seed, base + ".png")
    labels, values = gt["labels"], gt["values"]
    rng = random.Random(seed * 7 + 1)
    q = None
    for k in range(len(QTYPES)):  # rotate through question types; skip ambiguous ones
        q = make_question(QTYPES[(seed + k) % len(QTYPES)], labels, values, rng)
        if q:
            break
    if q is None:
        return {"status": "rejected", "reason": "no_unambiguous_question", "level": level}
    truth = answer_from_values(q, labels, values)
    ver = verify_question(gt, q)
    if not ver["verified"]:
        return {"status": "rejected", "reason": ver.get("reason") or "pixel_check", "level": level}

    tv = twin_values(q, labels, values)
    twin = None
    if tv is not None:
        twin = generate(level, seed, base + "_twin.png", values=tv, labels=labels, style_seed=seed)
        if not verify_question(twin, q)["verified"]:
            twin = None

    meta = {"level": level, "labels": labels, "values": values, "q": q}
    outs = {
        "A": model.ask(prompt_a(gt), gt["image"], dict(meta, probe="A")),
        "Q": model.ask(image_prompt(labels, q), gt["image"], dict(meta, probe="Q_img")),
        "C": model.ask(text_prompt(labels, values, q), None, dict(meta, probe="Q_txt")),
    }
    if twin:
        outs["T"] = model.ask(image_prompt(labels, q), twin["image"],
                              dict(meta, values=tv, probe="Q_img"))
    if any(v is None for v in outs.values()):
        return {"status": "api_failed"}

    a_ok, a_err = score_a(parse_values(outs["A"], labels), gt)
    ans_q = parse_answer(q, outs["Q"], labels)
    ans_c = parse_answer(q, outs["C"], labels)
    q_ok, c_ok = ans_q == truth, ans_c == truth
    if twin:
        ans_t = parse_answer(q, outs["T"], labels)
        twin_ok = ans_t == answer_from_values(q, labels, tv)
        same = ans_q is not None and ans_q == ans_t
        pair = float(q_ok and twin_ok)
    else:
        twin_ok, same, pair = np.nan, False, np.nan
    return {
        "status": "ok", "level": level, "seed": seed, "n_bars": len(labels), "qtype": q["type"],
        "question": question_text(q), "truth": truth, "model_answer": ans_q,
        "pixel_max_err": ver["max_abs_err"], "A_ok": a_ok,
        "A_mean_err": a_err if a_err is not None else np.nan,
        "Q_ok": q_ok, "Q_parsed": ans_q is not None, "C_ok": c_ok,
        "twin_ok": twin_ok, "same_as_twin": same, "pair_consistent": pair,
        "cause": diagnose(a_ok, q_ok, c_ok, same), "image": gt["image"],
    }


def hunt_failure_point(model, img_dir, k, threshold=0.75):
    """Binary-search the first level where main-task accuracy < threshold.
    Uses the same seeds as the sweep, so a cached model re-uses its answers (no extra API calls)."""
    cache, lo, hi = {}, 1, MAX_LEVEL

    def acc(level):
        if level not in cache:
            rows = [r for r in (run_one(model, level, level * 1000 + i, img_dir) for i in range(k))
                    if r["status"] == "ok"]
            cache[level] = float(np.mean([r["Q_ok"] for r in rows])) if rows else float("nan")
        return cache[level]

    found = None
    if acc(MAX_LEVEL) < threshold:
        while lo < hi:
            mid = (lo + hi) // 2
            if acc(mid) < threshold:
                hi = mid
            else:
                lo = mid + 1
        found = lo
    return {"failure_level": found, "threshold": threshold,
            "levels_tested": {str(l): round(v, 3) for l, v in sorted(cache.items())},
            "note": "binary search assumes accuracy falls roughly monotonically with level"}


def weakness_map(df, path, model_name):
    lv = list(range(1, MAX_LEVEL + 1))
    rows = {
        "Perception (A: read values)": df.groupby("level")["A_ok"].mean(),
        "Main task (Q: the question)": df.groupby("level")["Q_ok"].mean(),
        "Text-only reasoning (C)": df.groupby("level")["C_ok"].mean(),
        "Pair consistency (twin)": df.groupby("level")["pair_consistent"].mean(),
    }
    mat = np.array([[rows[r].get(l, np.nan) for l in lv] for r in rows], dtype=float)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [1.1, 1]})
    im = ax1.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax1.set_xticks(range(len(lv)), lv)
    ax1.set_yticks(range(len(rows)), list(rows))
    ax1.set_xlabel("Difficulty level")
    ax1.set_title(f"Weakness Map - accuracy by probe and difficulty ({model_name})")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax1.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax1, fraction=0.025)
    fails = df[df["cause"] != "ok"]
    ct = pd.crosstab(fails["level"], fails["cause"]).reindex(index=lv, columns=CAUSES, fill_value=0)
    ct.plot(kind="bar", stacked=True, ax=ax2, color=["#d62728", "#ff7f0e", "#9467bd", "#7f7f7f"])
    ax2.set_ylabel("Number of failed charts")
    ax2.set_xlabel("Difficulty level")
    ax2.set_title("WHY the model failed (diagnosed cause)")
    ax2.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def qtype_map(df, path, model_name):
    mat = np.full((len(QTYPES), len(BUCKETS)), np.nan)
    cnt = np.zeros_like(mat, dtype=int)
    for i, qt in enumerate(QTYPES):
        for j, (lo, hi) in enumerate(BUCKETS.values()):
            sub = df[(df["qtype"] == qt) & df["level"].between(lo, hi)]
            if len(sub):
                mat[i, j], cnt[i, j] = sub["Q_ok"].mean(), len(sub)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(BUCKETS)), list(BUCKETS))
    ax.set_yticks(range(len(QTYPES)), QTYPES)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}\n(n={cnt[i, j]})", ha="center", va="center", fontsize=8)
    ax.set_title(f"Accuracy by question type and difficulty ({model_name})")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mock", "gemini"], default="mock")
    ap.add_argument("--gemini-model", default="gemini-2.5-flash")
    ap.add_argument("--rpm", type=int, default=12, help="max Gemini requests per minute")
    ap.add_argument("--per-level", type=int, default=20)
    ap.add_argument("--out", default="results")
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        print("\n".join(list_gemini_models()))
        return

    os.makedirs(args.out, exist_ok=True)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    model = (MockModel() if args.model == "mock" else
             GeminiModel(args.gemini_model, rpm=args.rpm,
                         cache_path=os.path.join(args.out, "llm_cache.jsonl")))

    rows, rejected, api_failed, rej_by_level = [], Counter(), 0, Counter()
    for level in range(1, MAX_LEVEL + 1):
        for i in range(args.per_level):
            r = run_one(model, level, level * 1000 + i, img_dir)
            if r["status"] == "ok":
                rows.append(r)
            elif r["status"] == "rejected":
                rejected[r["reason"]] += 1
                rej_by_level[level] += 1
            else:
                api_failed += 1
        print(f"level {level}: done ({len(rows)} charts so far, {api_failed} api failures)", flush=True)
    if not rows:
        raise SystemExit("No chart was evaluated (all API calls failed?). Check key/model with --list-models.")

    df = pd.DataFrame(rows)
    df.drop(columns=["image", "status"]).to_csv(os.path.join(args.out, "results.csv"), index=False)
    hunt = hunt_failure_point(model, img_dir, args.per_level)
    weakness_map(df, os.path.join(args.out, "weakness_map.png"), model.name)
    qtype_map(df, os.path.join(args.out, "question_type_map.png"), model.name)
    rows_t = level_table(df)
    ci_plot(rows_t, os.path.join(args.out, "accuracy_ci.png"), model.name)

    sdir = os.path.join(args.out, "samples")
    shutil.rmtree(sdir, ignore_errors=True)
    os.makedirs(sdir)
    samples = []
    for level in (1, 4, 7, 10):
        for r in df[df["level"] == level].head(2).to_dict("records"):
            dst = os.path.join(sdir, os.path.basename(r["image"]))
            shutil.copy(r["image"], dst)
            samples.append({"image": os.path.relpath(dst, args.out), "level": level,
                            "question": r["question"], "correct_answer": r["truth"],
                            "model_answer": r["model_answer"], "diagnosis": r["cause"]})
    with open(os.path.join(sdir, "samples.json"), "w") as f:
        json.dump(samples, f, indent=1)

    by_level = df.groupby("level").agg(
        n=("Q_ok", "size"), perception=("A_ok", "mean"), main_task=("Q_ok", "mean"),
        text_reasoning=("C_ok", "mean"), pair_consistency=("pair_consistent", "mean")).round(3)
    sweep_first_below = next((int(l) for l, v in by_level["main_task"].items() if v < 0.75), None)
    rho_q, p_q = spearmanr(df["level"], df["Q_ok"].astype(float))
    d2 = df.dropna(subset=["A_mean_err"])
    rho_a, p_a = spearmanr(d2["level"], d2["A_mean_err"])
    total = len(df) + sum(rejected.values())
    summary = {
        "model": model.name,
        "charts_evaluated": len(df), "api_failures_skipped": api_failed,
        "tasks_rejected_by_verifier": dict(rejected),
        "verifier_pass_rate": round(len(df) / total, 4) if total else None,
        "verifier_pass_rate_by_level": {
            str(l): round(int((df["level"] == l).sum()) / max(1, int((df["level"] == l).sum()) + rej_by_level[l]), 3)
            for l in range(1, MAX_LEVEL + 1)},
        "verifier_type": "blind pixel reader (axis, ticks and bars found from the image alone)",
        "question_type_mix": df["qtype"].value_counts().to_dict(),
        "variation": {"distinct_bar_counts": int(df["n_bars"].nunique()),
                      "distinct_question_texts": int(df["question"].nunique())},
        "difficulty_is_meaningful": {
            "spearman_level_vs_main_task_correct": [None if np.isnan(rho_q) else round(float(rho_q), 3),
                                                    None if np.isnan(p_q) else float(p_q)],
            "spearman_level_vs_reading_error": [None if np.isnan(rho_a) else round(float(rho_a), 3),
                                                None if np.isnan(p_a) else float(p_a)],
            "meaning": "negative rho on the first / positive on the second = higher level really is harder"},
        "failure_level_binary_search": hunt,
        "failure_level_from_sweep": sweep_first_below,
        "failure_causes": df[df["cause"] != "ok"]["cause"].value_counts().to_dict(),
        "unparsed_main_answers": int((~df["Q_parsed"]).sum()),
        "by_level": by_level.reset_index().to_dict("records"),
    }
    finds = findings(df, model.name, hunt["failure_level"], sweep_first_below)
    summary["findings"] = finds
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write_report(args.out, summary, rows_t, finds, samples, model.name)
    if not args.keep_images:
        shutil.rmtree(img_dir, ignore_errors=True)
    print(by_level.to_string())
    print("failure level (search / sweep):", hunt["failure_level"], "/", sweep_first_below)
    print("causes:", summary["failure_causes"], "| verifier pass rate:", summary["verifier_pass_rate"])


if __name__ == "__main__":
    main()
