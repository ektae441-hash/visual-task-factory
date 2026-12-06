"""Statistics, auto-written findings and the single-file HTML report.

Every sentence in FINDINGS is computed from the results; nothing is hand-written about a model.
"""
import base64
import html
import math
import os

import numpy as np


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}%"


def level_table(df):
    rows = []
    for lv, g in df.groupby("level"):
        k, n = int(g["Q_ok"].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({"level": int(lv), "n": n, "acc": k / n, "lo": lo, "hi": hi,
                     "perception": float(g["A_ok"].mean()), "text": float(g["C_ok"].mean()),
                     "pair": float(g["pair_consistent"].mean())})
    return rows


def findings(df, model_name, hunt_level, sweep_level):
    """Plain-language findings computed from the data."""
    out = []
    easy, hard = df[df["level"] <= 3], df[df["level"] >= 8]
    if len(easy) and len(hard):
        out.append(f"Main-task accuracy is {pct(easy['Q_ok'].mean())} on easy charts (levels 1-3, "
                   f"n={len(easy)}) and {pct(hard['Q_ok'].mean())} on hard charts (levels 8-10, n={len(hard)}).")
        out.append(f"Reading every bar value correctly (perception probe) succeeds on "
                   f"{pct(easy['A_ok'].mean())} of easy and {pct(hard['A_ok'].mean())} of hard charts.")
        out.append(f"The same questions asked on a clean text table are answered correctly "
                   f"{pct(df['C_ok'].mean())} of the time, so the table-vs-image gap shows what vision "
                   f"adds to the difficulty.")
    fails = df[df["cause"] != "ok"]
    if len(fails):
        vc = fails["cause"].value_counts()
        parts = [f"{c.replace('_', ' ')} {pct(v / len(fails))}" for c, v in vc.items()]
        out.append(f"Of {len(fails)} failures, the diagnosed causes are: " + ", ".join(parts) + ".")
    qt = df.groupby("qtype")["Q_ok"].mean().sort_values()
    if len(qt) > 1:
        out.append(f"Hardest question type: {qt.index[0]} ({pct(qt.iloc[0])}); "
                   f"easiest: {qt.index[-1]} ({pct(qt.iloc[-1])}).")
    if hunt_level or sweep_level:
        out.append(f"Accuracy first drops below 75% at difficulty level {sweep_level} (sweep) / "
                   f"{hunt_level} (binary search).")
    return out


def _img_b64(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def write_report(out_dir, summary, rows, finds, samples, model_name):
    css = ("body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;"
           "color:#1a1a1a;line-height:1.5}h1{margin-bottom:0}h2{margin-top:32px;border-bottom:1px solid #ddd}"
           "table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ddd;padding:5px 8px;"
           "text-align:right}th{background:#f4f4f4}.k{display:flex;gap:12px;flex-wrap:wrap}"
           ".k div{background:#f4f6fb;border-radius:8px;padding:10px 14px;min-width:150px}"
           ".k b{display:block;font-size:22px}img{max-width:100%}.g{display:grid;grid-template-columns:repeat("
           "auto-fill,minmax(300px,1fr));gap:14px}.c{border:1px solid #ddd;border-radius:8px;padding:8px;"
           "font-size:13px}.warn{background:#fff6e5;border-left:4px solid #e0a000;padding:8px 12px}")
    h = [f"<!doctype html><meta charset=utf-8><title>Visual Task Factory report</title><style>{css}</style>"]
    h.append(f"<h1>Visual Task Factory: AI Failure Doctor</h1><p>Model evaluated: <b>{html.escape(model_name)}</b></p>")
    if "mock" in model_name:
        h.append("<p class=warn><b>Simulated model.</b> These numbers test the pipeline and are NOT results of a "
                 "real AI model.</p>")
    k = summary
    h.append("<div class=k>"
             f"<div><b>{k['charts_evaluated']}</b>verified charts evaluated</div>"
             f"<div><b>{pct(k['verifier_pass_rate'])}</b>tasks passing independent pixel check</div>"
             f"<div><b>{k['variation']['distinct_bar_counts']}</b>distinct bar counts</div>"
             f"<div><b>{len(k['question_type_mix'])}</b>question types</div></div>")
    h.append("<h2>Key findings (computed from the data)</h2><ul>" +
             "".join(f"<li>{html.escape(f)}</li>" for f in finds) + "</ul>")
    h.append("<h2>Weakness map</h2>")
    for name in ("weakness_map.png", "question_type_map.png", "accuracy_ci.png"):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            h.append(f"<img src='{_img_b64(p)}' alt='{name}'>")
    h.append("<h2>Accuracy by difficulty level (95% Wilson interval)</h2><table><tr><th>Level</th><th>n</th>"
             "<th>Main task</th><th>95% CI</th><th>Perception</th><th>Text-only</th><th>Twin pairs</th></tr>")
    for r in rows:
        h.append(f"<tr><td>{r['level']}</td><td>{r['n']}</td><td>{pct(r['acc'])}</td>"
                 f"<td>{pct(r['lo'])} to {pct(r['hi'])}</td><td>{pct(r['perception'])}</td>"
                 f"<td>{pct(r['text'])}</td><td>{pct(r['pair'])}</td></tr>")
    h.append("</table><h2>Sample tasks</h2><div class=g>")
    for s in samples:
        h.append(f"<div class=c><img src='{_img_b64(os.path.join(out_dir, s['image']))}'>"
                 f"<br>Level {s['level']}: {html.escape(s['question'])}<br>"
                 f"Correct: <b>{html.escape(str(s['correct_answer']))}</b> | Model: "
                 f"<b>{html.escape(str(s['model_answer']))}</b><br>Diagnosis: {html.escape(s['diagnosis'])}</div>")
    h.append("</div><h2>Method limits</h2><ul>"
             "<li>Bar charts only.</li>"
             "<li>The pixel verifier is blind to the generator but assumes y-axis ticks 20 units apart.</li>"
             "<li>'shortcut guess' means the answer did not change when the chart changed; it is evidence "
             "of insensitivity, not proof of memorisation.</li>"
             "<li>Yes/No questions have a 50% guess baseline.</li></ul>")
    with open(os.path.join(out_dir, "report.html"), "w") as f:
        f.write("".join(h))
    with open(os.path.join(out_dir, "FINDINGS.md"), "w") as f:
        f.write(f"# Findings ({model_name})\n\n" + "\n".join(f"- {x}" for x in finds) + "\n")


def ci_plot(rows, path, model_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = [r["level"] for r in rows]
    acc = np.array([r["acc"] for r in rows])
    lo = np.array([r["lo"] for r in rows])
    hi = np.array([r["hi"] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(lv, acc, marker="o", color="#1f4e79", label="main task accuracy")
    ax.fill_between(lv, lo, hi, alpha=0.2, color="#1f4e79", label="95% interval")
    ax.axhline(0.75, ls="--", color="#999", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Difficulty level")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Where does accuracy break? ({model_name})")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
