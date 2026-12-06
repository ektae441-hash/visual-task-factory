"""Compare several finished runs side by side.

  python compare_models.py results_gemini_flash results_gemini_pro
Writes comparison.png and comparison.md in the current folder.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vtf.report import wilson, pct


def main(dirs):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    md = ["# Model comparison\n", "| Model | charts | easy (1-3) | hard (8-10) | perception hard | main task overall |",
          "|---|---|---|---|---|---|"]
    for d in dirs:
        df = pd.read_csv(os.path.join(d, "results.csv"))
        name = json.load(open(os.path.join(d, "summary.json")))["model"]
        lv, acc, lo, hi = [], [], [], []
        for level, g in df.groupby("level"):
            k, n = int(g["Q_ok"].sum()), len(g)
            a, b = wilson(k, n)
            lv.append(level); acc.append(k / n); lo.append(a); hi.append(b)
        ax.plot(lv, acc, marker="o", label=name)
        ax.fill_between(lv, lo, hi, alpha=0.15)
        easy, hard = df[df.level <= 3], df[df.level >= 8]
        md.append(f"| {name} | {len(df)} | {pct(easy.Q_ok.mean())} | {pct(hard.Q_ok.mean())} | "
                  f"{pct(hard.A_ok.mean())} | {pct(df.Q_ok.mean())} |")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Difficulty level")
    ax.set_ylabel("Main-task accuracy")
    ax.set_title("Where each model breaks (95% intervals)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("comparison.png", dpi=130)
    open("comparison.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
