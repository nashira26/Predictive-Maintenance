"""Exploration summary: class balance, failure types and feature ranges.

Usage: python -m pm.eda --data data/ai4i2020.csv --out reports/eda.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pm.config import FAILURE_MODE_COLUMNS, NUMERIC_RAW, TARGET
from pm.data import load
from pm.features import add_engineered

MODE_NAMES = {
    "twf": "Tool wear failure",
    "hdf": "Heat dissipation failure",
    "pwf": "Power failure",
    "osf": "Overstrain failure",
    "rnf": "Random failure",
}


def summarise(df: pd.DataFrame, report) -> str:
    lines = ["# Data exploration (AI4I 2020)", ""]
    lines += [
        f"- Rows: {report.rows:,}",
        f"- Machine failures: {report.failures:,} ({report.failure_rate:.2%})",
        f"- Always predicting 'no failure' would be {1 - report.failure_rate:.2%} accurate "
        "and catch none of them, so accuracy is not used to judge models.",
    ]
    lines += [f"- {n}" for n in report.notes]

    lines += ["", "## Failure types", "", "| Failure type | Rows | Of which labelled machine_failure |", "| --- | --- | --- |"]
    for col in FAILURE_MODE_COLUMNS:
        n = int(df[col].sum())
        n_lab = int(((df[col] == 1) & (df[TARGET] == 1)).sum())
        lines.append(f"| {MODE_NAMES[col]} ({col.upper()}) | {n} | {n_lab} |")

    lines += ["", "## Failure rate by product type", "", "| Type | Rows | Failures | Rate |", "| --- | --- | --- | --- |"]
    for t, g in df.groupby("type", observed=True):
        lines.append(f"| {t} | {len(g):,} | {int(g[TARGET].sum())} | {g[TARGET].mean():.2%} |")

    eng = add_engineered(df)
    cols = NUMERIC_RAW + ["temp_diff_k", "power_w", "strain_nm_min"]
    lines += [
        "",
        "## Feature ranges",
        "",
        "| Feature | Min | Median | Max | Median (failures) | Median (no failure) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for c in cols:
        s = eng[c]
        f = eng.loc[eng[TARGET] == 1, c]
        nf = eng.loc[eng[TARGET] == 0, c]
        lines.append(
            f"| {c} | {s.min():.1f} | {s.median():.1f} | {s.max():.1f} | {f.median():.1f} | {nf.median():.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/ai4i2020.csv")
    ap.add_argument("--out", default="reports/eda.md")
    args = ap.parse_args()
    df, report = load(args.data)
    text = summarise(df, report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
