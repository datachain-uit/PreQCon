#!/usr/bin/env python3
"""Aggregate the per-run files written by val_minus_test.py.

Reads one CSV per dataset (columns: run_id, key, fold, seed, valid_auc_best,
test_auc, diff) and writes
  * a long summary CSV (dataset, model, runs, valid/test mean, diff mean/sd/min/max)
  * an optional LaTeX tabular (one row per model, one column per dataset)

Usage (from the repo root):
  python3 scripts/summarize_val_minus_test.py \
      --input XES3G5M=val_minus_test_xes3g5m.csv \
      --input ASSIST2009=val_minus_test_assist2009.csv \
      --out-csv val_minus_test_summary.csv --latex val_minus_test_table.tex
"""
import argparse
import sys

import pandas as pd

# registry key -> name used in the paper (checked against the test AUCs of Table 2)
LABELS = {
    "DKT_A": "DKT",
    "DKT_B": "DKT, leak-free selection",
    "DKT_ML": "DKT-ML",
    "DKT_ML_cus": "DKT-ML-PQC",
    "DKT_C": "DKT-PQC",
    "DKT_Fuse": "DKT-Fuse",
    "DKT_pyKT": "DKT (pyKT)",
    "AKT_pyKT": "AKT (pyKT)",
    "QIKT_pyKT": "QIKT (pyKT)",
    "SIMPLEKT_pyKT": "simpleKT (pyKT)",
    "SIMPLEKT_C": "simpleKT-PQC",
}
ORDER = list(LABELS)


def read_inputs(pairs):
    frames = []
    for p in pairs:
        if "=" not in p:
            sys.exit(f"--input must be NAME=path.csv, got: {p}")
        name, path = p.split("=", 1)
        d = pd.read_csv(path)
        need = {"key", "valid_auc_best", "test_auc", "diff"}
        if not need <= set(d.columns):
            sys.exit(f"{path}: missing columns {need - set(d.columns)}")
        d["dataset"] = name
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def summarize(df):
    g = df.groupby(["dataset", "key"])
    s = g.agg(runs=("diff", "size"),
              valid_mean=("valid_auc_best", "mean"),
              test_mean=("test_auc", "mean"),
              diff_mean=("diff", "mean"),
              diff_sd=("diff", "std"),
              diff_min=("diff", "min"),
              diff_max=("diff", "max")).reset_index()
    s["model"] = s["key"].map(LABELS).fillna(s["key"])
    rank = {k: i for i, k in enumerate(ORDER)}
    s["_o"] = s["key"].map(rank).fillna(len(rank))
    s = s.sort_values(["dataset", "_o"]).drop(columns="_o")
    return s[["dataset", "model", "key", "runs", "valid_mean", "test_mean",
              "diff_mean", "diff_sd", "diff_min", "diff_max"]]


def sgn(x):
    return f"${x:+.4f}$".replace("-", "-")


def latex_table(s):
    datasets = list(dict.fromkeys(s["dataset"]))
    keys = [k for k in ORDER if k in set(s["key"])]
    keys += sorted(set(s["key"]) - set(ORDER))
    head = " & ".join(["Model"] + [f"{d} (runs; $\\Delta$ mean [min; max])" for d in datasets])
    lines = ["\\begin{tabular}{@{}l" + "c" * len(datasets) + "@{}}", "\\toprule",
             head + " \\\\", "\\midrule"]
    for k in keys:
        cells = [LABELS.get(k, k).replace("_", "\\_")]
        for d in datasets:
            r = s[(s["dataset"] == d) & (s["key"] == k)]
            if r.empty:
                cells.append("--")
            else:
                r = r.iloc[0]
                cells.append(f"{int(r.runs)}; {sgn(r.diff_mean)} [{sgn(r.diff_min)}; {sgn(r.diff_max)}]")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}%"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True,
                    help="NAME=path.csv (repeat once per dataset)")
    ap.add_argument("--out-csv", default="val_minus_test_summary.csv")
    ap.add_argument("--latex", default=None, help="write a tabular to this .tex file")
    args = ap.parse_args()

    df = read_inputs(args.input)
    s = summarize(df)
    s.round(4).to_csv(args.out_csv, index=False)

    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    print(f"\nSummary written to {args.out_csv}")
    if args.latex:
        with open(args.latex, "w", encoding="utf-8") as f:
            f.write(latex_table(s))
        print(f"LaTeX tabular written to {args.latex}")


if __name__ == "__main__":
    main()