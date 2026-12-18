#!/usr/bin/env python3
"""Validation-minus-test AUC per run (paper Sect. 7, "Validation in pyKT").

For every run in registry.csv:
  valid = max(valid_auc) in <run_dir>/history.csv   (KC-level, pyKT validation)
  test  = auc in registry.csv                        (question-level, all-in-one)
  diff  = valid - test

Usage (from the repo root):
  python paper/scripts/val_minus_test.py
  python paper/scripts/val_minus_test.py --runs-dir results/xes3g5m/runs --out val_minus_test.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

VALID_COLS = ("valid_auc", "validauc", "val_auc")


def find_valid_col(df):
    lower = {c.lower(): c for c in df.columns}
    for name in VALID_COLS:
        if name in lower:
            return lower[name]
    return None


def run_dir_of(row, runs_dir):
    """Run folder = runs/<run_id>; fall back to the folder of preds_path."""
    d = runs_dir / str(row["run_id"])
    if d.is_dir():
        return d
    p = row.get("preds_path")
    if isinstance(p, str) and p:
        d2 = runs_dir / Path(p).parent
        if d2.is_dir():
            return d2
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results/xes3g5m/runs")
    ap.add_argument("--registry", default=None,
                    help="default: <runs-dir>/registry/registry.csv")
    ap.add_argument("--out", default="val_minus_test.csv")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    reg_path = Path(args.registry) if args.registry else runs_dir / "registry" / "registry.csv"
    reg = pd.read_csv(reg_path)

    rows, problems = [], []
    for _, r in reg.iterrows():
        d = run_dir_of(r, runs_dir)
        hp = d / "history.csv"
        if not hp.exists():
            problems.append(f"{r['run_id']}: no history.csv")
            continue
        h = pd.read_csv(hp)
        col = find_valid_col(h)
        if col is None:
            problems.append(f"{r['run_id']}: no valid_auc column ({list(h.columns)})")
            continue
        valid = float(h[col].max())
        test = float(r["auc"])
        if pd.notna(r.get("n_epochs")) and len(h) != int(r["n_epochs"]):
            problems.append(f"{r['run_id']}: history has {len(h)} rows, registry n_epochs={int(r['n_epochs'])}")
        rows.append({
            "run_id": r["run_id"],
            "key": f"{r['model']}_{r['variant']}",
            "fold": r["fold"], "seed": r["seed"],
            "valid_auc_best": valid, "test_auc": test, "diff": valid - test,
        })

    if not rows:
        sys.exit("No run could be read. Check --runs-dir and --registry.\n" + "\n".join(problems))

    df = pd.DataFrame(rows).sort_values(["key", "seed", "fold"])
    df.to_csv(args.out, index=False)

    summ = (df.groupby("key")
              .agg(runs=("diff", "size"),
                   valid_mean=("valid_auc_best", "mean"),
                   test_mean=("test_auc", "mean"),
                   diff_mean=("diff", "mean"),
                   diff_min=("diff", "min"),
                   diff_max=("diff", "max"))
              .round(4))
    pd.set_option("display.width", 160)
    print(summ.to_string())
    print(f"\nPer-run table written to {args.out}")
    if problems:
        print("\nWarnings:")
        for p in problems:
            print("  -", p)


if __name__ == "__main__":
    main()