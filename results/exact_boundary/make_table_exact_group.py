# make_table6.py – Bảng 6 (exact vs grouping) theo quy ước (run dương; CI trên/dưới 0).
#   python tests/bootstrap/make_table6.py \
#       --folds tests/bootstrap/out/repeat_exact_vs_grouping_folds.csv \
#       --out tests/bootstrap/summary/table6.tex
import argparse, os
import pandas as pd

ROWS = [("All", "tất cả", 1099197), ("Immediate repeats", "lặp liền kề", 10424),
        ("Single-KC, non-repeat", "1 KC, không lặp", 952201),
        ("Multi-KC, non-repeat", "nhiều KC, không lặp", 136572)]


def main(a):
    d = pd.read_csv(a.folds)
    d = d[d["metric"] == "ΔAUC"]
    lines = [r"\begin{table}[t]", r"\centering", r"\color{blue}",
             r"\caption{simpleKT-PQC with explicit attempt boundaries (exact) vs.\ grouping "
             r"consecutive identical question IDs (grouping), both trained in our re-implemented "
             r"pipeline (5 folds, seed 42). $\Delta$AUC = exact $-$ grouping, followed by (folds "
             r"with a positive difference; folds with CI above / below 0). Bold: clear differences "
             r"(Sect.~\ref{subsec:boot}). The re-implemented pipeline alone changes AUC by "
             r"$+0.0014$ relative to pyKT, so values are comparable only within this table.}",
             r"\label{tab:repeats}", r"\scriptsize", r"\begin{tabular}{lrc}", r"\hline",
             r"Subset & \#questions & $\Delta$AUC (positive; CI above/below 0)\\", r"\hline"]
    for label, nhom, n_exp in ROWS:
        g = d[d["nhom"] == nhom]
        n = len(g)
        if n != 5:
            print(f"CẢNH BÁO: {label}: {n} fold, mong đợi 5")
        if g.empty:
            continue
        n_cau = int(g["n_cau"].iloc[0])
        if n_cau != n_exp:
            print(f"CẢNH BÁO: {label}: {n_cau} câu, trong bài {n_exp}")
        pos = int((g["delta"] > 0).sum())
        up, dn = int((g["lo"] > 0).sum()), int((g["hi"] < 0).sum())
        clear = pos in (0, n) and (up if pos == n else dn) > n / 2
        v = f"{g['delta'].mean():+.4f}"
        v = rf"$\mathbf{{{v}}}$" if clear else f"${v}$"
        print(f"{label}: Δ={g['delta'].mean():+.4f} ({pos};{up}/{dn}) "
              f"{'clear' if clear else 'chưa clear'}")
        n_str = f"{n_cau:,}".replace(",", r"\,")
        lines.append(f"{label} & {n_str} & {v} ({pos};{up}/{dn})\\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--out", default="tests/bootstrap/summary/table6.tex")
    main(ap.parse_args())