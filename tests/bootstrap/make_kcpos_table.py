# make_kcpos_table.py – sinh bảng LaTeX "AUC mức KC theo vị trí KC" (Mục 6.3 của bài)
# từ kcpos_models.csv (mean ± sd, gap) và hai file *_summary.csv của kcpos_boot.py (Δ, CI).
# Đặt trong tests/bootstrap/. Chạy ở gốc repo:
#   python tests/bootstrap/make_kcpos_table.py \
#       --models_csv tests/bootstrap/out/kcpos_models.csv \
#       --boot_dkt   tests/bootstrap/out/kcpos_boot_dkt_summary.csv \
#       --boot_skt   tests/bootstrap/out/kcpos_boot_skt_summary.csv \
#       --out        tests/bootstrap/out/table_kcpos.tex
# Tùy chọn: --no_sd (bỏ ± sd), --booktabs (dùng \toprule...), --no_blue (không tô xanh).
# In đậm ô Δ "clear" theo Mục 5.2: cùng dấu ở mọi run và CI loại 0 ở hơn nửa số run.
import argparse, os
import pandas as pd

# (nhãn trong bài, model, variant trong registry, so_sanh trong summary, nguồn boot, số run mong đợi)
ROWS = [
    ("DKT",          "DKT",      "A",      None,           None,  15),
    ("DKT-ML",       "DKT",      "ML",     "ML - A",       "dkt", 15),
    ("DKT-ML-PQC",   "DKT",      "ML_cus", "ML_cus - A",   "dkt", 15),
    ("DKT-PQC",      "DKT",      "C",      "C - A",        "dkt", 15),
    ("DKT-Fuse",     "DKT",      "Fuse",   "Fuse - A",     "dkt", 15),
    ("DKT (pyKT)",   "DKT",      "pyKT",   None,           None,  5),
    None,                                                   # đường kẻ ngang giữa hai nhóm
    ("simpleKT",     "SIMPLEKT", "pyKT",   None,           None,  5),
    ("simpleKT-PQC", "SIMPLEKT", "C",      "C - pyKT",     "skt", 5),
    ("AKT",          "AKT",      "pyKT",   None,           None,  5),
]
BASE = {"dkt": ("DKT", "A"), "skt": ("SIMPLEKT", "pyKT")}   # baseline của cột Δ
FIRST, LATER, GAP = "KC đầu", "KC 2+", "chenh"

CAPTION = (r"\caption{KC-level AUC on the first and on the later KCs of multi-KC questions "
           r"on XES3G5M. Values are means" + "{SD_TXT}" + r" over runs (15 for the DKT variants, "
           r"5 for the other models); Gap is later minus first KC. The $\Delta$ columns give the "
           r"change brought by PQC with respect to DKT (DKT variants) or simpleKT (simpleKT-PQC), "
           r"estimated with the student-level paired bootstrap, followed by (runs with a positive "
           r"difference; runs with CI above / below 0). Bold: clear differences "
           r"(Sect.~\ref{sec:stat}). simpleKT-PQC is the grouping variant of the pyKT "
           r"pipeline.}")


def norm(s):
    return " ".join(str(s).replace("−", "-").replace("–", "-").split())


def num(x, signed=False):
    s = f"{x:+.4f}" if signed else f"{x:.4f}"
    return f"${s}$" if s[0] in "+-" else s


def mean_sd(d, col, sd):
    m, s = d[col].mean(), d[col].std(ddof=1)
    out = num(m)
    if sd and pd.notna(s):
        out += rf" $\pm$ {s:.4f}"
    return out


def load_boot(path):
    if not path:
        return {}
    b = pd.read_csv(path, encoding="utf-8")
    return {(norm(r.so_sanh), r.nhom): r for r in b.itertuples()}


def delta_cell(r):
    n = int(r.so_run)
    clear = r.duong in (0, n) and (r.ci_tren > n / 2 or r.ci_duoi > n / 2)
    v = f"{r.delta_tb:+.4f}"
    v = rf"$\mathbf{{{v}}}$" if clear else f"${v}$"
    return f"{v} ({int(r.duong)};{int(r.ci_tren)}/{int(r.ci_duoi)})"


def main(a):
    m = pd.read_csv(a.models_csv, encoding="utf-8")
    boots = {"dkt": load_boot(a.boot_dkt), "skt": load_boot(a.boot_skt)}
    top, mid, bot = ((r"\toprule", r"\midrule", r"\bottomrule") if a.booktabs
                     else (r"\hline", r"\hline", r"\hline"))
    body, warn = [], []
    for row in ROWS:
        if row is None:
            body.append(mid)
            continue
        label, model, variant, key, src, n_exp = row
        d = m[(m["model"] == model) & (m["variant"] == variant)]
        if d.empty:
            warn.append(f"{label}: không có ({model}, {variant}) trong {a.models_csv}")
            body.append(rf"{label} & [..] & [..] & [..] & -- & -- \\")
            continue
        if len(d) != n_exp:
            warn.append(f"{label}: có {len(d)} run, mong đợi {n_exp}")
        cells = [label, mean_sd(d, FIRST, a.sd), mean_sd(d, LATER, a.sd),
                 num(d[GAP].mean(), signed=True)]
        if key is None:
            cells += ["--", "--"]
        else:
            b = m[(m["model"] == BASE[src][0]) & (m["variant"] == BASE[src][1])]
            for col in (FIRST, LATER):
                r = boots[src].get((key, col))
                if r is None:
                    warn.append(f"{label}: không có ({key}, {col}) trong summary {src}")
                    cells.append("[..]")
                    continue
                if int(r.so_run) != n_exp:
                    warn.append(f"{label}, {col}: bootstrap có {int(r.so_run)} run, mong đợi {n_exp}")
                diff = d[col].mean() - b[col].mean()
                if abs(diff - r.delta_tb) > 1e-4:
                    warn.append(f"{label}, {col}: Δ bootstrap {r.delta_tb:.5f} lệch hiệu hai mean "
                                f"{diff:.5f} (khác tập run?)")
                cells.append(delta_cell(r))
        body.append(" & ".join(cells) + r" \\")

    lines = [r"\begin{table}[t]", r"\centering"]
    if a.blue:
        lines.append(r"\color{blue}")
    lines += [CAPTION.replace("{SD_TXT}", "" if not a.sd else r" $\pm$ sd"),
              r"\label{tab:kcpos}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
              r"\begin{tabular}{lccccc}", top,
              r"Model & First KC & Later KCs & Gap & $\Delta$ first KC & $\Delta$ later KCs \\",
              mid] + body + [bot, r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(tex)
    print(tex)
    if warn:
        print("CẢNH BÁO:\n" + "\n".join(" - " + w for w in warn))
        print("\n(model, variant) có trong CSV:",
              sorted(set(map(tuple, m[["model", "variant"]].drop_duplicates().values))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_csv", required=True)
    ap.add_argument("--boot_dkt", default="")
    ap.add_argument("--boot_skt", default="")
    ap.add_argument("--out", default="tests/bootstrap/out/table_kcpos.tex")
    ap.add_argument("--no_sd", dest="sd", action="store_false")
    ap.add_argument("--no_blue", dest="blue", action="store_false")
    ap.add_argument("--booktabs", action="store_true")
    main(ap.parse_args())