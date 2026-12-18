# make_assist_tables.py – 2 bảng LaTeX cho Mục 6.6 (ASSIST2009).
# Chạy ở gốc repo:
#   python tests/bootstrap/make_assist_tables.py --registry $RUNS_A/registry/registry.csv \
#       --boot_dkt tests/bootstrap/out/boot_assist_dkt_pairs.csv \
#       --boot_skt tests/bootstrap/out/boot_assist_skt_pairs.csv \
#       --strata_skt tests/bootstrap/out/boot_assist_skt_strata.csv \
#       [--strata_dkt tests/bootstrap/out/boot_assist_dkt_strata.csv] \
#       --out_dir tests/bootstrap/summary
# Ô Δ ghi "Δ (số fold dương; số fold CI trên/dưới 0)", in đậm khi clear theo Mục 5.2:
# cùng dấu ở mọi fold và CI loại 0 ở hơn nửa số fold (3/5).
import argparse, os
import pandas as pd

MAIN_ROWS = [("DKT", "DKT", "A"), ("DKT-PQC", "DKT", "C"),
             ("simpleKT", "SIMPLEKT", "pyKT"), ("simpleKT-PQC", "SIMPLEKT", "C")]
PAIR_KEY = {"DKT": "C - A", "SIMPLEKT": "C - pyKT"}
PAIR_LABEL = {"DKT": "DKT-PQC $-$ DKT", "SIMPLEKT": "simpleKT-PQC $-$ simpleKT"}
GROUPS = [("1 KC", "cau=1 KC"), ("Multi-KC", "cau=nhiều KC")]
METRICS = ["ΔAUC", "ΔBrier", "ΔECE"]
WARN = []

CAP_MAIN = (r"\caption{Results on ASSIST2009 (5 folds, seed 42, same hyperparameters as on "
            r"XES3G5M). AUC and ECE are means $\pm$ sd over the 5 runs. $\Delta$ = PQC $-$ "
            r"baseline from the student-level paired bootstrap, followed by (runs with a "
            r"positive difference; runs with CI above / below 0). For Brier and ECE, a "
            r"negative $\Delta$ is an improvement. Bold: clear differences "
            r"(Sect.~\ref{sec:stat}). simpleKT-PQC is the grouping variant.}")
CAP_GRP = (r"\caption{PQC $-$ baseline on ASSIST2009 by question group (5 folds, seed 42, "
           r"student-level paired bootstrap). Cells give $\Delta$ and, in brackets, the runs "
           r"with a positive difference, then the runs with CI above / below 0. For Brier "
           r"and ECE, a negative $\Delta$ is an improvement. Bold: clear differences "
           r"(Sect.~\ref{sec:stat}).}")


def norm(s):
    return " ".join(str(s).replace("−", "-").replace("–", "-").split())


def ms(s, nd=4):
    return f"{s.iloc[0]:.{nd}f}" if len(s) < 2 else f"{s.mean():.{nd}f} $\\pm$ {s.std(ddof=1):.{nd}f}"


def delta_cell(g):
    n = len(g)
    pos = int((g["delta"] > 0).sum())
    up, dn = int((g["lo"] > 0).sum()), int((g["hi"] < 0).sum())
    clear = pos in (0, n) and (up if pos == n else dn) > n / 2
    v = f"{g['delta'].mean():+.4f}"
    v = rf"$\mathbf{{{v}}}$" if clear else f"${v}$"
    return f"{v} ({pos};{up}/{dn})"


def load(path):
    d = pd.read_csv(path, encoding="utf-8")
    d["so_sanh"] = d["so_sanh"].map(norm)
    if "nhom" in d:
        d["nhom"] = d["nhom"].map(norm)
    return d


def main_table(reg, pairs):
    lines = [r"\begin{table}[t]", r"\centering", r"\color{blue}", CAP_MAIN,
             r"\label{tab:assist}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lcccccc}", r"\hline",
             r"Model & Runs & AUC & ACC & Brier & ECE & Params\\", r"\hline"]
    for label, model, variant in MAIN_ROWS:
        d = reg[(reg["model"] == model) & (reg["variant"] == variant)]
        if len(d) != 5:
            WARN.append(f"{label}: có {len(d)} run, mong đợi 5")
        if d.empty:
            continue
        params = f"{int(d['n_params'].iloc[0]):,}".replace(",", r"\,")
        lines.append(f"{label} & {len(d)} & {ms(d['auc'])} & {d['acc'].mean():.4f} & "
                     f"{d['brier'].mean():.4f} & {ms(d['ece'])} & {params}\\\\")
    lines.append(r"\hline")
    for model, d in pairs.items():
        cells = []
        for m in METRICS:
            g = d[(d["so_sanh"] == PAIR_KEY[model]) & (d["metric"] == m)]
            if len(g) != 5:
                WARN.append(f"{PAIR_LABEL[model]} {m}: {len(g)} fold, mong đợi 5")
            if not g.empty:
                cells.append(f"{m[1:]} {delta_cell(g)}")
        lines.append(rf"\multicolumn{{7}}{{l}}{{{PAIR_LABEL[model]}: " + ", ".join(cells) + r"}\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def group_table(strata):
    lines = [r"\begin{table}[t]", r"\centering", r"\color{blue}", CAP_GRP,
             r"\label{tab:assist-groups}", r"\scriptsize", r"\begin{tabular}{llrccc}", r"\hline",
             r"Comparison & Target question & \#questions & $\Delta$AUC & $\Delta$Brier & $\Delta$ECE\\",
             r"\hline"]
    for k, (model, d) in enumerate(strata.items()):
        if k:
            lines.append(r"\hline")
        tot = 0
        for glabel, nhom in GROUPS:
            cells, n_cau = [], None
            for m in METRICS:
                g = d[(d["so_sanh"] == PAIR_KEY[model]) & (d["nhom"] == nhom) & (d["metric"] == m)]
                if len(g) != 5:
                    WARN.append(f"{model} {glabel} {m}: {len(g)} fold, mong đợi 5")
                if g.empty:
                    cells.append("[..]")
                    continue
                cells.append(delta_cell(g))
                n_cau = int(g["n_cau"].iloc[0])
            tot += n_cau or 0
            lines.append(f"{PAIR_LABEL[model]} & {glabel} & {n_cau:,} & ".replace(",", r"\,")
                         + " & ".join(cells) + r"\\")
            if nhom == "cau=nhiều KC":
                print(f"{model}: nhóm nhiều KC = {n_cau} / {tot} câu = {100 * n_cau / tot:.1f}%")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main(a):
    reg = pd.read_csv(a.registry)
    reg = reg[reg["seed"] == a.seed]
    pairs = {"DKT": load(a.boot_dkt), "SIMPLEKT": load(a.boot_skt)}
    strata = {"SIMPLEKT": load(a.strata_skt)}
    if a.strata_dkt:
        strata = {"DKT": load(a.strata_dkt), **strata}
    os.makedirs(a.out_dir, exist_ok=True)
    for name, tex in [("table_assist.tex", main_table(reg, pairs)),
                      ("table_assist_groups.tex", group_table(strata))]:
        with open(os.path.join(a.out_dir, name), "w", encoding="utf-8") as f:
            f.write(tex)
        print(f"\n===== {name} =====\n{tex}")
    if WARN:
        print("CẢNH BÁO:\n" + "\n".join(" - " + w for w in WARN))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--boot_dkt", required=True)
    ap.add_argument("--boot_skt", required=True)
    ap.add_argument("--strata_skt", required=True)
    ap.add_argument("--strata_dkt", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="tests/bootstrap/summary")
    main(ap.parse_args())