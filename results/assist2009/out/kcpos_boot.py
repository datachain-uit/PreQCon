# kcpos_boot.py – paired bootstrap theo học sinh cho ΔAUC mức KC, tách KC đầu / KC 2+
# (câu nhiều KC), cùng quy ước với boot_metrics.paired_bootstrap (1 000 lần, trọng số theo
# học sinh, CI phân vị 95%, seed = fold). Đặt trong tests/bootstrap/, cạnh run_boot.py và
# boot_metrics.py. Chạy ở gốc repo:
#   python tests/bootstrap/kcpos_boot.py --runs_root <bản sao runs> --model DKT \
#       --seeds 42 43 44 --out tests/bootstrap/out/kcpos_boot_dkt
#   python tests/bootstrap/kcpos_boot.py --runs_root <bản sao runs> --model SIMPLEKT \
#       --seeds 42 --out tests/bootstrap/out/kcpos_boot_skt
# Đầu vào: <runs_root>/registry/registry.csv (cột model, seed, fold, variant, run_id,
# preds_path, preds_raw_path); preds.parquet (cột qidx, uid); preds_raw (cột qidx, rest,
# y_true, p_kc). Cặp nào thiếu biến thể hoặc thiếu file thì được liệt kê ở cuối, các cặp
# còn lại vẫn chạy xong. Kiểm tra cột so_run trong _summary.csv: DKT phải là 15, SIMPLEKT 5.
import argparse, os
import numpy as np
import pandas as pd
from boot_metrics import _wauc
from run_boot import parse_pairs

# b:c nghĩa là b − c. DKT: các biến thể PQC so với DKT gốc. simpleKT: PQC so với pyKT.
# Tên biến thể phải khớp cột variant của registry.
DEFAULT = {"DKT": "C:A,ML:A,ML_cus:A,Fuse:A", "SIMPLEKT": "C:pyKT"}


def kc_rows(raw, q):
    """Các dòng KC của câu nhiều KC, kèm vị trí KC và uid (lấy từ preds mức câu)."""
    for col in ("qidx", "rest", "y_true", "p_kc"):
        assert col in raw, f"preds_raw thiếu cột {col} (cột rest: chạy fix_pykt_raw.py)"
    n = raw.groupby("qidx")["qidx"].transform("size")
    pos = n - 1 - raw["rest"]                      # như kc_position_auc: không dùng thứ tự dòng
    m = raw.loc[n > 1, ["qidx", "y_true", "p_kc"]].copy()
    m["pos"] = pos[n > 1].to_numpy()
    m["nhom"] = np.where(m["pos"] == 0, "KC đầu", "KC 2+")
    assert not m.duplicated(["qidx", "pos"]).any(), "(qidx, vị trí KC) bị trùng"
    return m.merge(q[["qidx", "uid"]], on="qidx", how="left")


def aligned(raw_a, raw_b, q):
    a, b = kc_rows(raw_a, q), kc_rows(raw_b, q)
    m = a.merge(b[["qidx", "pos", "p_kc", "y_true"]], on=["qidx", "pos"],
                suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b), "hai lần chạy khác tập dòng KC"
    assert (m["y_true_a"] == m["y_true_b"]).all(), "khác nhãn sau khi căn dòng"
    assert m["uid"].notna().all(), "thiếu uid"
    return m


def boot_group(m, n_boot, seed):
    y = m["y_true_a"].to_numpy(float)
    u, _ = pd.factorize(m["uid"])
    n_u = u.max() + 1
    prep = []
    for col in ("p_kc_a", "p_kc_b"):
        _, inv = np.unique(m[col].to_numpy(float), return_inverse=True)
        prep.append((inv, inv.max() + 1))
    auc = lambda k, w: _wauc(prep[k][0], prep[k][1], y, w)
    w1 = np.ones(len(y))
    a, b = auc(0, w1), auc(1, w1)
    rng = np.random.default_rng(seed)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n_u, n_u), minlength=n_u)[u].astype(float)
        ds[i] = auc(1, w) - auc(0, w)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return {"auc_a": a, "auc_b": b, "delta": b - a, "lo": lo, "hi": hi,
            "n_dong": len(y), "n_hs": int(n_u)}


def main(a):
    pairs = parse_pairs(a.pairs) or parse_pairs(DEFAULT[a.model])
    reg = pd.read_csv(os.path.join(a.runs_root, "registry", "registry.csv"))
    reg = reg[(reg["model"] == a.model) & reg["seed"].isin(a.seeds)].copy()
    if a.approved:
        reg = reg[reg["run_id"].isin(pd.read_csv(a.approved)["run_id"])]
    if reg.empty:
        raise SystemExit(f"Registry không có dòng nào cho model={a.model}, seeds={a.seeds}")
    reg["fold"] = reg["fold"].astype(int)
    assert not reg.duplicated(["variant", "fold", "seed"]).any(), "lần chạy bị trùng"
    rows, missing = [], []
    for (fold, seed), r in reg.groupby(["fold", "seed"]):
        r = r.set_index("variant")
        rd = lambda v, col: pd.read_parquet(os.path.join(a.runs_root, r.loc[v, col]))
        ok = lambda v: v in r.index and all(
            isinstance(r.loc[v, k], str) and r.loc[v, k] != ""
            and os.path.exists(os.path.join(a.runs_root, r.loc[v, k]))
            for k in ("preds_path", "preds_raw_path"))
        for b, c in pairs:                          # Δ = b − c
            if not (ok(b) and ok(c)):
                missing.append(f"{b} − {c}, fold {fold}, seed {seed}")
                continue
            q = rd(c, "preds_path")
            m = aligned(rd(c, "preds_raw_path"), rd(b, "preds_raw_path"), q)
            for g, part in m.groupby("nhom"):
                res = boot_group(part, a.n_boot, seed=fold)
                rows.append({"so_sanh": f"{b} − {c}", "nhom": g, "fold": fold,
                             "seed": seed, "run_a": r.loc[c, "run_id"],
                             "run_b": r.loc[b, "run_id"], **res})
    out = pd.DataFrame(rows)
    if missing:
        print(f"\nTHIẾU {len(missing)} cặp (không có trong registry hoặc thiếu file):")
        print("\n".join(missing))
    if out.empty:
        raise SystemExit("Không có cặp nào chạy được: kiểm tra --model, --seeds, "
                         "--pairs và tên biến thể trong registry")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out.to_csv(f"{a.out}.csv", index=False)
    summ = out.groupby(["so_sanh", "nhom"]).agg(
        so_run=("delta", "size"), delta_tb=("delta", "mean"),
        nho_nhat=("delta", "min"), lon_nhat=("delta", "max"),
        duong=("delta", lambda x: int((x > 0).sum())),
        ci_tren=("lo", lambda x: int((x > 0).sum())),
        ci_duoi=("hi", lambda x: int((x < 0).sum())),
        auc_a_tb=("auc_a", "mean"), auc_b_tb=("auc_b", "mean"))
    summ.round(5).to_csv(f"{a.out}_summary.csv")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--model", default="DKT")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--approved", default="")
    ap.add_argument("--out", default="tests/bootstrap/out/kcpos_boot")
    main(ap.parse_args())