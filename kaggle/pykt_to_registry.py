# pykt_to_registry.py – đưa một lần chạy pyKT về định dạng run của nhóm (save_run, ô 17)
# Chạy ngay trong phiên Kaggle vừa huấn luyện + predict (để env.json đúng máy):
#   python pykt_to_registry.py --save_dir <save_dir> --train_log logs/<log> \
#       --test_csv <thư mục dữ liệu>/test.csv --ref_preds <preds.parquet của DKT_A_f0>
# Mô hình mức KC đọc file của predict_sharded.py; qikt, iekt đọc predict_quelevel.py.
# Bản 26/10: thêm nhánh mức câu hỏi; chép checkpoint và log vào thư mục run.
# Bản 28/10: preds_raw có thêm cột rest theo thứ tự KC của test.csv (fix_pykt_raw.py).
import argparse, json, os, platform, re, shutil
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from pykt.config import que_type_models
from metrics import compute_metrics     # compute_metrics của nhóm, tách ra file riêng
from fix_pykt_raw import kc_order, kc_rest   # pyKT ghi KC của một câu theo thứ tự ngược

REG_COLS = ["run_id", "model", "variant", "fold", "seed", "auc", "acc", "rmse",
            "brier", "ece", "auprc_wrong", "f1_wrong", "n_epochs", "sec_per_epoch",
            "train_time_s", "peak_mem_gb", "n_params", "preds_path", "preds_raw_path"]
EPOCH = re.compile(r"Epoch: (\d+), validauc: ([\d.]+), validacc: ([\d.]+), "
                   r"best epoch: (\d+), best auc: ([\d.]+), train loss: ([\d.]+)")
STAMP = "%Y-%m-%d %H:%M:%S"


def read_train_log(path):
    txt = open(path, encoding="utf8").read()
    hist = pd.DataFrame([dict(epoch=int(e), valid_auc=float(a), valid_acc=float(c),
                              best_epoch=int(b), train_loss=float(l))
                         for e, a, c, b, _, l in EPOCH.findall(txt)])
    t0 = re.search(r"^(\S+ \S+) - main - said", txt, re.M).group(1)
    t1 = re.search(r"^end:(\S+ \S+?)(\.\d+)?$", txt, re.M).group(1)
    t0, t1 = datetime.strptime(t0, STAMP), datetime.strptime(t1, STAMP)
    return hist, (t1 - t0).total_seconds(), t0


def read_preds(txt_path, test_csv):
    d = pd.read_csv(txt_path, sep="\t",
                    dtype={"questions": str, "concepts": str, "concept_preds": str})
    uid = pd.read_csv(test_csv, usecols=["uid"])["uid"].to_numpy()
    # orirow là số dòng trong test.csv
    d["uid"] = uid[d["orirow"].to_numpy()]
    q = pd.DataFrame({"qidx": d["qidx"].astype("int64"), "uid": d["uid"].astype("int64"),
                      "question": d["questions"].str.split(",").str[0].astype("int64"),
                      "y_true": d["late_trues"].astype("int8"),
                      "p_late_mean": d["late_mean"].astype("float32"),  # làm tròn 1e-4
                      "n_kc": (d["questions"].str.count(",") + 1).astype("int16")})
    kc = d[["qidx", "uid", "concepts", "concept_preds", "late_trues"]].copy()
    kc["concept"] = kc["concepts"].str.split(",")
    kc["p_kc"] = kc["concept_preds"].str.split(",")
    kc = kc.explode(["concept", "p_kc"])
    kc = pd.DataFrame({"qidx": kc["qidx"], "uid": kc["uid"],
                       "concept": kc["concept"].astype("int32"),
                       "y_true": kc["late_trues"].astype("int8"),
                       "p_kc": kc["p_kc"].astype("float32")}).reset_index(drop=True)
    kc = kc_rest(kc, kc_order(test_csv))          # rest = số KC còn lại sau KC này
    assert q["qidx"].is_unique
    return q, kc


def read_preds_que(csv_path, test_csv):
    """qikt, iekt: ghép (uid, occ) với qidx của all-in-one; mã câu phải khớp test.csv."""
    d = pd.read_csv(csv_path)
    t = pd.read_csv(test_csv, usecols=["uid", "questions", "is_repeat"])
    parts, nxt = [], 0
    for uid, qs, rep in zip(t["uid"], t["questions"], t["is_repeat"]):
        qs, rep = np.array(qs.split(","), dtype=int), np.array(rep.split(","), dtype=int)
        st = np.flatnonzero(rep == 0)                        # KC đầu của mỗi câu
        parts.append(pd.DataFrame({"uid": uid, "occ": np.arange(len(st)),
                                   "qidx": nxt + np.arange(len(st)), "q_test": qs[st],
                                   "n_kc": np.diff(np.append(st, len(rep)))}))
        nxt += len(st)
    m = d.merge(pd.concat(parts), on=["uid", "occ"], how="left", validate="one_to_one")
    assert m["qidx"].notna().all(), "có câu không ghép được với test.csv"
    assert (m["question"] == m["q_test"]).all(), "thứ tự câu khác test.csv"
    q = pd.DataFrame({"qidx": m["qidx"].astype("int64"), "uid": m["uid"].astype("int64"),
                      "question": m["question"].astype("int64"),
                      "y_true": m["y_true"].astype("int8"),
                      "p_late_mean": m["p"].astype("float64"),  # một xác suất mỗi câu
                      "n_kc": m["n_kc"].astype("int16")})
    return q, None                                           # không có dự đoán mức KC


def main(a):
    cfg = json.load(open(os.path.join(a.save_dir, "config.json")))
    p = cfg["params"]
    if p["model_name"] in que_type_models:
        f = os.path.join(a.save_dir, f"{p['emb_type']}_quelevel_window_predictions.csv")
        q, kc = read_preds_que(f, a.test_csv)
    else:
        name = f"{p['emb_type']}_test_question_window_predictions.txt"
        q, kc = read_preds(os.path.join(a.save_dir, name), a.test_csv)
    if a.ref_preds:                        # cùng tập câu hỏi và nhãn với pipeline riêng
        ref = pd.read_parquet(a.ref_preds)[["qidx", "y_true"]]
        m = q.merge(ref, on="qidx", how="outer", suffixes=("", "_ref"), indicator=True)
        assert (m["_merge"] == "both").all(), "tập qidx khác pipeline riêng"
        assert (m["y_true"] == m["y_true_ref"]).all(), "nhãn khác pipeline riêng"
    hist, train_s, t_start = read_train_log(a.train_log)
    sd = torch.load(os.path.join(a.save_dir, f"{p['emb_type']}_model.ckpt"),
                    map_location="cpu")
    model = p["model_name"].upper()
    # như make_run_id của nhóm: thời điểm bắt đầu huấn luyện
    run_id = f"{model}_{a.variant}_f{p['fold']}_s{p['seed']}_{t_start:%Y%m%d-%H%M}"
    d = os.path.join(a.runs_root, run_id)
    os.makedirs(d, exist_ok=True)
    metrics = compute_metrics(q["y_true"], q["p_late_mean"])
    extra = {"n_epochs": len(hist), "train_time_s": train_s,
             "sec_per_epoch": train_s / max(len(hist), 1), "peak_mem_gb": float("nan"),
             "n_params": int(sum(v.numel() for v in sd.values()))}
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "pykt_commit": a.pykt_commit,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    json.dump({"run_id": run_id, "source": "pyKT", **cfg},
              open(f"{d}/config.json", "w"), indent=2)
    json.dump({**metrics, **extra}, open(f"{d}/metrics.json", "w"), indent=2)
    json.dump(env, open(f"{d}/env.json", "w"), indent=2)
    hist.to_csv(f"{d}/history.csv", index=False)
    q.to_parquet(f"{d}/preds.parquet", index=False)
    if kc is not None:
        kc.to_parquet(f"{d}/preds_raw.parquet", index=False)
    shutil.copy(os.path.join(a.save_dir, f"{p['emb_type']}_model.ckpt"),
                f"{d}/model.ckpt")                    # cho E1/E2; chỉ để trên Drive
    for f in [a.train_log] + a.logs:                  # log huấn luyện, predict, RAM
        if f and os.path.exists(f):
            shutil.copy(f, d)
    row = {"run_id": run_id, "model": model, "variant": a.variant,
           "fold": int(p["fold"]), "seed": int(p["seed"]),
           **{k: round(float(v), 6) for k, v in metrics.items()}, **extra,
           "preds_path": f"{run_id}/preds.parquet",
           "preds_raw_path": f"{run_id}/preds_raw.parquet" if kc is not None else ""}
    reg = os.path.join(a.runs_root, "registry.csv")
    pd.DataFrame([row]).reindex(columns=REG_COLS).to_csv(
        reg, mode="a", header=not os.path.exists(reg), index=False)
    print(run_id, {k: round(float(v), 4) for k, v in metrics.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--train_log", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--variant", default="pyKT")
    ap.add_argument("--runs_root", default="/kaggle/working/runs")
    ap.add_argument("--ref_preds", default="")
    ap.add_argument("--pykt_commit", default="")
    ap.add_argument("--logs", nargs="*", default=[])          # các log khác để chép theo
    main(ap.parse_args())
