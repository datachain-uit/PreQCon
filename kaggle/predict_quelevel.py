# predict_quelevel.py – predict cho qikt, iekt (mức câu hỏi), chia file test theo học sinh
# Chạy trong pykt-toolkit/examples/:
#   python predict_quelevel.py --save_dir <save_dir> --n_shards 8
# Lý do: ở eec087e, wandb_predict.py gọi evaluate(model, loader, model_name, save_path),
# nên save_path rơi vào tham số rel và không có file dự đoán; nó còn nạp nguyên file
# window mức câu hỏi vào RAM. Script này đọc test_window_sequences_quelevel.csv theo
# shard, ghi mỗi câu được chấm một dòng: uid, occ (thứ tự câu, từ 0), nhãn, xác suất.
# IEKT lấy mẫu (Categorical.sample) cả khi predict: giữ cố định --seed, --n_shards, --bz.
import argparse, gc, os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.models import load_model
from predict_sharded import load_cfg, split_by_uid   # predict_sharded.py ngày 25/10
 
 
@torch.no_grad()
def predict_shard(model, shard, dc, bz):
    uid = pd.read_csv(shard, usecols=["uid"])["uid"].to_numpy()
    off = pd.Series(uid).groupby(uid).cumcount().to_numpy()  # dòng thứ k: lệch k câu
    ds = KTQueDataset(shard, dc["input_type"], {-1}, dc["num_c"], dc["max_concepts"])
    out, row0 = [], 0
    for data in DataLoader(ds, batch_size=bz, shuffle=False):
        y = model.predict_one_step(data).detach().cpu()      # (B, L-1): vị trí 1..L-1
        sm = data["smasks"].bool()
        b, t = torch.nonzero(sm, as_tuple=True)
        rows = row0 + b.numpy()
        out.append(pd.DataFrame({"uid": uid[rows], "occ": off[rows] + t.numpy() + 1,
                                 "question": data["shft_qseqs"][sm].numpy(),
                                 "y_true": data["shft_rseqs"][sm].numpy().astype("int8"),
                                 "p": y[sm].numpy().astype("float64")}))
        row0 += sm.size(0)
    assert row0 == len(uid)
    del ds
    return pd.concat(out, ignore_index=True)
 
 
def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    p, mc, dc = load_cfg(a.save_dir)
    model = load_model(p["model_name"], mc, dc, p["emb_type"], a.save_dir)
    (model.model if hasattr(model, "model") else model).eval()
    src = os.path.join(dc["dpath"], dc["test_window_file_quelevel"])
    tmp = os.path.join(dc["dpath"], "qlevel_shards")
    os.makedirs(tmp, exist_ok=True)
    for f in os.listdir(tmp):                                 # tránh đọc nhầm cache cũ
        os.remove(os.path.join(tmp, f))
    paths, n_uid = split_by_uid(src, a.n_shards, tmp)
    parts = []
    for k, shard in enumerate(paths):
        parts.append(predict_shard(model, shard, dc, a.bz))
        print(f"shard {k}: {len(parts[-1])} câu", flush=True)
        for f in (shard, shard + "_-1_qlevel.pkl"):
            if os.path.exists(f):
                os.remove(f)
        gc.collect(); torch.cuda.empty_cache()
    d = pd.concat(parts, ignore_index=True)
    assert not d.duplicated(["uid", "occ"]).any() and d["uid"].nunique() == n_uid
    out = os.path.join(a.save_dir, f"{p['emb_type']}_quelevel_window_predictions.csv")
    d.to_csv(out, index=False)
    print(f"{n_uid} học sinh, {len(d)} câu hỏi được chấm")
    print(f"window_testauc = {roc_auc_score(d['y_true'], d['p']):.6f}")
    print(f"window_testacc = {accuracy_score(d['y_true'], d['p'] >= 0.5):.6f}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--bz", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
