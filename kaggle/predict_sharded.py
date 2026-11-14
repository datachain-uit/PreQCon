# predict_sharded.py – bước predict mức câu hỏi của pyKT, chia file test theo học sinh
# Chạy trong pykt-toolkit/examples/ (cùng chỗ với wandb_predict.py):
#   python predict_sharded.py --save_dir <save_dir> --n_shards 8 --bz 64
# Chỉ nạp test_question_window_sequences.csv (bỏ 3 file test còn lại); dùng nguyên
# KTDataset, load_model, evaluate_question của pyKT. Dùng cho mô hình mức KC đọc dữ
# liệu bằng KTDataset (dkt, dkt+, sakt, saint, akt, simplekt, dkvmn...); đã thử với
# dkt, akt, simplekt. Không dùng cho qikt, iekt (que_type_models), atdkt, dimkt.
import argparse, copy, gc, json, os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"            # như wandb_predict.py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from pykt.datasets.data_loader import KTDataset
from pykt.models import evaluate_question, load_model
 
 
def load_cfg(save_dir):
    """Giống wandb_predict.py: đọc config của lần huấn luyện và data_config."""
    cfg = json.load(open(os.path.join(save_dir, "config.json")))
    mc = copy.deepcopy(cfg["model_config"])
    for k in ("use_wandb", "learning_rate", "add_uuid", "l2"):
        mc.pop(k, None)
    p = cfg["params"]
    if p["model_name"] in ("saint", "sakt", "atdkt"):
        mc["seq_len"] = cfg["train_config"]["seq_len"]
    dc = copy.deepcopy(json.load(open("../configs/data_config.json"))[p["dataset_name"]])
    dc["dataset_name"] = p["dataset_name"]
    return p, mc, dc
 
 
def split_by_uid(src, n_shards, out_dir, chunksize=50_000):
    """Đọc file gốc theo khối; mỗi học sinh nằm trọn trong một shard, giữ thứ tự dòng."""
    uid = pd.read_csv(src, usecols=["uid"], dtype=str)["uid"]
    order = uid.drop_duplicates().to_numpy()
    shard_of = {u: k for k, part in enumerate(np.array_split(order, n_shards))
                for u in part}
    paths = [os.path.join(out_dir, f"qwin_{n_shards}s_{k}.csv") for k in range(n_shards)]
    for f in paths + [f + "_-1_qtest.pkl" for f in paths]:   # tránh đọc nhầm cache cũ
        if os.path.exists(f):
            os.remove(f)
    n_rows = 0
    for chunk in pd.read_csv(src, dtype=str, chunksize=chunksize):
        for k, part in chunk.groupby(chunk["uid"].map(shard_of), sort=False):
            part.to_csv(paths[k], mode="a", index=False,
                        header=not os.path.exists(paths[k]))
        n_rows += len(chunk)
    assert n_rows == len(uid)
    return paths, len(order)
 
 
def main(a):
    p, mc, dc = load_cfg(a.save_dir)
    model = load_model(p["model_name"], mc, dc, p["emb_type"], a.save_dir)
    src = os.path.join(dc["dpath"], dc["test_question_window_file"])
    paths, n_uid = split_by_uid(src, a.n_shards, a.tmp_dir or dc["dpath"])
    parts, header, lines = [], None, []
    for k, shard in enumerate(paths):
        ds = KTDataset(shard, dc["input_type"], {-1}, qtest=True)
        out = os.path.join(a.save_dir, f"{p['emb_type']}_qwin_shard{k}.txt")
        evaluate_question(model, DataLoader(ds, batch_size=a.bz, shuffle=False),
                          p["model_name"], ["late_fusion"], out)
        parts.append(pd.read_csv(out, sep="\t"))
        with open(out, encoding="utf8") as fh:            # giữ nguyên chữ số pyKT ghi
            header = fh.readline()
            lines += fh.readlines()
        del ds; gc.collect(); torch.cuda.empty_cache()
        for f in (shard, shard + "_-1_qtest.pkl", out):           # giải phóng đĩa
            if os.path.exists(f):
                os.remove(f)
        print(f"shard {k}: {len(parts[-1])} câu hỏi")
    pred = pd.concat(parts, ignore_index=True)
    assert pred["qidx"].is_unique, "một qidx xuất hiện ở hai shard"
    name = f"{p['emb_type']}_test_question_window_predictions.txt"   # tên file như pyKT
    with open(os.path.join(a.save_dir, name), "w", encoding="utf8") as fh:
        fh.write(header)
        fh.writelines(lines)
    y = pred["late_trues"].astype(int)
    s = pred["late_mean"].astype(float)
    print(f"{n_uid} học sinh, {len(pred)} câu hỏi được chấm")
    print(f"windowauclate_mean = {roc_auc_score(y, s):.6f}")
    print(f"windowacclate_mean = {accuracy_score(y, (s >= 0.5).astype(int)):.6f}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save_dir", required=True)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--bz", type=int, default=64)
    ap.add_argument("--tmp_dir", default="", help="nơi ghi shard (mặc định: dpath)")
    main(ap.parse_args())
