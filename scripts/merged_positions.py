#!/usr/bin/env python3
"""
Mục 5.1: tỉ lệ vị trí test bị simpleKT-PQC (grouping) gộp nhầm.

Định nghĩa (khớp Mục 4.3 của bài):
  simpleKT-PQC chia đoạn bằng cách gộp các dòng liên tiếp có cùng question ID.
  Với KC đã được pyKT mở rộng (is_repeat = 1 là dòng KC thừa của cùng một lần
  làm bài), việc gộp là đúng. Nhưng nếu hai LẦN LÀM BÀI liên tiếp (is_repeat = 0)
  cùng một câu hỏi, lần sau bị gộp vào lần trước: đó là "vị trí bị gộp".

Đầu vào : file chuỗi test của pyKT (mặc định data/assist2009/test_sequences.csv)
          cột cần có: questions, is_repeat; cột selectmasks (nếu có) dùng để
          tách vị trí được chấm (graded, selectmask = 1) với không chấm.
Đầu ra  : <out_dir>/merged_positions.json và merged_positions.csv

Chạy ở gốc repo:
  python merged_positions.py \
      --test_csv data/assist2009/test_sequences.csv \
      --dataset assist2009 --out_dir results/assist2009 \
      --expect_graded_total 52378 --expect_graded_merged 6

Kiểm tra chéo trên XES3G5M (bài: 10 424 / 1 099 197 câu graded, 1.04% mọi vị trí):
  python merged_positions.py --test_csv data/xes3g5m/test_sequences.csv \
      --dataset xes3g5m --out_dir results/xes3g5m \
      --expect_graded_total 1099197 --expect_graded_merged 10424
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd


def parse_list(s):
    """'1,2,-1' -> np.array([1, 2, -1]). Bỏ phần tử rỗng."""
    return np.array([int(float(x)) for x in str(s).split(",") if x.strip() != ""])


def count_student(qs, rep, sel):
    """Duyệt một chuỗi; trả về bộ đếm ở mức lần-làm-bài (attempt) và mức dòng."""
    keep = qs != -1                                  # bỏ padding
    qs, rep, sel = qs[keep], rep[keep], sel[keep]

    c = dict(rows=len(qs), attempts=0, merged=0,
             g_attempts=0, g_merged=0, merged_rows=0, anomalies=0)
    prev_q = None          # question ID của lần làm bài liền trước
    cur_merged = False     # lần làm bài hiện tại có bị gộp không
    cur_graded = False
    for q, r, s in zip(qs, rep, sel):
        if r == 0:                                   # bắt đầu một lần làm bài mới
            cur_merged = prev_q is not None and q == prev_q
            cur_graded = s == 1
            c["attempts"] += 1
            c["g_attempts"] += int(cur_graded)
            c["merged"] += int(cur_merged)
            c["g_merged"] += int(cur_merged and cur_graded)
            prev_q = q
        else:                                        # dòng KC thừa của lần hiện tại
            if prev_q is None or q != prev_q:
                c["anomalies"] += 1                  # is_repeat = 1 nhưng khác câu hỏi
        c["merged_rows"] += int(cur_merged)
    return c


def main(a):
    df = pd.read_csv(a.test_csv, dtype=str)
    for col in ("questions", "is_repeat"):
        if col not in df.columns:
            sys.exit(f"Thiếu cột '{col}' trong {a.test_csv}. Cột có: {list(df.columns)}. "
                     "Không có is_repeat thì không phân biệt được dòng KC mở rộng "
                     "với lần làm lại, nên script dừng thay vì đoán.")
    has_sel = "selectmasks" in df.columns
    if not has_sel:
        print("Cảnh báo: không có cột selectmasks, coi mọi vị trí là graded.")

    tot = dict(rows=0, attempts=0, merged=0, g_attempts=0, g_merged=0,
               merged_rows=0, anomalies=0)
    for _, r in df.iterrows():
        qs, rep = parse_list(r["questions"]), parse_list(r["is_repeat"])
        sel = parse_list(r["selectmasks"]) if has_sel else np.ones_like(qs)
        assert len(qs) == len(rep) == len(sel), "các cột có độ dài khác nhau"
        for k, v in count_student(qs, rep, sel).items():
            tot[k] += v

    pct = lambda x, n: 100.0 * x / n if n else float("nan")
    res = {
        "dataset": a.dataset,
        "test_csv": a.test_csv,
        "n_sequences": int(len(df)),
        "rows_total": tot["rows"],
        "attempts_total": tot["attempts"],
        "avg_kc_per_attempt": tot["rows"] / tot["attempts"],
        "merged_attempts_all": tot["merged"],
        "pct_merged_all_positions": pct(tot["merged"], tot["attempts"]),
        "graded_attempts": tot["g_attempts"],
        "merged_attempts_graded": tot["g_merged"],
        "pct_merged_graded": pct(tot["g_merged"], tot["g_attempts"]),
        "merged_rows": tot["merged_rows"],
        "pct_merged_rows": pct(tot["merged_rows"], tot["rows"]),
        "anomalies_is_repeat": tot["anomalies"],
    }

    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\n=> % vị trí bị gộp (graded + ungraded, mức lần làm bài): "
          f"{res['pct_merged_all_positions']:.4f}%  "
          f"(làm tròn: {res['pct_merged_all_positions']:.2f}%)")
    print(f"=> % câu graded bị gộp (immediate repeats): "
          f"{res['pct_merged_graded']:.4f}%")

    # Kiểm tra chéo với số trong bài
    ok = True
    if a.expect_graded_total is not None:
        good = res["graded_attempts"] == a.expect_graded_total
        ok &= good
        print(f"[{'OK' if good else 'LỆCH'}] graded = {res['graded_attempts']} "
              f"(bài: {a.expect_graded_total})")
    if a.expect_graded_merged is not None:
        good = res["merged_attempts_graded"] == a.expect_graded_merged
        ok &= good
        print(f"[{'OK' if good else 'LỆCH'}] graded bị gộp = "
              f"{res['merged_attempts_graded']} (bài: {a.expect_graded_merged})")
    if a.expect_kc_per_q is not None:
        good = abs(res["avg_kc_per_attempt"] - a.expect_kc_per_q) < 0.01
        ok &= good
        print(f"[{'OK' if good else 'LỆCH'}] KC/lần làm bài = "
              f"{res['avg_kc_per_attempt']:.3f} (bài: {a.expect_kc_per_q})")
    if tot["anomalies"]:
        print(f"Cảnh báo: {tot['anomalies']} dòng is_repeat=1 khác câu hỏi của lần "
              "làm bài trước; kiểm tra lại ý nghĩa cột is_repeat.")

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "merged_positions.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    pd.DataFrame([res]).to_csv(os.path.join(a.out_dir, "merged_positions.csv"), index=False)
    print(f"\nĐã ghi {a.out_dir}/merged_positions.json và .csv")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_csv", default="data/assist2009/test_sequences.csv")
    ap.add_argument("--dataset", default="assist2009")
    ap.add_argument("--out_dir", default="results/assist2009")
    ap.add_argument("--expect_graded_total", type=int, default=None)
    ap.add_argument("--expect_graded_merged", type=int, default=None)
    ap.add_argument("--expect_kc_per_q", type=float, default=None,
                    help="KC trung bình mỗi câu theo bài (ASSIST2009: 1.197)")
    main(ap.parse_args())