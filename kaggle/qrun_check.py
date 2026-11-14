# qrun_check.py – kiểm quy ước "một câu hỏi = đoạn liên tiếp cùng ID câu hỏi" của
# simpleKT-C trên dữ liệu pyKT (CPU, vài phút). Chạy ở thư mục chứa hai file:
#   python qrun_check.py --data_dir <thư mục có train_valid_sequences.csv>
# Đếm hai loại sai lệch so với nhóm câu hỏi thật:
#   gộp: hai lần trả lời khác nhau của cùng một câu đứng liền nhau bị coi là một câu
#        (mất một ít thông tin, không rò rỉ);
#   tách: các KC của một câu không cùng ID hoặc không liền nhau (phải bằng 0).
import argparse, os
import pandas as pd


def count(path, key):
    n = merge = split = 0
    for ch in pd.read_csv(path, chunksize=20_000, usecols=["questions", key]):
        for qs, ks in zip(ch["questions"], ch[key]):
            q = [int(x) for x in qs.split(",")]
            k = [int(x) for x in ks.split(",")]
            m = [i for i, x in enumerate(q) if x != -1]
            for a, b in zip(m[:-1], m[1:]):
                same_q = q[a] == q[b]
                if key == "is_repeat":           # train: KC thứ 2+ có is_repeat = 1
                    same_occ = k[b] == 1
                else:                            # test window: cùng chỉ số câu hỏi
                    same_occ = k[a] == k[b]
                merge += same_q and not same_occ
                split += same_occ and not same_q
            n += len(m)
    return n, merge, split


def main(a):
    for f, key in (("train_valid_sequences.csv", "is_repeat"),
                   ("test_question_window_sequences.csv", "qidxs")):
        path = os.path.join(a.data_dir, f)
        if not os.path.exists(path):
            print(f"bỏ qua {f}: không có file")
            continue
        n, merge, split = count(path, key)
        print(f"{f}: {n} vị trí; gộp {merge} ({merge / n:.4%}); tách {split}")
    print("Dùng được simpleKT-C nếu 'tách' = 0 ở cả hai file và 'gộp' dưới 1%.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    main(ap.parse_args())
