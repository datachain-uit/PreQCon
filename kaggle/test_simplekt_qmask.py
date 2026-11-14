# test_simplekt_qmask.py – kiểm thử simpleKT-C sau simplekt_qmask_patch.py (CPU hoặc GPU).
# Cần bản gốc ở pykt/models/simplekt_orig.py (chép trước khi vá). Chạy trong
# pykt-toolkit/ (đã vá, đã pip install -e .):
#   python test_simplekt_qmask.py
# In 5 dòng; cả 5 phải ĐẠT trước khi huấn luyện trên XES3G5M.
import importlib
import torch
from pykt.models import simplekt as new

DEV = new.device


def build(mod, emb_type, state=None):
    torch.manual_seed(0)
    m = mod.simpleKT(40, 120, d_model=32, n_blocks=2, dropout=0.0, d_ff=32,
                     num_attn_heads=4, seq_len=200, emb_type=emb_type).to(DEV)
    if state is None:
        torch.nn.init.normal_(m.difficult_param.weight, std=0.1)  # độ khó khác 0
    else:
        m.load_state_dict(state)
    return m.eval()


def batch(kcs, seed=1):
    """kcs: số KC của từng câu hỏi; trả về (pid, cid, r) dạng (1, L)."""
    g = torch.Generator().manual_seed(seed)
    pid = []
    for i, k in enumerate(kcs):
        pid += [i % 120] * k                               # câu liền kề khác ID
    L = len(pid)
    cid = torch.randint(0, 40, (1, L), generator=g)
    r = torch.randint(0, 2, (1, L), generator=g)
    return torch.tensor([pid]), cid, r


def run(m, pid, cid, r):
    d = {"qseqs": pid[:, :-1], "cseqs": cid[:, :-1], "rseqs": r[:, :-1],
         "shft_qseqs": pid[:, 1:], "shft_cseqs": cid[:, 1:], "shft_rseqs": r[:, 1:]}
    with torch.no_grad():
        return m({k: v.to(DEV) for k, v in d.items()}).cpu()     # (1, L)


def report(name, ok, info):
    print(f"{'ĐẠT ' if ok else 'LỖI '} {name}: {info}")
    return ok


def main():
    orig = importlib.import_module("pykt.models.simplekt_orig")
    a_new = build(new, "qid")
    st = a_new.state_dict()
    a_old, c_new = build(orig, "qid", st), build(new, "qid_qmask", st)
    res = []
    pid, cid, r = batch([1, 2, 1, 3, 1, 2, 1] * 6)
    d = (run(a_new, pid, cid, r) - run(a_old, pid, cid, r)).abs().max().item()
    res.append(report("1. emb_type qid giống pyKT gốc", d < 1e-6,   # CPU: đúng bằng 0
                      f"chênh lớn nhất {d:.2e}"))
    p1 = batch([1] * 40)
    d = (run(c_new, *p1) - run(a_new, *p1)).abs().max().item()
    res.append(report("2. câu 1 KC: qid_qmask = qid", d < 1e-6,
                      f"chênh lớn nhất {d:.2e}"))
    pid, cid, r = batch([2, 1, 2, 1, 3, 1, 2, 1] * 5)   # câu đầu chuỗi có 2 KC
    same, nxt, ok = 0.0, 1.0, True
    for pos, k in ((0, 2), (6, 3)):            # KC đầu của câu hỏi có k KC tại vị trí pos
        r2 = r.clone()
        r2[0, pos] = 1 - r2[0, pos]
        pc, pc2 = run(c_new, pid, cid, r), run(c_new, pid, cid, r2)
        dc = (pc2 - pc).abs()[0]
        same = max(same, dc[pos:pos + k].max().item())
        nxt = min(nxt, dc[pos + k].item())
        ok &= bool(torch.isfinite(pc).all() and torch.isfinite(pc2).all())
    ok &= same < 1e-7 and nxt > 1e-5          # CPU: KC cùng câu đổi đúng bằng 0
    res.append(report("3. không rò rỉ trong câu (qid_qmask)", ok,
                      f"KC cùng câu {same:.2e}, câu kế tiếp ít nhất {nxt:.2e}"))
    da = (run(a_new, pid, cid, r2) - run(a_new, pid, cid, r)).abs()[0]
    res.append(report("4. đối chứng dương (qid rò rỉ)", da[7].item() > 0,
                      f"KC thứ 2 cùng câu đổi {da[7].item():.2e}"))
    torch.manual_seed(0)
    c_tr = build(new, "qid_qmask", st).train()
    opt = torch.optim.Adam(c_tr.parameters(), lr=1e-2)
    pid, cid, _ = batch([1, 2, 1, 3, 1, 2] * 8, seed=3)
    y = (cid % 2).float()                        # nhãn học được từ KC
    yl = y.long()
    d = {"qseqs": pid[:, :-1], "cseqs": cid[:, :-1], "rseqs": yl[:, :-1],
         "shft_qseqs": pid[:, 1:], "shft_cseqs": cid[:, 1:], "shft_rseqs": yl[:, 1:]}
    d = {k: v.to(DEV) for k, v in d.items()}
    for step in range(300):
        p = c_tr(d, train=True)[0][:, 1:]
        loss = torch.nn.functional.binary_cross_entropy(p, y[:, 1:].to(DEV))
        if step == 0:
            loss0 = loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    ok = loss.item() < 0.1 and not torch.isnan(loss)
    res.append(report("5. overfit một batch (qid_qmask)", ok,
                      f"loss {loss0:.3f} -> {loss.item():.4f}"))
    print("KẾT QUẢ:", "ĐẠT cả 5" if all(res) else "CÓ LỖI – không chạy trên XES3G5M")


if __name__ == "__main__":
    main()
