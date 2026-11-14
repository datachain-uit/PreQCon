# simplekt_qmask_patch.py – thêm emb_type "qid_qmask" (simpleKT-C) vào pyKT eec087e.
# Quy tắc C: khi dự đoán một KC của câu hỏi q, attention chỉ nhìn các tương tác của
# những câu hỏi đứng trước q, không nhìn KC khác của chính q. Một câu hỏi = một đoạn
# liên tiếp có cùng ID câu hỏi trong chuỗi mở rộng KC; quy ước này dùng cả khi huấn
# luyện lẫn khi predict all-in-one. emb_type "qid" (simpleKT gốc, biến thể A) giữ nguyên.
# Chạy trong pykt-toolkit/, ngay sau git checkout eec087e:
#   cp pykt/models/simplekt.py pykt/models/simplekt_orig.py
#   python simplekt_qmask_patch.py pykt/models/simplekt.py
import sys

MARK = "# PATCHED: simplekt_qmask_patch.py (02/11)\n"
EDITS = [
    ("        target = torch.cat((r[:,0:1], rshft), dim=1)\n",
     "        target = torch.cat((r[:,0:1], rshft), dim=1)\n"
     "        gmask = None\n"
     "        if self.emb_type.find(\"qmask\") != -1:     # simpleKT-C\n"
     "            gmask = question_mask(pid_data)\n"),
    ('if emb_type in ["qid", "qidaktrasch", "qid_scalar", "qid_norasch"]:',
     'if emb_type in ["qid", "qidaktrasch", "qid_scalar", "qid_norasch", "qid_qmask"]:'),
    ("d_output = self.model(q_embed_data, qa_embed_data)",
     "d_output = self.model(q_embed_data, qa_embed_data, gmask)"),
    ("def forward(self, q_embed_data, qa_embed_data):",
     "def forward(self, q_embed_data, qa_embed_data, gmask=None):"),
    ("x = block(mask=0, query=x, key=x, values=y, apply_pos=True)",
     "x = block(mask=0, query=x, key=x, values=y, apply_pos=True, gmask=gmask)"),
    ("def forward(self, mask, query, key, values, apply_pos=True):",
     "def forward(self, mask, query, key, values, apply_pos=True, gmask=None):"),
    ("        if mask == 0:  # If 0, zero-padding is needed.\n",
     "        if gmask is not None:  # simpleKT-C: chỉ nhìn các câu hỏi đứng trước\n"
     "            query2 = self.masked_attn_head(query, key, values,\n"
     "                mask=gmask.unsqueeze(1), zero_pad=True, rowzero=True)\n"
     "        elif mask == 0:  # If 0, zero-padding is needed.\n"),
    ("def forward(self, q, k, v, mask, zero_pad):",
     "def forward(self, q, k, v, mask, zero_pad, rowzero=False):"),
    ("mask, self.dropout, zero_pad)",
     "mask, self.dropout, zero_pad, rowzero)"),
    ("def attention(q, k, v, d_k, mask, dropout, zero_pad):",
     "def attention(q, k, v, d_k, mask, dropout, zero_pad, rowzero=False):"),
    ("    scores = dropout(scores)\n",
     "    if rowzero:  # hàng không được nhìn vị trí nào (câu hỏi đầu chuỗi): ra 0\n"
     "        scores = scores * mask.any(dim=-1, keepdim=True).to(scores.dtype)\n"
     "    scores = dropout(scores)\n"),
]
TAIL = '''

def question_mask(pid):
    """(BS, L, L): True khi vị trí j thuộc một câu hỏi đứng trước câu hỏi của vị trí i.
    Câu hỏi = đoạn liên tiếp có cùng ID câu hỏi trong chuỗi mở rộng KC."""
    new = torch.ones_like(pid)
    new[:, 1:] = (pid[:, 1:] != pid[:, :-1]).long()
    g = torch.cumsum(new, dim=1)                       # số thứ tự câu hỏi trong chuỗi
    return g.unsqueeze(1) < g.unsqueeze(2)             # [b, i, j] = g_j < g_i
'''


def main(path):
    src = open(path, encoding="utf-8").read()
    if src.startswith(MARK):
        sys.exit(f"{path} đã được vá trước đó; chép lại bản gốc rồi chạy lại")
    for old, new in EDITS:
        n = src.count(old)
        if n != 1:
            sys.exit(f"không vá được: tìm thấy {n} chỗ cho {old.strip()[:60]!r}")
        src = src.replace(old, new)
    open(path, "w", encoding="utf-8").write(MARK + src + TAIL)
    print(f"đã vá {path}: {len(EDITS)} chỗ sửa và hàm question_mask")


if __name__ == "__main__":
    main(sys.argv[1])
