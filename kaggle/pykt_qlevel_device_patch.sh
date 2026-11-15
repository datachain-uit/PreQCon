#!/usr/bin/env bash
# pykt_qlevel_device_patch.sh – vá lỗi thiết bị CPU/GPU của qikt, iekt ở pyKT eec087e:
# batch của KTQueDataset nằm ở CPU còn mô hình ở GPU. Bản vá chỉ chuyển tensor sang
# thiết bị của mô hình (cùng nội dung các lệnh sed Kiệt dùng ngày 01/11). Đã thử trên
# CPU: dự đoán và loss một bước giống hệt bản gốc. Chạy trong pykt-toolkit/, ngay sau
# git checkout eec087e:   bash pykt_qlevel_device_patch.sh
set -e
M=pykt/models
grep -q "PATCHED-DEVICE" $M/iekt.py && { echo "đã vá trước đó"; exit 0; }
L='        data = {k: (v.to(next(self.parameters()).device)'
L="$L if isinstance(v, torch.Tensor) else v) for k, v in data.items()}"
for f in $M/qikt.py $M/iekt.py; do
  sed -i "/def predict_one_step(/a\\$L" $f
  sed -i "/def train_one_step(/a\\$L" $f
done
D='seq_num.to(next(self.parameters()).device).unsqueeze(-1)'
sed -i "s/seq_num.unsqueeze(-1)/$D/g" $M/iekt.py
A='concept_avg = (concept_emb_sum \/ concept_num)'
sed -i "s/$A/concept_num = concept_num.to(concept_emb_sum.device)\n        $A/g" \
  $M/que_base_model.py
# iekt.py gốc không có ký tự xuống dòng cuối file: thêm \n trước dòng đánh dấu
printf '\n# PATCHED-DEVICE (pykt_qlevel_device_patch.sh)\n' >> $M/iekt.py
echo "đã vá qikt.py, iekt.py, que_base_model.py"
