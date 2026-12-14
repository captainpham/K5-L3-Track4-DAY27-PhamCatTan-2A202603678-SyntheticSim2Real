# Báo cáo Phần mở rộng (Stretch: ST1 & ST2) · Lab Day 27 (`t4d27`)

- **MSHV:** 2A202603678
- **Họ và tên:** Phạm Cát Tân
- **Lớp:** L3

---

## ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay 60 mẫu

- **Mã nguồn:** `stretch/tune_trust.py`
- **Đầu ra & biểu đồ:** `stretch/st1_results.json`, `stretch/fig_st1_trust_grid.png`
- **Lệnh tái lập:** `python stretch/tune_trust.py`

### 1. Phương pháp
Thay vì đặt cứng `(min_iou=0.60, min_score=0.55)`, script quét lưới `13 × 13` gồm `min_iou ∈ [0.30, 0.90]` và `min_score ∈ [0.30, 0.90]` (bước `0.05`, giữ `max_ghosts=0`) trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`), giữ các cặp đạt ràng buộc `clean_precision_kept >= 0.98`, chọn cấu hình giữ lại được nhiều mẫu nhất (`kept` lớn nhất; khi hòa ưu tiên `dirty_rejection_recall` cao nhất rồi chọn cặp ngưỡng chặt hơn để tăng biên an toàn).

### 2. Kết quả đo trên `data/my_data` (MSHV `2A202603678`) và đối chiếu `P1`, `P2`

| Bộ dữ liệu | Cấu hình `(min_iou, min_score)` | Mẫu giữ (sau dedup) | Audit Precision | `α*` chọn | `night_rain` Recall | `day_clear` F1 | Calibrated `night_rain` F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `my_data` | Quá lỏng `(0.00, 0.00)` | 507 (376) | 90,7 % | 0,45 | 86,67 % | 95,72 % | 80,73 % |
| `my_data` | Mặc định `(0.60, 0.55)` | 441 (310) | 100,0 % | 0,20 | 96,67 % | 95,63 % | 95,65 % |
| `my_data` | **Tự chọn `(0.70, 0.70)`** | **441 (310)** | **100,0 %** | **0,20** | **96,67 %** (`Δ = 0,00`) | **95,63 %** | **95,65 %** (`Δ = 0,00`) |
| `my_data` | Quá chặt `(0.90, 0.90)` | 30 (28) | 100,0 % | 0,20 | 96,67 % | 95,11 % | 95,65 % |
| `P1` | Mặc định `(0.60, 0.55)` vs Tự chọn `(0.75, 0.70)` | 417 vs 417 | 100,0 % | 0,20 | 95,00 % (`Δ = 0,00`) | 95,05 % | 94,83 % (`Δ = 0,00`) |
| `P2` | Mặc định `(0.60, 0.55)` vs Tự chọn `(0.65, 0.70)` | 444 vs 444 | 100,0 % | 0,20 | 96,67 % (`Δ = 0,00`) | 95,24 % | 96,67 % (`Δ = 0,00`) |

### 3. Nhận xét và cơ chế
- Trên `data/my_data`, phân phối mẫu sạch và mẫu lỗi trong tập kiểm tay 60 mẫu tách bạch rõ: mọi mẫu sạch có `IoU ∈ [0,778, 0,953]` và `verifier_score ∈ [0,727, 0,965]`, trong khi các mẫu lỗi không-ghost đều có `IoU <= 0,006`. Do đó tồn tại một **vùng cao nguyên tối ưu (plateau)** rộng `min_iou ∈ [0,30, 0,70]` và `min_score ∈ [0,30, 0,70]` cùng giữ tối đa **441/640** mẫu với Precision = **100,0 %**, khiến cặp tự chọn `(0,70, 0,70)` cho cùng kết quả CP5 với mặc định `(0,60, 0,55)` (`Δ night_rain Recall = 0,00`), nhưng có **biên an toàn chống ảo giác chặt hơn** (+0,10 IoU, +0,15 score).
- Ngược lại, nếu đặt ngưỡng quá lỏng `(0,00, 0,00)`, Audit Precision tụt xuống **90,7 %**, kéo `night_rain` Recall tụt **-10,00 điểm %** (86,67 %) và Calibrated `night_rain` F1 tụt tới **-14,92 điểm %** (80,73 %). Nếu đặt quá chặt `(0,90, 0,90)`, gần 93 % mẫu sạch bị vứt bỏ (chỉ còn 30 mẫu `gen_pool`, trên P1 làm tụt `night_rain` Recall từ 95,00 % xuống 93,33 %).
- **Bài học thiết kế:** Không nên mở lưới `min_iou` xuống quá thấp (ví dụ `0,05`) vì tập kiểm tay chỉ có 60 mẫu có thể bị "overfit ngưỡng" khi để lọt 1–2 mẫu lệch hộp nằm ngoài `audit_mask`; giới hạn lưới hợp lý `[0,30, 0,90]` kết hợp ưu tiên ngưỡng chặt hơn khi hòa giúp chọn được cặp `(0,70, 0,70)` vừa giữ đủ mẫu sạch vừa an toàn trên dữ liệu mới.

---

## ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm 50 % ngân sách

- **Mã nguồn:** `stretch/hard_mining.py`
- **Đầu ra & biểu đồ:** `stretch/st2_results.json`, `stretch/fig_st2_hard_mining.png`
- **Lệnh tái lập:** `python stretch/hard_mining.py`

### 1. Phương pháp
Trên kho dữ liệu tổng hợp đã làm sạch đầy đủ (**717 mẫu** = 310 `gen_clean` + 407 `sim_targeted_dr`, tỷ lệ dương `0,50`), dùng `det-v1` (huấn luyện chỉ trên `real_train`) để tính xác suất dự đoán `p` và khoảng cách tới biên quyết định `|p - 0,5|`. Sau đó giữ lại đúng **50 % (358 mẫu)** theo 3 chiến lược và so sánh đường cong trộn `α` ở cùng ngân sách (`make_same_budget_mix`) với kho đầy đủ 100 %:
1. **Random 50 %:** lấy ngẫu nhiên 358 mẫu, lặp lại trên **20 seed** độc lập để tính trung bình ± độ lệch chuẩn.
2. **Hard-Mining 50 % (`|p - 0,5|` nhỏ nhất):** chỉ giữ 358 mẫu bất định nhất gần biên (`mean |p - 0,5| = 0,166` so với `0,294` của kho đầy đủ; tỷ lệ dương tự nhiên đạt `0,49`).
3. **Balanced Hard-Mining 50 %:** dùng `select_informative_budget(..., min_class_ratio=0.45)` để đảm bảo cân bằng lớp (tỷ lệ dương `0,49`, cho kết quả trùng khớp với Hard-Mining 50 % trên dữ liệu này).

### 2. So sánh đường cong trộn `α` ở cùng ngân sách huấn luyện (`data/my_data`)

| `α` | Full 100 % (717 mẫu) `NR_rec / DC_F1` | Random 50 % (TB 20 seed) `NR_rec / DC_F1` | Hard-Mining 50 % (358 mẫu) `NR_rec / DC_F1` |
|---:|---:|---:|---:|
| `0,00` | `0,617 / 0,975` | `0,617 / 0,975` | `0,617 / 0,975` |
| `0,10` | `0,933 / 0,962` | `0,927 / 0,961` | `0,917 / 0,962` |
| `0,20` | `0,967 / 0,956` | `0,967 / 0,953` | `0,933 / 0,951` |
| `0,30` | `0,967 / 0,937` | `0,972 / 0,937` | `0,967 / 0,951` |
| `0,45` | `0,983 / 0,912` *(loại)* | `0,983 / 0,916` *(loại)* | **`0,983 / 0,945` *(đạt)*** |
| `0,65` | `1,000 / 0,896` *(loại)* | `0,999 / 0,897` *(loại)* | `0,983 / 0,917` *(loại)* |
| `0,85` | `1,000 / 0,839` *(loại)* | `1,000 / 0,847` *(loại)* | `1,000 / 0,880` *(loại)* |

**Điểm chọn tối ưu dưới ràng buộc bảo vệ `day_clear_f1 >= 0,9353` (`max_day_drop = 4,0 %`):**
- **Full 100 % (717 mẫu):** `α* = 0,20` → `night_rain_recall = 96,67 %`, `day_clear_f1 = 95,63 %` (loại `[0,45, 0,65, 0,85]`).
- **Random 50 % (358 mẫu, TB 20 seed):** `α* = 0,30` → `night_rain_recall = 97,17 %`, `day_clear_f1 = 93,75 %` (loại `[0,45, 0,65, 0,85]`).
- **Hard-Mining 50 % (358 mẫu):** **`α* = 0,45`** → **`night_rain_recall = 98,33 %`** (**+1,67 điểm %** so với Full 100 % và **+1,16 điểm %** so với Random 50 %), trong khi **`day_clear_f1 = 94,54 %`** vẫn an toàn trên ngưỡng bảo vệ (chỉ loại `[0,65, 0,85]`).

### 3. Nhận xét và giải thích cơ chế
- Ở vùng `α` thấp (`0,10–0,20`), Random 50 % và Full 100 % tăng `night_rain_recall` nhanh hơn nhẹ vì chứa cả các mẫu tổng hợp "dễ / chuẩn tâm lớp đêm mưa" giúp dịch chuyển siêu phẳng nhanh ở trọng số nhỏ.
- Tuy nhiên từ `α >= 0,30` trở lên, **Hard-Mining 50 % vượt trội rõ rệt về khả năng chống quên nhóm ban ngày (`catastrophic forgetting`)**: tại `α = 0,30`, `day_clear_f1` cao hơn **+1,4 điểm %** (`95,1 %` vs `93,7 %`); tại `α = 0,45`, Hard-Mining là phương pháp duy nhất đạt **`night_rain_recall = 98,33 %`** mà vẫn giữ `day_clear_f1 = 94,54 %` (trong khi Full 100 % và Random 50 % đều rớt xuống `91,2–91,6 %` và bị loại); ngay cả ở `α = 0,85`, Hard-Mining vẫn bảo toàn `day_clear_f1` cao hơn Random 50 % tới **+3,3 điểm %** (`88,0 %` vs `84,7 %`).
- **Lý do:** Loại bỏ 50 % mẫu tổng hợp "quá dễ / quá xa biên" ngăn không cho mô hình bị kéo lệch thái quá về phân phối đêm mưa, đồng thời tập trung toàn bộ ngân sách cập nhật vào các mẫu sát biên quyết định giúp tinh chỉnh siêu phẳng sắc nét hơn mà chỉ cần dùng **một nửa lượng dữ liệu tổng hợp** (tiết kiệm 50 % chi phí lưu trữ/xử lý).
