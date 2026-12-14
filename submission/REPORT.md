# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603678
- **Họ và tên:** Phạm Cát Tân
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa trên tập kiểm định sẽ **tăng ảo** (cao hơn thực tế đáng kể), vì các khung hình kế tiếp trong cùng một cảnh video rất giống nhau bị tách vào cả tập huấn luyện lẫn tập kiểm định (rò rỉ cảnh), khiến mô hình chỉ cần ghi nhớ cảnh thay vì tổng quát hóa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Do `gen_pool` chứa nhiều nhãn ảo giác (thiếu vật, lệch hộp, vật ma không nhãn), việc trộn thẳng sẽ bơm tín hiệu nhiễu vào tập huấn luyện, làm Recall đêm mưa tăng kém hoặc bất ổn, đồng thời kéo giảm chất lượng/tăng báo động giả ở nhóm ban ngày. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | **Không.** Việc lặp lại 24 khung có sẵn chỉ tăng trọng số của đúng 24 cảnh đó chứ không bổ sung thêm góc nhìn hay sự đa dạng mới; mô hình dễ overfit và cỡ mẫu hiệu dụng Kish (`ESS`) sẽ nhỏ hơn nhiều so với 360 lượt danh nghĩa. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Cách thêm nhiễu **khớp thống kê của log đêm mưa thật chưa gán nhãn** (`Targeted DR`) sẽ cho kết quả tốt hơn hẳn, vì nó căn chỉnh đúng thang đo và tỷ lệ rớt tín hiệu thực tế; ngược lại nhiễu quá rộng (dropout 78 %, biên độ ±340 %) sẽ phá hủy đặc trưng hữu ích. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Các chỉ số trên nhóm ban ngày bảo vệ (`day_clear`), đặc biệt là **`day_clear_f1`**, **`day_clear_precision`** (và `day_clear_recall` / tỷ lệ báo động giả `day_clear_fpr`), sẽ tụt mạnh trên tập kiểm định thật do phân phối huấn luyện bị lệch hẳn sang dữ liệu tổng hợp đêm mưa. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **98,89 %** (`0,988889`), đêm mưa `night_rain` = **61,67 %** (`0,616667`), `macro_recall` = **89,31 %** (`0,893056`).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **90,91 %** (`0,909091`), độ thổi phồng `optimism_gap` = **+29,24 điểm %** (`+0,292424`).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  1. **Điểm tổng (`overall` Recall = 91,50 % trên 612 mẫu)** bị chi phối áp đảo bởi nhóm chiếm đa số là `day_clear` (360/612 mẫu, Recall 98,89 %) cùng `day_occluded` (100 %) và `night_clear` (96,67 %), nên sự tụt dốc nghiêm trọng của ca hiếm `night_rain` (chỉ 120 mẫu, Recall 61,67 %, F1 64,91 %) bị "pha loãng" trong con số trung bình toàn cục.
  2. **Chia sai theo khung (`leaky_split`)** xẻ đôi **216 cảnh video** giữa train và val (`leaked_val_frames = 432/432`, tỷ lệ rò rỉ **100 %**). Do các khung kề nhau trong cùng một cảnh đêm mưa có phông nền, góc chiếu và đặc trưng gần như trùng khớp, mô hình chỉ cần ghi nhớ cảnh trong tập huấn luyện rồi đạt Recall ảo 90,91 % trên tập kiểm định — che giấu hoàn toàn mức giảm gần **30 điểm %** thực tế khi gặp cảnh đêm mưa mới.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** mẫu | Kho dữ liệu AI sinh ca đêm mưa ban đầu chứa nhiều nhãn ảo giác, mẫu rò rỉ tập val và mẫu gần trùng lặp. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại **199** mẫu (thiếu vật: **66**, lệch hộp `low_iou`: **66**, vật ma `ghost`: **67**); còn lại **441** mẫu (`retention_rate = 68,91 %`) | Precision mẫu sạch trên tập kiểm tay = **100,0 %** (`1,0`, 49/49 mẫu giữ đều sạch), tỷ lệ loại mẫu bẩn (`dirty_rejection_recall`) = **100,0 %**, nhiễu còn sót (`residual_noise_rate`) = **0,0 %**. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại **131** mẫu (rò rỉ tập val `dropped_val_leak`: **26**, trùng lặp nội bộ `dropped_duplicate`: **105**); còn lại **310** mẫu sạch độc lập (chọn theo ngân sách bất định `informative_budget`: **140** mẫu) | Loại sạch 26 mẫu có cosine `>= 0,95` với tập kiểm định thật (tránh rò rỉ ngầm) và 105 mẫu gần trùng lặp để tránh lặp thừa thông tin. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **ESS = 215,27** (`215,274021`) | So với số lượt danh nghĩa = **852,0** lượt (`fresh_equal_count_ess = 852,0`). Dù nhân bản ×15 làm tổng lượt mẫu tăng lên 852, công thức Kish `ESS = (Σ w_i)^2 / Σ w_i^2` bị bình phương trọng số `15^2 = 225` ở mẫu số kéo tụt mạnh, khiến lượng thông tin hiệu dụng chỉ còn **25,3 %** so với 852 mẫu độc lập thật sự. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **18,75 %** (`0,1875`), khoảng cách chuẩn L2 `mean_l2_gap` = **9,199351** (sau khi `sanitize_sim_pool` loại 9 khung chứa `NaN/Inf` và 4 khung outlier vượt `|x| > 20`, giữ lại **407/420** khung Sim hợp lệ).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - **`real_only`:** `night_rain` Recall = **61,67 %**, `day_clear` Recall = **98,89 %** (F1 = **97,53 %**), `macro_recall` = **89,31 %**.
  - **`raw_sim`:** `night_rain` Recall = **68,33 %** (+6,67 điểm %), nhưng **`day_clear` Recall sập thảm hại xuống 36,11 %** (F1 chỉ còn **45,45 %**), `macro_recall` tụt xuống **74,58 %**. Nguyên nhân: đặc trưng 3D Simulator gốc quá "sạch", lệch trung bình rất lớn (`mean_l2_gap = 9,20`), khác hẳn thang đo từng kênh và hoàn toàn thiếu hiện tượng rớt tín hiệu cảm biến (`dropout_p = 18,75 %`), nên khi ép mô hình học biên quyết định chung với Sim gốc thì siêu phẳng phân loại bị kéo lệch nghiêm trọng, phá hỏng cả nhóm ban ngày.
  - **`wide_dr`:** `night_rain` Recall = **88,33 %**, `day_clear` Recall = **97,22 %** (F1 = **95,63 %**), `macro_recall` = **94,72 %**. Nhờ căn chỉnh sơ bộ và thêm nhiễu ngẫu nhiên nên cải thiện rõ so với `raw_sim`, nhưng dải nhiễu quá rộng (dropout 78 %, biên độ ±340 %) làm nhòe tín hiệu đặc trưng quan trọng nên `night_rain` vẫn kém hơn `targeted_dr` tới **8,33 điểm %**.
  - **`targeted_dr`:** `night_rain` Recall vọt lên **96,67 %** (**+35,00 điểm %** so với `real_only`, **+28,33 điểm %** so với `raw_sim`), `day_clear` Recall giữ ở **95,00 %** (F1 = **93,70 %**), và `macro_recall` đạt cao nhất **96,39 %** vì phân phối Sim được chuẩn hóa từng kênh khớp đúng `real_active_mean/std` rồi áp đúng tỷ lệ dropout `18,75 %`.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,20** (`20 %`); các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, ngưỡng tối thiểu cho phép = **93,53 %**): **`[0,45, 0,65, 0,85]`** (tương ứng `day_clear_f1` tụt xuống 91,16 %, 89,64 % và 83,94 %; riêng `α = 0,30` hòa `night_rain_recall = 96,67 %` với `α = 0,20` nên theo quy tắc hòa ưu tiên `α` nhỏ hơn, chọn `α* = 0,20` đồng thời giữ `day_clear_f1` cao hơn rõ rệt: 95,63 % vs 93,73 %).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,70** (tại ngưỡng này `night_rain_f1 = 95,65 %`, `night_rain_recall = 91,67 %`, `day_clear_precision = 94,71 %` và FPR ban ngày = **5,00 %** `0,05` đúng giới hạn `<= 0,05`), sai số hiệu chuẩn `ECE` = **0,040897** (~4,09 %).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **61,67 %**, F1 ban ngày = **97,53 %**.
  - Oversample dữ liệu thật ×15 (cùng ngân sách): đêm mưa = **80,00 %**, F1 ban ngày = **96,74 %** (tăng hạn chế do trần `ESS = 215,27`).
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **60,00 %** (thậm chí tụt thấp hơn `v1`), F1 ban ngày = **70,38 %** (rớt **-27,15 điểm %** vì nhãn ảo giác + Sim chưa làm sạch/chưa DR).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,20`: đêm mưa = **96,67 %** (**+35,00 điểm %** so với `v1` tại ngưỡng 0,5; đạt **91,67 %** Recall và **95,65 %** F1 sau hiệu chuẩn ngưỡng 0,70), F1 ban ngày = **95,63 %** (chỉ giảm 1,91 điểm %, an toàn trong giới hạn 4,0 %).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành?
  - Vì khi tăng `α` lên `0,45 → 0,65 → 0,85`, `corrupted_synth_test_recall` vẫn tiếp tục giữ ở mức rất cao (**93,42 % → 94,74 % → 92,76 %**), tạo cảm giác giả rằng trộn càng nhiều dữ liệu tổng hợp (ví dụ `α = 0,65`) thì mô hình càng mạnh. Thực chất mô hình chỉ đang khớp tốt hơn với chính phân phối ảnh tổng hợp nằm trong tập kiểm tra bị nhiễm, trong khi trên dữ liệu thật nhóm bảo vệ `day_clear_f1` đã sụp từ **97,53 %** xuống **89,64 %** (tại `α = 0,65`) và **83,94 %** (tại `α = 0,85`).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **`B1` (`starter/audit.py` · `optimism_gap`):** Trừ ngược dấu `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, khiến độ thổi phồng do rò rỉ cảnh hiện số âm (`-0,2924` thay vì `+0,2924`), làm hiểu sai hướng tác động của rò rỉ dữ liệu.
  - **`B2` (`starter/label_trust.py` · `box_area`):** Nhân trực tiếp `(x2 - x1) * (y2 - y1)` mà không kẹp âm về `0.0`. Khi gặp hộp không hợp lệ/không giao nhau có cả `x2 < x1` và `y2 < y1`, hai số âm nhân nhau ra diện tích **dương giả**, làm sai hoàn toàn phép tính `box_iou` và lọt qua cổng lọc thiếu vật.
  - **`B3` (`starter/sim_adapt.py` · `channel_mean_std`):** Tính `X.mean()` và `X.std()` gom toàn bộ ma trận thành một hằng số duy nhất cho mọi chiều thay vì tính riêng theo từng kênh (`axis=0`), phá hủy toàn bộ bước chuẩn hóa theo kênh của `estimate_real_gap` và `apply_targeted_dr`.
  - **`B4` (`starter/mixing.py` · `expected_calibration_error`):** Lấy trung bình cộng đều qua các bin không rỗng (`np.mean(errs)`) thay vì nhân trọng số theo tỷ lệ mẫu `n_b / N` của mỗi bin, khiến một bin rất thưa (chỉ vài mẫu) có sai số lớn bóp méo nghiêm trọng chỉ số `ECE`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 — Đúng:** Chia theo khung làm `night_rain` Recall nhảy vọt từ **61,67 %** (`honest`) lên **90,91 %** (`leaky`), tạo `optimism_gap = +29,24 điểm %` vì toàn bộ 432/432 khung val bị rò rỉ từ 216 cảnh chung với tập train.
  2. **Dự đoán 2 — Đúng (thậm chí mức hại nặng hơn dự kiến):** Trộn thẳng dữ liệu chưa lọc ở `α = 0,30` kéo `night_rain` Recall tụt nhẹ từ **61,67 %** xuống **60,00 %** và đánh sập `day_clear_f1` từ **97,53 %** xuống **70,38 %** (-27,15 điểm %), chứng minh nhãn ảo giác (199/640 mẫu `gen_pool`) + Sim chưa thích nghi gây hại nghiêm trọng nếu bỏ qua khâu lọc.
  3. **Dự đoán 3 — Đúng:** Nhân bản ×15 đạt danh nghĩa **852 lượt** nhưng `ESS` chỉ còn **215,27** (~25,3 %) và `night_rain` Recall chỉ tăng lên **80,00 %**, thấp hơn nhiều so với **96,67 %** khi bổ sung dữ liệu tổng hợp sạch và đa dạng.
  4. **Dự đoán 4 — Đúng:** `targeted_dr` đạt `night_rain` Recall **96,67 %** và `macro_recall` **96,39 %**, vượt rõ `wide_dr` (**88,33 %** và **94,72 %**) nhờ giữ đúng thống kê kênh thật và đúng tỷ lệ dropout **18,75 %**. Lưu ý một điểm thú vị hơi khác kỳ vọng ban đầu là `wide_dr` giữ `day_clear_f1` (95,63 %) nhỉnh hơn một chút so với `targeted_dr` ở cố định `α = 0,35` (93,70 %), nhưng khi kết hợp chọn tỷ lệ trộn tối ưu `α* = 0,20` thì `targeted_dr` đạt cả hai mục tiêu vượt trội (`night_rain` 96,67 % và `day_clear_f1` 95,63 %).
  5. **Dự đoán 5 — Đúng:** Khi đẩy `α = 0,85`, `day_clear_f1` tụt mạnh từ **97,53 %** xuống **83,94 %** (-13,59 điểm %) và `day_clear_recall` tụt từ **98,89 %** xuống **82,78 %** — phát tín hiệu cảnh báo quên nhóm cũ rõ ràng và kịp thời loại các mốc `α >= 0,45`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Đưa gói bàn giao `results/candidate_v2.json` (`α* = 0,20`, ngưỡng hiệu chuẩn `0,70`, `ECE = 0,0409`) vào **phát lại nhật ký thực tế (log replay)** và **kiểm thử vòng kín (closed-loop simulation)** với đầy đủ điều kiện biên: mưa to kết hợp chói đèn pha, vật che khuất bán phần (`day_occluded`), và chuyển cảnh liên tục ngày/đêm.
  - Theo dõi các chỉ số an toàn cấp hệ thống (tỷ lệ phanh khẩn cấp giả trên đường quang ban ngày tương ứng `day_clear_fpr <= 5 %`, thời gian phát hiện sớm người đi bộ/xe đạp ở khoảng cách phanh an toàn, độ ổn định hộp giới hạn qua nhiều khung liên tiếp) và thiết lập **cổng phát hành (release gate)** kèm kịch bản triển khai bóng (`shadow mode`) / rollback về `det-v1` nếu phát sinh suy giảm ngoài thực địa.
