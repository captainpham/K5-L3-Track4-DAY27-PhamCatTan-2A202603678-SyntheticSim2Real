# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity AI Assistant.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Kiểm tra quy cách đặt tên repo và cấu trúc bài lab, giải thích các khái niệm thống kê (Kish ESS, Targeted Domain Randomization, Expected Calibration Error, temperature scaling).

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. **Kiểm chứng toàn bộ kiểm thử đơn vị và chấm thử công khai:** Chạy độc lập `python run.py test` (đạt **25/25** test), `python run.py all` (đạt CP1–CP5 trên dữ liệu riêng `MSHV = 2A202603678`) và `python evaluate.py` (đạt **69,89/70,0** điểm trên fixture P1, P2; toàn bộ 4 lỗi `B1–B4` và các tiêu chí nền tảng R1–R6 đều đạt điểm tuyệt đối).
  2. **Kiểm chứng khả năng tổng quát hóa của `build_v2_recipe` và phát hiện lỗi chia tập thử nghiệm:** Khi tự tách tập `honest_val` thành nửa validation và nửa test ẩn để kiểm tra chống overfit cho `build_v2_recipe`, lần thử đầu tách đơn giản theo `val_scenes[::2]` làm các cảnh `night_rain` bị lệch hẳn sang một phía khiến F1 = 0,0; sau khi phát hiện nguyên nhân và đổi sang tách ngẫu nhiên phân tầng trên các khung validation độc lập (chưa hề dùng khi chọn siêu tham số), `build_v2_recipe` đạt `NR_F1 = 0,967 / DC_F1 = 0,944 / ECE = 0,039` (99,7 %) trên `my_data`, và 100 % trên cả P1 (`ECE = 0,028`) lẫn P2 (`ECE = 0,040`), chứng minh không bị overfit vào `real_val`.
