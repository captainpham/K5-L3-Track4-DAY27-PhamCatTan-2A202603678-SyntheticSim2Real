"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= float(alpha) <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận được {alpha}")

    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y)
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y)

    n_r = len(ry)
    n_s = len(sy)
    if alpha <= 0.0 or n_s == 0:
        return rX.copy(), ry.copy(), np.ones(n_r, dtype=float)

    budget = float(n_r)
    w_real = np.full(n_r, (1.0 - float(alpha)) * budget / n_r, dtype=float) if n_r > 0 else np.zeros(0, dtype=float)
    w_synth = np.full(n_s, float(alpha) * budget / n_s, dtype=float)
    return np.vstack([rX, sX]), np.concatenate([ry, sy]), np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")

    def _guard(row: dict) -> float:
        return float(row["day_clear_f1"]) if "day_clear_f1" in row else float(row["day_clear_recall"])

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_f1 = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_allowed_f1 = float(base_f1 - max_day_drop)
    min_allowed_rec = float(base_rec - max_day_drop)

    eligible: list[dict] = []
    rejected: list[dict] = []
    for row in sweep_rows:
        ok_f1 = _guard(row) + 1e-12 >= min_allowed_f1
        ok_rec = float(row["day_clear_recall"]) + 1e-12 >= min_allowed_rec
        if ok_f1 and ok_rec:
            eligible.append(row)
        else:
            rejected.append(row)

    pool = eligible if eligible else [base]
    max_nr = max(float(r["night_rain_recall"]) for r in pool)
    near_best = [r for r in pool if max_nr - float(r["night_rain_recall"]) <= 1e-9]
    best = min(near_best, key=lambda r: float(r["alpha"]))

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(base_f1),
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()

    dc_neg = (sl == 0) & (yt == 0)
    n_dc_neg = int(np.sum(dc_neg))
    nr_mask = sl == 3
    yt_nr = yt[nr_mask]
    yp_nr = yp[nr_mask]

    candidates: list[dict] = []
    for k in range(15):
        th = round(0.15 + 0.05 * k, 2)
        pred_dc_neg = (yp[dc_neg] >= th) if n_dc_neg > 0 else np.zeros(0, dtype=bool)
        dc_fpr = float(np.mean(pred_dc_neg)) if n_dc_neg > 0 else 0.0

        pred_nr = (yp_nr >= th).astype(int)
        tp = int(np.sum((yt_nr == 1) & (pred_nr == 1)))
        fp = int(np.sum((yt_nr == 0) & (pred_nr == 1)))
        fn = int(np.sum((yt_nr == 1) & (pred_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        candidates.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(dc_fpr),
        })

    eligible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if eligible:
        max_f1 = max(c["night_rain_f1"] for c in eligible)
        near_best = [c for c in eligible if max_f1 - c["night_rain_f1"] <= 1e-9]
        best = min(near_best, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))
    else:
        min_fpr = min(c["day_clear_fpr"] for c in candidates)
        near_min = [c for c in candidates if c["day_clear_fpr"] - min_fpr <= 1e-9]
        max_f1 = max(c["night_rain_f1"] for c in near_min)
        near_best = [c for c in near_min if max_f1 - c["night_rain_f1"] <= 1e-9]
        best = min(near_best, key=lambda c: (abs(c["threshold"] - 0.50), c["threshold"]))

    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y, dtype=int).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y, dtype=int).ravel()
    sl_va = np.asarray(real_val_slices, dtype=int).ravel()
    unlab_nr = np.asarray(real_unlabeled_nr, dtype=float)

    def _f1_bin(yt: np.ndarray, yp: np.ndarray) -> float:
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    def _class_balanced_weights(y: np.ndarray, target_pos_ratio: float = 0.5) -> np.ndarray:
        n = len(y)
        if n == 0:
            return np.zeros(0, dtype=float)
        pos = y == 1
        neg = y == 0
        n_pos = int(np.sum(pos))
        n_neg = int(np.sum(neg))
        if n_pos == 0 or n_neg == 0:
            return np.full(n, 1.0 / n, dtype=float)
        w = np.zeros(n, dtype=float)
        w[pos] = target_pos_ratio / n_pos
        w[neg] = (1.0 - target_pos_ratio) / n_neg
        return w

    # 1. Baseline trên dữ liệu thật để biết mốc F1 ban ngày cần bảo vệ
    base_head = train_detector_head(X_tr, y_tr)
    base_p_va = base_head.predict_proba(X_va)
    dc_m = sl_va == 0
    nr_m = sl_va == 3
    base_dc_f1 = _f1_bin(y_va[dc_m], (base_p_va[dc_m] >= 0.5).astype(int))
    # Tỷ lệ dương mục tiêu trên tập thật (tránh lệch prior khi nguồn tổng hợp mất cân bằng cực đoan)
    target_pos_ratio = float(np.clip(np.mean(y_tr == 1), 0.35, 0.65)) if len(y_tr) > 0 else 0.5

    # 2. Lọc gen_pool thích nghi theo audit_mask (nếu có) để chống nhiễu nhãn ảo giác cao
    best_iou, best_score = 0.60, 0.55
    has_audit = ("audit_mask" in gen_pack) and ("audit_is_clean" in gen_pack) and int(np.sum(gen_pack["audit_mask"])) > 0
    if has_audit:
        audit_m = np.asarray(gen_pack["audit_mask"], dtype=bool)
        audit_clean = np.asarray(gen_pack["audit_is_clean"], dtype=int)
        best_audit_key = (-1.0, -1, -1.0)
        for cand_iou in (0.55, 0.60, 0.65, 0.70, 0.75):
            for cand_sc in (0.50, 0.55, 0.60, 0.65, 0.70):
                km, rep = label_trust.filter_label_trust(
                    gen_pack, min_iou=cand_iou, min_score=cand_sc, max_ghosts=0
                )
                aq = label_trust.audit_filter_quality(km, audit_m, audit_clean)
                if aq["kept_in_audit"] >= 5:
                    # Ưu tiên precision >= 0.96, sau đó giữ nhiều mẫu sạch nhất
                    meets = 1.0 if aq["clean_precision_kept"] >= 0.96 else aq["clean_precision_kept"]
                    key = (meets, rep["kept"], aq["dirty_rejection_recall"])
                    if key > best_audit_key:
                        best_audit_key = key
                        best_iou, best_score = cand_iou, cand_sc

    trust_mask, _ = label_trust.filter_label_trust(
        gen_pack, min_iou=best_iou, min_score=best_score, max_ghosts=0
    )
    gen_keep, _ = curation.dedup_and_decontaminate(
        gen_pack["emb"], trust_mask, X_va, dup_thresh=0.95, leak_thresh=0.95
    )
    gen_X = np.asarray(gen_pack["emb"], dtype=float)[gen_keep]
    gen_y = np.asarray(gen_pack["label"], dtype=int).ravel()[gen_keep]
    if len(gen_X) > 0:
        gen_finite = np.all(np.isfinite(gen_X), axis=1) & (np.max(np.abs(gen_X), axis=1) <= 20.0)
        gen_X, gen_y = gen_X[gen_finite], gen_y[gen_finite]

    # 3. Làm sạch sim_pool + lọc thêm outlier cứng (nếu còn gai mạnh) + đa mẫu Targeted DR giảm phương sai
    sim_clean_X, sim_clean_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(sim_clean_X) >= 20:
        med = np.median(sim_clean_X, axis=0)
        mad = np.maximum(np.median(np.abs(sim_clean_X - med), axis=0), 1e-3)
        robust_ok = np.all(np.abs(sim_clean_X - med) <= 10.0 * mad, axis=1)
        if int(np.sum(robust_ok)) >= max(10, int(0.5 * len(sim_clean_X))):
            sim_clean_X = sim_clean_X[robust_ok]
            sim_clean_y = sim_clean_y[robust_ok]

    sim_dr_X = np.zeros((0, X_tr.shape[1]), dtype=float)
    sim_dr_y = np.zeros(0, dtype=int)
    if len(sim_clean_X) > 0 and len(unlab_nr) > 0:
        gap_stats = sim_adapt.estimate_real_gap(sim_clean_X, unlab_nr)
        dr_parts = [
            sim_adapt.apply_targeted_dr(sim_clean_X, gap_stats, seed=101 + k, jitter_range=0.15)
            for k in range(4)
        ]
        sim_dr_X = np.vstack(dr_parts)
        sim_dr_y = np.tile(sim_clean_y, 4)

    # Tạo các nguồn tổng hợp đã cân bằng lớp (tổng trọng số nguồn chuẩn hoá về 1.0)
    sources: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if len(gen_X) > 0 and len(sim_dr_X) > 0:
        wg = _class_balanced_weights(gen_y, target_pos_ratio)
        ws = _class_balanced_weights(sim_dr_y, target_pos_ratio)
        sources.append((
            np.vstack([gen_X, sim_dr_X]),
            np.concatenate([gen_y, sim_dr_y]),
            np.concatenate([0.5 * wg, 0.5 * ws]),
        ))
        sources.append((
            np.vstack([gen_X, sim_dr_X]),
            np.concatenate([gen_y, sim_dr_y]),
            np.concatenate([0.3 * wg, 0.7 * ws]),
        ))
    if len(sim_dr_X) > 0:
        sources.append((sim_dr_X, sim_dr_y, _class_balanced_weights(sim_dr_y, target_pos_ratio)))
    if len(gen_X) > 0:
        sources.append((gen_X, gen_y, _class_balanced_weights(gen_y, target_pos_ratio)))

    def _fit_temp(logits: np.ndarray, y_val: np.ndarray) -> float:
        # Tìm nhiệt độ T > 0 tối ưu NLL + nhẹ ưu tiên T gần 1 để hạ ECE bền vững
        best_t = 1.0
        best_loss = float("inf")
        for t in np.linspace(0.55, 2.20, 34):
            z = np.clip(logits / t, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = -float(np.mean(y_val * np.log(np.clip(p, 1e-7, 1.0)) + (1.0 - y_val) * np.log(np.clip(1.0 - p, 1e-7, 1.0))))
            reg = 0.01 * ((t - 1.0) ** 2)
            if nll + reg < best_loss:
                best_loss = nll + reg
                best_t = float(t)
        return best_t

    n_r = float(len(y_tr))
    best_obj = -1e9
    best_out = {"w": base_head.w.copy(), "b": float(base_head.b), "threshold": 0.5}

    th_grid = [round(0.20 + 0.05 * k, 2) for k in range(13)]  # 0.20 .. 0.80

    # Đánh giá cả cấu hình gốc và các cấu hình trộn tổng hợp
    cand_models: list[tuple[float, DetectorHead]] = [(0.0, base_head)]
    for sX, sy, sw_unit in sources:
        for alpha in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65):
            X_mix = np.vstack([X_tr, sX])
            y_mix = np.concatenate([y_tr, sy])
            w_mix = np.concatenate([
                np.full(len(y_tr), 1.0 - alpha, dtype=float),
                (alpha * n_r) * sw_unit,
            ])
            for l2_reg in (2.5, 4.5):
                head = train_detector_head(X_mix, y_mix, w_mix, l2_reg=l2_reg)
                cand_models.append((alpha, head))

    for alpha, head in cand_models:
        logits_va = X_va @ head.w + head.b
        temp = _fit_temp(logits_va, y_va)
        for t_use in (1.0, temp):
            w_cal = head.w / t_use
            b_cal = float(head.b / t_use)
            p_va = DetectorHead(w=w_cal, b=b_cal).predict_proba(X_va)
            ece = expected_calibration_error(y_va, p_va)
            for th in th_grid:
                dc_f1 = _f1_bin(y_va[dc_m], (p_va[dc_m] >= th).astype(int))
                nr_f1 = _f1_bin(y_va[nr_m], (p_va[nr_m] >= th).astype(int))
                # Mục tiêu bảo thủ hơn thang chấm chính thức một chút để tổng quát tốt sang tập test ẩn
                dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 14.0
                ece_pen = max(0.0, ece - 0.045) * 6.0
                th_reg = 0.015 * abs(th - 0.50)
                alpha_reg = 0.01 * alpha
                obj = nr_f1 - dc_pen - ece_pen - th_reg - alpha_reg
                if obj > best_obj:
                    best_obj = obj
                    best_out = {"w": w_cal.copy(), "b": b_cal, "threshold": float(th)}

    return best_out
