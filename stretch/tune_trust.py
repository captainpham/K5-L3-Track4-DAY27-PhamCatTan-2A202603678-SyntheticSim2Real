"""ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay 60 mẫu.

Quét lưới (min_iou, min_score) trên tập con audit_mask sao cho clean_precision_kept >= 0.98
và giữ lại nhiều mẫu sạch nhất, rồi đo tác động lên kết quả CP5 ở cùng ngân sách huấn luyện.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB = Path(__file__).resolve().parent.parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack, write_json
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def evaluate_trust_thresholds(
    pack_path: Path,
    min_iou: float,
    min_score: float,
    max_ghosts: int = 0,
) -> dict:
    pack = load_pack(pack_path)
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_trust, rep_trust = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=max_ghosts
    )
    audit_q = label_trust.audit_filter_quality(keep_trust, G["audit_mask"], G["audit_is_clean"])
    gen_keep, dedup_stats = curation.dedup_and_decontaminate(G["emb"], keep_trust, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][gen_keep], sim_dr]) if int(np.sum(gen_keep)) > 0 else sim_dr
    cur_y = np.concatenate([G["label"][gen_keep], csy]) if int(np.sum(gen_keep)) > 0 else csy

    sweep = []
    heads = {}
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        heads[a] = mh
        probs = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs, sl_va)
        sweep.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "night_rain_f1": sm["per_slice"]["night_rain"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "macro_recall": sm["macro_recall"],
            "ece": mixing.expected_calibration_error(y_va, probs),
        })

    sel = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    best_a = sel["selected_alpha"]
    best_probs = heads[best_a].predict_proba(X_va)
    cal = mixing.calibrate_decision_threshold(y_va, best_probs, sl_va, max_day_fpr=0.05)

    return {
        "min_iou": min_iou,
        "min_score": min_score,
        "filter_report": rep_trust,
        "audit_quality": audit_q,
        "dedup_kept_final": dedup_stats["kept_final"],
        "selection": sel,
        "calibrated": cal,
        "selected_ece": mixing.expected_calibration_error(y_va, best_probs),
        "sweep": sweep,
    }


def plot_trust_grid(
    iou_grid: list[float],
    score_grid: list[float],
    kept_mat: np.ndarray,
    prec_mat: np.ndarray,
    best_iou: float,
    best_score: float,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=140)
    im0 = axes[0].imshow(prec_mat, origin="lower", aspect="auto", vmin=0.80, vmax=1.0, cmap="YlGn")
    axes[0].set_title("Audit Clean Precision (target >= 0.98)")
    im1 = axes[1].imshow(kept_mat, origin="lower", aspect="auto", cmap="Blues")
    axes[1].set_title("So mau gen_pool giu lai (kept)")

    bi = iou_grid.index(best_iou)
    bs = score_grid.index(best_score)
    fi = iou_grid.index(0.60)
    fs = score_grid.index(0.55)

    for ax, im in zip(axes, (im0, im1)):
        ax.set_xticks(range(len(score_grid)))
        ax.set_xticklabels([f"{s:.2f}" for s in score_grid], rotation=45, fontsize=8)
        ax.set_yticks(range(len(iou_grid)))
        ax.set_yticklabels([f"{v:.2f}" for v in iou_grid], fontsize=8)
        ax.set_xlabel("min_score")
        ax.set_ylabel("min_iou")
        ax.scatter([fs], [fi], marker="o", s=80, facecolors="none", edgecolors="tab:orange", linewidths=2, label="Fixed (0.60, 0.55)")
        ax.scatter([bs], [bi], marker="*", s=140, color="crimson", label=f"Tuned ({best_iou:.2f}, {best_score:.2f})")
        ax.legend(loc="lower left", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def tune_on_pack(pack_path: Path, target_precision: float = 0.98, save_plot: Path | None = None) -> dict:
    pack = load_pack(pack_path)
    G = pack.gen

    iou_grid = [round(0.30 + 0.05 * i, 2) for i in range(13)]    # 0.30 .. 0.90
    score_grid = [round(0.30 + 0.05 * i, 2) for i in range(13)]  # 0.30 .. 0.90

    kept_mat = np.zeros((len(iou_grid), len(score_grid)), dtype=float)
    prec_mat = np.zeros((len(iou_grid), len(score_grid)), dtype=float)

    candidates = []
    for r, min_iou in enumerate(iou_grid):
        for c, min_score in enumerate(score_grid):
            km, rep = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score, max_ghosts=0)
            aq = label_trust.audit_filter_quality(km, G["audit_mask"], G["audit_is_clean"])
            kept_mat[r, c] = rep["kept"]
            prec_mat[r, c] = aq["clean_precision_kept"]
            if aq["kept_in_audit"] > 0 and aq["clean_precision_kept"] + 1e-12 >= target_precision:
                candidates.append({
                    "min_iou": min_iou,
                    "min_score": min_score,
                    "kept": rep["kept"],
                    "clean_precision_kept": aq["clean_precision_kept"],
                    "dirty_rejection_recall": aq["dirty_rejection_recall"],
                    "kept_in_audit": aq["kept_in_audit"],
                })

    if not candidates:
        raise RuntimeError(f"Không có cặp ngưỡng nào đạt clean_precision_kept >= {target_precision}")

    # Chọn ngưỡng giữ tối đa mẫu đạt precision >= 0.98; hoà ưu tiên dirty_rejection_recall cao hơn và biên an toàn gần giữa vùng tối ưu
    max_kept = max(c["kept"] for c in candidates)
    top_cands = [c for c in candidates if c["kept"] == max_kept]
    best_cand = max(
        top_cands,
        key=lambda c: (c["dirty_rejection_recall"], c["min_iou"], c["min_score"]),
    )

    if save_plot is not None:
        plot_trust_grid(iou_grid, score_grid, kept_mat, prec_mat, best_cand["min_iou"], best_cand["min_score"], save_plot)

    fixed_eval = evaluate_trust_thresholds(pack_path, min_iou=0.60, min_score=0.55)
    tuned_eval = evaluate_trust_thresholds(pack_path, min_iou=best_cand["min_iou"], min_score=best_cand["min_score"])
    too_loose_eval = evaluate_trust_thresholds(pack_path, min_iou=0.00, min_score=0.00)
    too_tight_eval = evaluate_trust_thresholds(pack_path, min_iou=0.90, min_score=0.90)

    return {
        "dataset": pack_path.name,
        "mshv": pack.meta.get("mshv"),
        "target_precision": target_precision,
        "valid_grid_configs": len(candidates),
        "max_kept_at_target": max_kept,
        "plateau_iou_range": [min(c["min_iou"] for c in top_cands), max(c["min_iou"] for c in top_cands)],
        "plateau_score_range": [min(c["min_score"] for c in top_cands), max(c["min_score"] for c in top_cands)],
        "best_thresholds": best_cand,
        "too_loose_0.00_0.00": too_loose_eval,
        "fixed_0.60_0.55": fixed_eval,
        "tuned": tuned_eval,
        "too_tight_0.90_0.90": too_tight_eval,
        "delta_selected_night_rain_recall": (
            tuned_eval["selection"]["selected_night_rain_recall"]
            - fixed_eval["selection"]["selected_night_rain_recall"]
        ),
        "delta_calibrated_night_rain_f1": (
            tuned_eval["calibrated"]["night_rain_f1"]
            - fixed_eval["calibrated"]["night_rain_f1"]
        ),
    }


def main() -> None:
    datasets = [
        (LAB / "data" / "my_data", LAB / "stretch" / "fig_st1_trust_grid.png"),
        (LAB / "tests" / "fixtures" / "P1", None),
        (LAB / "tests" / "fixtures" / "P2", None),
    ]
    results = {}
    for p, fig_path in datasets:
        if (p / "meta.json").is_file():
            res = tune_on_pack(p, target_precision=0.98, save_plot=fig_path)
            results[p.name] = res
            b = res["best_thresholds"]
            for tag, ev in [
                ("Loose(0.00,0.00)", res["too_loose_0.00_0.00"]),
                ("Fixed(0.60,0.55)", res["fixed_0.60_0.55"]),
                (f"Tuned({b['min_iou']:.2f},{b['min_score']:.2f})", res["tuned"]),
                ("Tight(0.90,0.90)", res["too_tight_0.90_0.90"]),
            ]:
                print(
                    f"[{p.name}] {tag:17s}: kept={ev['filter_report']['kept']:3d} "
                    f"(dedup={ev['dedup_kept_final']:3d}), prec={ev['audit_quality']['clean_precision_kept']:.3f}, "
                    f"alpha*={ev['selection']['selected_alpha']:.2f}, "
                    f"NR_rec={ev['selection']['selected_night_rain_recall']:.4f}, "
                    f"DC_f1={ev['selection']['selected_day_clear_f1']:.4f}, "
                    f"cal_NR_f1={ev['calibrated']['night_rain_f1']:.4f}"
                )
            print(
                f"   -> Plateau giữ tối đa {res['max_kept_at_target']} mẫu: "
                f"min_iou∈{res['plateau_iou_range']}, min_score∈{res['plateau_score_range']}"
            )

    out_path = LAB / "stretch" / "st1_results.json"
    write_json(out_path, results)
    print(f"\nĐã lưu kết quả ST1 tại {out_path.relative_to(LAB)}")


if __name__ == "__main__":
    main()
