"""ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm 50% ngân sách dữ liệu.

Chấm độ bất định của det-v1 trên kho dữ liệu tổng hợp đã làm sạch, chỉ giữ 50% mẫu gần biên quyết định
nhất (|p - 0.5| nhỏ nhất), rồi so sánh đường cong trộn α cùng ngân sách với chọn ngẫu nhiên 50%
(trung bình 20 seed), hard-mining 50% cân bằng lớp, và kho đầy đủ 100%.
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


def sweep_subset(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    sl_va: np.ndarray,
    sX: np.ndarray,
    sy: np.ndarray,
) -> dict:
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sX, sy, a)
        mh = train_detector_head(Xm, ym, wm)
        probs = mh.predict_proba(X_va)
        sm = audit.slice_metrics(y_va, probs, sl_va)
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "night_rain_f1": sm["per_slice"]["night_rain"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "macro_recall": sm["macro_recall"],
            "ece": mixing.expected_calibration_error(y_va, probs),
        })
    sel = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    return {"sweep": rows, "selection": sel}


def run_hard_mining(pack_path: Path, n_random_seeds: int = 20, save_plot: Path | None = None) -> dict:
    pack = load_pack(pack_path)
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    # 1. Kho tổng hợp đã làm sạch giống hệt CP5 (curated gen + Targeted DR sim)
    tk, _ = label_trust.filter_label_trust(G)
    gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
    cur_y = np.concatenate([G["label"][gen_keep], csy])
    n_total = len(cur_y)
    k_half = n_total // 2

    # 2. Chấm điểm độ bất định của det-v1 trên toàn bộ kho tổng hợp đã làm sạch
    m_v1 = train_detector_head(X_tr, y_tr)
    v1_probs = m_v1.predict_proba(cur_X)
    margins = np.abs(v1_probs - 0.5)

    # Hard-mining 50% thuần (|p - 0.5| nhỏ nhất)
    hard_idx = np.argsort(margins, kind="mergesort")[:k_half]
    hard_X, hard_y = cur_X[hard_idx], cur_y[hard_idx]

    # Hard-mining 50% có cân bằng lớp (dùng select_informative_budget đã viết ở CP3)
    bal_mask = curation.select_informative_budget(
        cur_y, v1_probs, np.ones(n_total, dtype=bool), budget_k=k_half, min_class_ratio=0.45
    )
    bal_X, bal_y = cur_X[bal_mask], cur_y[bal_mask]

    # 3. Đánh giá full 100%, hard-mining 50%, balanced hard-mining 50% và random 50% (20 seeds)
    full_res = sweep_subset(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y)
    hard_res = sweep_subset(X_tr, y_tr, X_va, y_va, sl_va, hard_X, hard_y)
    bal_res = sweep_subset(X_tr, y_tr, X_va, y_va, sl_va, bal_X, bal_y)

    rand_runs = []
    for seed in range(n_random_seeds):
        rng = np.random.default_rng(1000 + seed)
        r_idx = rng.choice(n_total, size=k_half, replace=False)
        rand_runs.append(sweep_subset(X_tr, y_tr, X_va, y_va, sl_va, cur_X[r_idx], cur_y[r_idx]))

    rand_mean_sweep = []
    for i, a in enumerate(ALPHAS):
        nr_vals = [r["sweep"][i]["night_rain_recall"] for r in rand_runs]
        nr_f1_vals = [r["sweep"][i]["night_rain_f1"] for r in rand_runs]
        dc_f1_vals = [r["sweep"][i]["day_clear_f1"] for r in rand_runs]
        dc_rec_vals = [r["sweep"][i]["day_clear_recall"] for r in rand_runs]
        mac_vals = [r["sweep"][i]["macro_recall"] for r in rand_runs]
        ece_vals = [r["sweep"][i]["ece"] for r in rand_runs]
        rand_mean_sweep.append({
            "alpha": a,
            "night_rain_recall": float(np.mean(nr_vals)),
            "night_rain_recall_std": float(np.std(nr_vals)),
            "night_rain_f1": float(np.mean(nr_f1_vals)),
            "day_clear_f1": float(np.mean(dc_f1_vals)),
            "day_clear_f1_std": float(np.std(dc_f1_vals)),
            "day_clear_recall": float(np.mean(dc_rec_vals)),
            "macro_recall": float(np.mean(mac_vals)),
            "ece": float(np.mean(ece_vals)),
        })
    rand_sel = mixing.select_mix_ratio(rand_mean_sweep, max_day_drop=MAX_DAY_DROP)

    if save_plot is not None:
        _plot_curves(full_res["sweep"], rand_mean_sweep, hard_res["sweep"], bal_res["sweep"], save_plot)

    return {
        "dataset": pack_path.name,
        "mshv": pack.meta.get("mshv"),
        "pool_size_full": n_total,
        "pool_size_50pct": k_half,
        "hard_50_pos_ratio": float(np.mean(hard_y == 1)),
        "balanced_hard_50_pos_ratio": float(np.mean(bal_y == 1)),
        "full_pos_ratio": float(np.mean(cur_y == 1)),
        "hard_50_mean_margin": float(np.mean(margins[hard_idx])),
        "full_mean_margin": float(np.mean(margins)),
        "n_random_seeds": n_random_seeds,
        "full_100pct": full_res,
        "random_50pct_mean": {"sweep": rand_mean_sweep, "selection": rand_sel},
        "hard_mining_50pct": hard_res,
        "balanced_hard_mining_50pct": bal_res,
    }


def _plot_curves(full_s: list[dict], rand_s: list[dict], hard_s: list[dict], bal_s: list[dict], out_png: Path) -> None:
    xs = [r["alpha"] for r in full_s]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=140)

    # Panel 1: Night-Rain Recall
    ax = axes[0]
    r_nr = np.array([r["night_rain_recall"] for r in rand_s])
    r_nr_sd = np.array([r["night_rain_recall_std"] for r in rand_s])
    ax.plot(xs, [r["night_rain_recall"] for r in full_s], "k--o", label="Full 100%", alpha=0.75)
    ax.plot(xs, r_nr, "tab:blue", marker="s", label="Random 50% (mean ± 1sd)")
    ax.fill_between(xs, r_nr - r_nr_sd, r_nr + r_nr_sd, color="tab:blue", alpha=0.18)
    ax.plot(xs, [r["night_rain_recall"] for r in hard_s], "crimson", marker="^", linewidth=2, label="Hard-Mining 50% (|p-0.5|)")
    ax.plot(xs, [r["night_rain_recall"] for r in bal_s], "tab:green", marker="D", linestyle="-.", label="Balanced Hard-Mining 50%")
    ax.set_title("Night-Rain Recall theo ty le tron alpha")
    ax.set_xlabel("alpha (ty trong du lieu tong hop)")
    ax.set_ylabel("night_rain Recall")
    ax.set_ylim(0.55, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Day-Clear F1 (nhom bao ve)
    ax = axes[1]
    r_dc = np.array([r["day_clear_f1"] for r in rand_s])
    r_dc_sd = np.array([r["day_clear_f1_std"] for r in rand_s])
    base_dc = full_s[0]["day_clear_f1"]
    ax.axhline(base_dc - MAX_DAY_DROP, color="gray", linestyle=":", label=f"Nguong bao ve ({base_dc - MAX_DAY_DROP:.3f})")
    ax.plot(xs, [r["day_clear_f1"] for r in full_s], "k--o", label="Full 100%", alpha=0.75)
    ax.plot(xs, r_dc, "tab:blue", marker="s", label="Random 50% (mean ± 1sd)")
    ax.fill_between(xs, r_dc - r_dc_sd, r_dc + r_dc_sd, color="tab:blue", alpha=0.18)
    ax.plot(xs, [r["day_clear_f1"] for r in hard_s], "crimson", marker="^", linewidth=2, label="Hard-Mining 50% (|p-0.5|)")
    ax.plot(xs, [r["day_clear_f1"] for r in bal_s], "tab:green", marker="D", linestyle="-.", label="Balanced Hard-Mining 50%")
    ax.set_title("Day-Clear F1 (nhom bao ve) theo alpha")
    ax.set_xlabel("alpha (ty trong du lieu tong hop)")
    ax.set_ylabel("day_clear F1")
    ax.set_ylim(0.75, 1.01)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    res = run_hard_mining(
        LAB / "data" / "my_data",
        n_random_seeds=20,
        save_plot=LAB / "stretch" / "fig_st2_hard_mining.png",
    )
    print(
        f"Kho sạch đầy đủ: {res['pool_size_full']} mẫu (pos={res['full_pos_ratio']:.2f}, mean |p-0.5|={res['full_mean_margin']:.3f})\n"
        f"Hard-mining 50%: {res['pool_size_50pct']} mẫu (pos={res['hard_50_pos_ratio']:.2f}, mean |p-0.5|={res['hard_50_mean_margin']:.3f})\n"
        f"Balanced Hard 50%: {res['pool_size_50pct']} mẫu (pos={res['balanced_hard_50_pos_ratio']:.2f})\n"
    )
    print("alpha | Full NR / DC_F1 | Rand50 NR / DC_F1 | Hard50 NR / DC_F1 | BalHard50 NR / DC_F1")
    print("-" * 86)
    for i, a in enumerate(ALPHAS):
        f = res["full_100pct"]["sweep"][i]
        r = res["random_50pct_mean"]["sweep"][i]
        h = res["hard_mining_50pct"]["sweep"][i]
        b = res["balanced_hard_mining_50pct"]["sweep"][i]
        print(
            f"{a:5.2f} | {f['night_rain_recall']:.3f} / {f['day_clear_f1']:.3f}   | "
            f"{r['night_rain_recall']:.3f} / {r['day_clear_f1']:.3f}     | "
            f"{h['night_rain_recall']:.3f} / {h['day_clear_f1']:.3f}     | "
            f"{b['night_rain_recall']:.3f} / {b['day_clear_f1']:.3f}"
        )

    for label, block in [
        ("Full 100%", res["full_100pct"]["selection"]),
        ("Random 50% (mean)", res["random_50pct_mean"]["selection"]),
        ("Hard-Mining 50%", res["hard_mining_50pct"]["selection"]),
        ("Balanced Hard 50%", res["balanced_hard_mining_50pct"]["selection"]),
    ]:
        print(
            f"  -> {label:18s}: alpha*={block['selected_alpha']:.2f}, "
            f"NR_rec={block['selected_night_rain_recall']:.4f}, "
            f"DC_f1={block['selected_day_clear_f1']:.4f}, "
            f"rejected={block['rejected_alphas']}"
        )

    out_path = LAB / "stretch" / "st2_results.json"
    write_json(out_path, res)
    print(f"\nĐã lưu kết quả ST2 tại {out_path.relative_to(LAB)}")


if __name__ == "__main__":
    main()
