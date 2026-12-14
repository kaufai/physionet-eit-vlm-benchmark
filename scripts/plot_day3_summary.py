"""Generate Day 1-3 summary figure comparing Classical Physics vs Vision-Only 2D-CNN baselines
and illustrating cohort-level PEEP recruitment physiology across N=79 subjects."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_day3_summary(
    processed_dir: Path = Path("data/processed"),
    results_dir: Path = Path("results"),
) -> Path:
    cls_res = json.loads((results_dir / "classical_baselines.json").read_text(encoding="utf-8"))
    cnn_res = json.loads((results_dir / "cnn_baselines.json").read_text(encoding="utf-8"))
    state_df = pd.read_csv(processed_dir / "state_features.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    plt.rcParams.update({"font.size": 8.5})

    # ------------------------------------------------------------------
    # Panel A: Task 1 (PEEP Recruitment & Mechanics QA — Pooled OOF AUROC)
    # ------------------------------------------------------------------
    ax = axes[0]
    t1_labels = ["T1A: PEEP State\n(ZEEP vs High)", "T1B: Dorsal\nShift (Pair)", "T1C: SD-RVD\nDrop (Pair)", "T1D: EIT-Flow\nSync QC"]
    t1_keys = ["T1A_peep_state", "T1B_dorsal_increase", "T1C_sd_rvd_decrease", "T1D_eit_flow_qc"]

    # Best Classical Physics per subtask
    cls_auroc = []
    for k in t1_keys:
        best_v = max(v["auroc"] for v in cls_res["task1"][k].values())
        cls_auroc.append(best_v)
    cnn_small = [cnn_res["task1"][k]["small_cnn"]["auroc"] for k in t1_keys]
    cnn_res18 = [cnn_res["task1"][k]["resnet18"]["auroc"] for k in t1_keys]

    x = np.arange(len(t1_labels))
    w = 0.25
    b1 = ax.bar(x - w, cls_auroc, w, label="Classical Physics (Best)", color="#2563eb")
    b2 = ax.bar(x, cnn_small, w, label="Small 2D-CNN (32x32)", color="#10b981")
    b3 = ax.bar(x + w, cnn_res18, w, label="ResNet-18 (32x32)", color="#f59e0b")
    ax.axhline(0.5, color="#64748b", ls="--", lw=0.9, label="Chance (0.50)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(t1_labels, fontsize=7.5)
    ax.set_ylim(0.35, 1.12)
    ax.set_ylabel("Pooled 5-Fold OOF AUROC")
    ax.set_title("Task 1: PEEP Recruitment & Mechanics QA")
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Task 2 (Respiratory Phenotype Screening, N=79 Subject CV)
    # ------------------------------------------------------------------
    ax = axes[1]
    t2_models = [
        ("LogReg\nEIT", cls_res["task2_binary"]["logreg__EIT_only"]["auroc"], cls_res["task2_4class"]["logreg__EIT_only"]["macro_auroc_ovr"]),
        ("LogReg\nPQ", cls_res["task2_binary"]["logreg__PQ_only"]["auroc"], cls_res["task2_4class"]["logreg__PQ_only"]["macro_auroc_ovr"]),
        ("LogReg\nEIT+PQ", cls_res["task2_binary"]["logreg__EIT+PQ_physics"]["auroc"], cls_res["task2_4class"]["logreg__EIT+PQ_physics"]["macro_auroc_ovr"]),
        ("LGBM\nEIT+PQ", cls_res["task2_binary"]["lightgbm__EIT+PQ_physics"]["auroc"], cls_res["task2_4class"]["lightgbm__EIT+PQ_physics"]["macro_auroc_ovr"]),
        ("Small\n2D-CNN", cnn_res["task2_binary"]["small_cnn"]["auroc"], cnn_res["task2_4class"]["small_cnn"]["macro_auroc_ovr"]),
        ("ResNet\n18", cnn_res["task2_binary"]["resnet18"]["auroc"], cnn_res["task2_4class"]["resnet18"]["macro_auroc_ovr"]),
    ]
    x2 = np.arange(len(t2_models))
    w2 = 0.36
    m_names = [m[0] for m in t2_models]
    v_bin = [m[1] for m in t2_models]
    v_4c = [m[2] for m in t2_models]

    bb1 = ax.bar(x2 - w2 / 2, v_bin, w2, label="Task 2A: Binary (Healthy vs Risk)", color="#7c3aed")
    bb2 = ax.bar(x2 + w2 / 2, v_4c, w2, label="Task 2B: 4-Class Macro OvR", color="#ec4899")
    ax.axhline(0.5, color="#64748b", ls="--", lw=0.9)
    for bars in (bb1, bb2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x2)
    ax.set_xticklabels(m_names, fontsize=7.5)
    ax.set_ylim(0.30, 1.0)
    ax.set_ylabel("Pooled 5-Fold OOF AUROC (N=79)")
    ax.set_title("Task 2: Phenotype Screening (Zero Subject Overlap)")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Cohort Physics Check — EELI Shift & R_reo across PEEP
    # ------------------------------------------------------------------
    ax = axes[2]
    states = ["ZEEP", "PEEP_LOW", "PEEP_MID", "PEEP_HIGH"]
    med_eeli = [state_df.loc[state_df["state"] == s, "eeli_shift_vt_units"].median() for s in states]
    q25_eeli = [state_df.loc[state_df["state"] == s, "eeli_shift_vt_units"].quantile(0.25) for s in states]
    q75_eeli = [state_df.loc[state_df["state"] == s, "eeli_shift_vt_units"].quantile(0.75) for s in states]

    med_rreo = [state_df.loc[state_df["state"] == s, "r_reo_cmh2o_l_s"].median() for s in states]

    xs = np.arange(len(states))
    ax.plot(xs, med_eeli, "o-", color="#0284c7", lw=2.0, label="EELI Shift [baseline VT units]")
    ax.fill_between(xs, q25_eeli, q75_eeli, color="#0284c7", alpha=0.18)
    ax.set_ylabel("EELI Shift (Median & IQR)", color="#0284c7")
    ax.tick_params(axis="y", colors="#0284c7")
    ax.set_xticks(xs)
    ax.set_xticklabels(["ZEEP", "Low\nPEEP", "Mid\nPEEP", "High\nPEEP"], fontsize=8)
    ax.grid(alpha=0.25)

    ax_r = ax.twinx()
    ax_r.plot(xs, med_rreo, "s--", color="#dc2626", lw=2.0, label="REO Resistance R_reo [cmH2O/(L/s)]")
    ax_r.set_ylabel("R_reo [cmH2O/(L/s)]", color="#dc2626")
    ax_r.tick_params(axis="y", colors="#dc2626")
    ax.set_title("Cohort PEEP Physiology (N=79, Median)")

    lines = ax.get_lines() + ax_r.get_lines()
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper center", fontsize=7, frameon=True)

    plt.tight_layout()
    out_path = results_dir / "day3_baseline_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved Day 1-3 summary plot to {out_path}")
    return out_path


if __name__ == "__main__":
    plot_day3_summary()
