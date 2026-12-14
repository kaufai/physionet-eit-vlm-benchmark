"""Day 7 Visuals: Master 5-Family Benchmark Comparison + Anti-Red-Flag Check #2 + 3 Clinical Case Studies."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def plot_master_benchmark(results_dir: Path = Path("results")) -> Path:
    cls_res = json.loads((results_dir / "classical_baselines.json").read_text(encoding="utf-8"))
    cnn_res = json.loads((results_dir / "cnn_baselines.json").read_text(encoding="utf-8"))
    zs_res = json.loads((results_dir / "vlm_zeroshot_ablation.json").read_text(encoding="utf-8"))
    ql_res = json.loads((results_dir / "qlora_5fold_results.json").read_text(encoding="utf-8"))["metrics"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)
    plt.rcParams.update({"font.size": 8.3})

    # ------------------------------------------------------------------
    # Panel A: Task 1 (PEEP Recruitment & Mechanics QA — Pooled OOF AUROC)
    # ------------------------------------------------------------------
    ax = axes[0]
    t1_keys = ["T1A_peep_state", "T1B_dorsal_increase", "T1C_sd_rvd_decrease", "T1D_eit_flow_qc"]
    t1_lbls = ["T1A\nPEEP State", "T1B\nDorsal Shift", "T1C\nSD-RVD Drop", "T1D\nEIT-Flow QC"]

    families = [
        ("Classical Physics", "#2563eb", [max(v["auroc"] for v in cls_res["task1"][k].values()) for k in t1_keys]),
        ("2D-CNN (Best)", "#10b981", [max(v["auroc"] for v in cnn_res["task1"][k].values()) for k in t1_keys]),
        ("Text-Only Qwen3.5", "#94a3b8", [zs_res[k]["text_only"]["auroc"] for k in t1_keys]),
        ("Zero-Shot VLM", "#f59e0b", [zs_res[k]["vlm_zero_shot"]["auroc"] for k in t1_keys]),
        ("4-bit QLoRA VLM", "#dc2626", [ql_res[k]["qlora_vlm"]["auroc"] for k in t1_keys]),
    ]

    x = np.arange(len(t1_keys))
    w = 0.16
    for idx, (name, col, vals) in enumerate(families):
        offset = (idx - 2) * w
        bars = ax.bar(x + offset, vals, w, label=name, color=col)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax.axhline(0.5, color="#475569", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(t1_lbls)
    ax.set_ylim(0.25, 1.15)
    ax.set_ylabel("Pooled 5-Fold OOF AUROC")
    ax.set_title("A. Task 1: PEEP Recruitment & Mechanics QA")
    ax.legend(loc="lower right", fontsize=6.8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Task 2 (Respiratory Phenotype Screening, N=79 Subject CV)
    # ------------------------------------------------------------------
    ax = axes[1]
    t2_names = ["Classical\n(EIT LogReg)", "2D-CNN\n(Small CNN)", "Text-Only\nQwen3.5", "Zero-Shot\nVLM", "4-bit QLoRA\nVLM"]
    t2a_vals = [
        cls_res["task2_binary"]["logreg__EIT_only"]["auroc"],
        cnn_res["task2_binary"]["small_cnn"]["auroc"],
        zs_res["T2A_binary_screening"]["text_only"]["auroc"],
        zs_res["T2A_binary_screening"]["vlm_zero_shot"]["auroc"],
        ql_res["T2A_binary_screening"]["qlora_vlm"]["auroc"],
    ]
    t2b_vals = [
        cls_res["task2_4class"]["lightgbm__PQ_only"]["macro_auroc_ovr"],
        cnn_res["task2_4class"]["small_cnn"]["macro_auroc_ovr"],
        zs_res["T2B_4class_phenotype"]["text_only"]["macro_auroc_ovr"],
        zs_res["T2B_4class_phenotype"]["vlm_zero_shot"]["macro_auroc_ovr"],
        ql_res["T2B_4class_phenotype"]["qlora_vlm"]["macro_auroc_ovr"],
    ]
    x2 = np.arange(len(t2_names))
    w2 = 0.35
    b1 = ax.bar(x2 - w2 / 2, t2a_vals, w2, label="Task 2A: Binary (Healthy vs Risk)", color="#7c3aed")
    b2 = ax.bar(x2 + w2 / 2, t2b_vals, w2, label="Task 2B: 4-Class Macro OvR", color="#ec4899")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.5, color="#475569", ls="--", lw=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(t2_names, fontsize=7.5)
    ax.set_ylim(0.25, 0.90)
    ax.set_ylabel("Pooled 5-Fold OOF AUROC (N=79)")
    ax.set_title("B. Task 2: Phenotype Screening (Small-N Reality)")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Anti-Red-Flag Check #2 — Image-Shuffle Ablation (Zero-Shot & QLoRA VLM)
    # ------------------------------------------------------------------
    ax = axes[2]
    chk_keys = ["T1A_peep_state", "T1B_dorsal_increase", "T1C_sd_rvd_decrease", "T1D_eit_flow_qc"]
    chk_lbls = ["T1A\nPEEP State", "T1B\nDorsal Shift", "T1C\nSD-RVD Drop", "T1D\nEIT-Flow QC"]
    zs_true = [zs_res[k]["vlm_zero_shot"]["auroc"] for k in chk_keys]
    zs_shuf = [zs_res[k]["vlm_shuffled_image"]["auroc"] for k in chk_keys]
    q_true = [ql_res[k]["qlora_vlm"]["auroc"] for k in chk_keys]
    q_shuf = [ql_res[k]["qlora_shuffled_image"]["auroc"] for k in chk_keys]

    x3 = np.arange(len(chk_keys))
    w3 = 0.20
    b1 = ax.bar(x3 - 1.5 * w3, zs_true, w3, label="Zero-Shot VLM (True)", color="#f59e0b")
    b2 = ax.bar(x3 - 0.5 * w3, zs_shuf, w3, label="Zero-Shot VLM (Shuffled)", color="#fde68a", edgecolor="#b45309", lw=0.7)
    b3 = ax.bar(x3 + 0.5 * w3, q_true, w3, label="QLoRA VLM (True)", color="#dc2626")
    b4 = ax.bar(x3 + 1.5 * w3, q_shuf, w3, label="QLoRA VLM (Shuffled)", color="#94a3b8")
    for bars in (b1, b2, b3, b4):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    # Highlight the two biggest visual drops
    for i in (2, 3):
        dz = zs_true[i] - zs_shuf[i]
        ax.text(x3[i] - w3, max(zs_true[i], zs_shuf[i]) + 0.09, f"Δ={dz:+.2f}", ha="center", va="bottom",
                fontsize=7.0, fontweight="bold", color="#b45309")
    ax.axhline(0.5, color="#475569", ls="--", lw=0.8)
    ax.set_xticks(x3)
    ax.set_xticklabels(chk_lbls)
    ax.set_ylim(0.25, 1.05)
    ax.set_ylabel("Pooled 5-Fold OOF AUROC")
    ax.set_title("C. Anti-Red-Flag Check #2 (Image-Shuffle Ablation)")
    ax.legend(loc="lower right", fontsize=6.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_path = results_dir / "master_benchmark_comparison.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved master benchmark comparison plot -> {out_path}")
    return out_path


def plot_clinical_case_studies(
    processed_dir: Path = Path("data/processed"),
    results_dir: Path = Path("results"),
) -> Path:
    """Create 3-row composite figure of the 3 clinical case studies from real 3-panel dashboards."""
    cases = [
        (
            "Case Study 1: Dorsal Lung Recruitment Under High-PEEP (S59, Healthy) — ΔDorsal = +8.18%, ΔCoV-y = +3.09%, ΔEELI = +0.57 VT, ΔR_reo = -2.19 cmH2O/(L/s)",
            processed_dir / "dashboards/S59_ZEEP.png",
            "S59 — ZEEP Baseline (P=0.1 cmH2O, r=0.95)",
            processed_dir / "dashboards/S59_PEEP_HIGH.png",
            "S59 — High-PEEP (P=5.5 cmH2O, r=0.98): Dorsal Shift & Airway Stenting",
        ),
        (
            "Case Study 2: Belt-Contact / Waveform Discordance Failure — Real QC Artifacts Detected by Multimodal EIT+Flow Inspection",
            processed_dir / "dashboards/S52_PEEP_HIGH.png",
            "S52 — High-PEEP (Vaper): Phase-Inverted EIT vs Flow (r = -0.40)",
            processed_dir / "dashboards/S71_PEEP_LOW.png",
            "S71 — Low-PEEP (Smoker): Belt Slip / Shrunken ROI 25.8% (r = -0.10)",
        ),
        (
            "Case Study 3: Healthy vs. Asthmatic Ventilation Heterogeneity — Uniform vs. Heterogeneous Spatial GI & Regional Inflation Delay",
            processed_dir / "dashboards/S15_ZEEP.png",
            "S15 — Healthy Control (ZEEP): Uniform GI = 0.268, SD-RVD = 6.35%",
            processed_dir / "dashboards/S18_ZEEP.png",
            "S18 — Asthmatic Subject (ZEEP): Elevated GI = 0.379, SD-RVD = 9.26%",
        ),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(15.5, 12.2), dpi=140, facecolor="#0b0f19")
    plt.subplots_adjust(left=0.015, right=0.985, top=0.93, bottom=0.02, wspace=0.04, hspace=0.22)

    for row_idx, (row_title, p_left, t_left, p_right, t_right) in enumerate(cases):
        for col_idx, (img_p, sub_t) in enumerate([(p_left, t_left), (p_right, t_right)]):
            ax = axes[row_idx, col_idx]
            ax.imshow(Image.open(img_p).convert("RGB"))
            ax.set_title(sub_t, color="#e2e8f0", fontsize=9.5, fontweight="bold", pad=5)
            ax.axis("off")
        # Row banner above each pair
        y_pos = axes[row_idx, 0].get_position().y1 + 0.026
        fig.text(0.5, y_pos, row_title, color="#38bdf8", fontsize=10.0, fontweight="bold", ha="center", va="bottom")

    out_path = results_dir / "clinical_case_studies.png"
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved clinical case studies figure -> {out_path}")
    return out_path


if __name__ == "__main__":
    plot_master_benchmark()
    plot_clinical_case_studies()
