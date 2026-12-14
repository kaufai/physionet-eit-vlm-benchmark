"""Construct Task 1 (PEEP Recruitment & Mechanics QA) and Task 2 (Respiratory Phenotype Screening) datasets.

Exports:
  - data/processed/task1_qa.jsonl        : Objective, physics-grounded multimodal QA pairs (for VLM & baselines)
  - data/processed/task1_tabular.csv     : Structured tabular view of Task 1 sub-tasks for Classical & CNN baselines
  - data/processed/task2_subjects.csv    : Subject-level Task 2 dataset with fold assignments
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.splits import load_splits

TRANSITION_PAIRS = (
    ("ZEEP", "PEEP_HIGH"),
    ("ZEEP", "PEEP_MID"),
    ("PEEP_LOW", "PEEP_HIGH"),
)


def _fmt_sensor_block(row: pd.Series, include_peep: bool = True) -> str:
    parts = []
    if include_peep:
        parts.append(f"Airway PEEP={row['peep_cmh2o']:.2f} cmH2O (swing={row['p_swing_cmh2o']:.2f} cmH2O)")
    parts.extend(
        [
            f"VT={row['vt_l']:.2f} L",
            f"RR={row['rr_bpm']:.1f} bpm (I:E={row['ie_ratio']:.2f})",
            f"R_dyn={row['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s)",
            f"R_reo={row['r_reo_cmh2o_l_s']:.2f} cmH2O/(L/s)" if np.isfinite(row["r_reo_cmh2o_l_s"]) else "R_reo=N/A",
            f"tau_E={row['tau_e_s']:.2f} s" if np.isfinite(row["tau_e_s"]) else "tau_E=N/A",
            f"C_proxy={row['c_proxy_l_cmh2o']:.3f} L/cmH2O" if np.isfinite(row["c_proxy_l_cmh2o"]) else "C_proxy=N/A",
            f"CoV_y={row['cov_y_pct']:.1f}% (Ventral={row['ventral_share_pct']:.1f}%, Dorsal={row['dorsal_share_pct']:.1f}%, V/D={row['vd_ratio']:.2f})",
            f"GI={row['gi_index']:.3f}",
            f"SD_RVD={row['sd_rvd_pct']:.1f}% (D-V delay={row['rvd_d_minus_v_pct']:+.1f}%)",
            f"EIT-Flow r={row['eit_flow_r']:.2f}",
        ]
    )
    return "; ".join(parts)


def build_task_datasets(
    processed_dir: str | Path = "data/processed",
) -> dict[str, int]:
    processed_dir = Path(processed_dir)
    state_df = pd.read_csv(processed_dir / "state_features.csv")
    subj_df = pd.read_csv(processed_dir / "subject_features.csv")
    splits = load_splits(processed_dir / "splits_5fold.json")
    s2f = {int(k): int(v) for k, v in splits["subject_to_fold"].items()}

    state_df["fold"] = state_df["subject_id"].map(s2f)
    subj_df["fold"] = subj_df["subject_id"].map(s2f)
    subj_df.to_csv(processed_dir / "task2_subjects.csv", index=False)

    # Index state rows by (subject_id, state)
    by_key = {(int(r["subject_id"]), r["state"]): r for _, r in state_df.iterrows()}
    subject_ids = sorted(state_df["subject_id"].unique().astype(int).tolist())

    qa_records: list[dict[str, Any]] = []
    tabular_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Task 1A: PEEP State Identification from Functional EIT (ZEEP vs PEEP_HIGH)
    # (Pressure withheld from text prompt so model relies on EIT + flow/timing)
    # ------------------------------------------------------------------
    for sid in subject_ids:
        fold = s2f[sid]
        for st, label in [("ZEEP", 0), ("PEEP_HIGH", 1)]:
            r = by_key[(sid, st)]
            ans = "High-PEEP" if label == 1 else "ZEEP"
            sensor_no_peep = _fmt_sensor_block(r, include_peep=False)
            prompt = (
                "Inspect this 3-panel clinical EIT dashboard (Panel 1: Tidal Variation & CoV; "
                "Panel 2: Regional Ventilation Delay RVD40; Panel 3: 3-breath EIT, Flow, and Pressure waveforms) "
                "along with the physiological metrics (airway pressure level redacted from text):\n"
                f"{sensor_no_peep}\n"
                "Question: Does this recording represent baseline ZEEP (~0 cmH2O) or High-PEEP (~10-12 cmH2O CPAP)? "
                "Answer with 'ZEEP' or 'High-PEEP' after brief grounded reasoning."
            )
            cot = (
                f"Regional Pattern: CoV_y is {r['cov_y_pct']:.1f}% (dorsal share {r['dorsal_share_pct']:.1f}%), "
                f"GI={r['gi_index']:.3f}, SD_RVD={r['sd_rvd_pct']:.1f}%. "
                f"Mechanics Alignment: VT={r['vt_l']:.2f} L, R_dyn={r['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s), "
                f"and Panel 3 pressure baseline sits at ~{r['peep_cmh2o']:.1f} cmH2O. "
                f"Conclusion: {ans}."
            )
            qa_records.append(
                {
                    "id": f"T1A_S{sid:02d}_{st}",
                    "subtask": "T1A_peep_state",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st,
                    "state_b": None,
                    "images": [r["dashboard_path"]],
                    "prompt": prompt,
                    "answer": ans,
                    "label": label,
                    "cot_reference": cot,
                }
            )
            tabular_rows.append(
                {
                    "id": f"T1A_S{sid:02d}_{st}",
                    "subtask": "T1A_peep_state",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st,
                    "state_b": "",
                    "label": label,
                }
            )

    # ------------------------------------------------------------------
    # Task 1B (Dorsal Ventilation Increase) & Task 1C (SD_RVD Homogenization)
    # across (ZEEP->PEEP_HIGH), (ZEEP->PEEP_MID), (PEEP_LOW->PEEP_HIGH)
    # ------------------------------------------------------------------
    for sid in subject_ids:
        fold = s2f[sid]
        for st_a, st_b in TRANSITION_PAIRS:
            ra = by_key[(sid, st_a)]
            rb = by_key[(sid, st_b)]
            d_dorsal = float(rb["dorsal_share_pct"] - ra["dorsal_share_pct"])
            d_cov = float(rb["cov_y_pct"] - ra["cov_y_pct"])
            d_rvd = float(rb["sd_rvd_pct"] - ra["sd_rvd_pct"])
            d_gi = float(rb["gi_index"] - ra["gi_index"])

            # T1B: Did dorsal ventilation share increase?
            lbl_dorsal = int(d_dorsal > 0.0)
            ans_dorsal = "Yes" if lbl_dorsal == 1 else "No"
            prompt_b = (
                "Compare State A (first image) and State B (second image) for the same subject under increasing PEEP.\n"
                f"State A metrics: {_fmt_sensor_block(ra, include_peep=True)}\n"
                f"State B metrics: {_fmt_sensor_block(rb, include_peep=True)}\n"
                "Question: Did dorsal ventilation share increase from State A to State B (indicating dorsal recruitment)? "
                "Answer 'Yes' or 'No' with brief Regional Pattern -> Mechanics Alignment -> Conclusion reasoning."
            )
            cot_b = (
                f"Regional Pattern: Dorsal share moved from {ra['dorsal_share_pct']:.1f}% to {rb['dorsal_share_pct']:.1f}% "
                f"(delta={d_dorsal:+.1f}%, CoV_y delta={d_cov:+.1f}%). "
                f"Mechanics Alignment: PEEP increased from {ra['peep_cmh2o']:.1f} to {rb['peep_cmh2o']:.1f} cmH2O "
                f"with EELI shift={rb['eeli_shift_vt_units'] - ra['eeli_shift_vt_units']:+.2f} VT units and GI delta={d_gi:+.3f}. "
                f"Conclusion: {ans_dorsal}."
            )
            qa_records.append(
                {
                    "id": f"T1B_S{sid:02d}_{st_a}_to_{st_b}",
                    "subtask": "T1B_dorsal_increase",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st_a,
                    "state_b": st_b,
                    "images": [ra["dashboard_path"], rb["dashboard_path"]],
                    "prompt": prompt_b,
                    "answer": ans_dorsal,
                    "label": lbl_dorsal,
                    "delta_value": round(d_dorsal, 3),
                    "cot_reference": cot_b,
                }
            )
            tabular_rows.append(
                {
                    "id": f"T1B_S{sid:02d}_{st_a}_to_{st_b}",
                    "subtask": "T1B_dorsal_increase",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st_a,
                    "state_b": st_b,
                    "label": lbl_dorsal,
                }
            )

            # T1C: Did SD_RVD decrease (more synchronous regional inflation)?
            lbl_rvd = int(d_rvd < 0.0)
            ans_rvd = "Yes" if lbl_rvd == 1 else "No"
            prompt_c = (
                "Compare State A (first image) and State B (second image) for the same subject under increasing PEEP.\n"
                f"State A metrics: {_fmt_sensor_block(ra, include_peep=True)}\n"
                f"State B metrics: {_fmt_sensor_block(rb, include_peep=True)}\n"
                "Question: Did regional ventilation delay heterogeneity (SD_RVD) decrease from State A to State B? "
                "Answer 'Yes' or 'No' with brief Regional Pattern -> Mechanics Alignment -> Conclusion reasoning."
            )
            cot_c = (
                f"Regional Pattern: SD_RVD changed from {ra['sd_rvd_pct']:.1f}% to {rb['sd_rvd_pct']:.1f}% "
                f"(delta={d_rvd:+.1f}%). "
                f"Mechanics Alignment: PEEP rose from {ra['peep_cmh2o']:.1f} to {rb['peep_cmh2o']:.1f} cmH2O "
                f"and R_dyn shifted from {ra['r_dyn_cmh2o_l_s']:.2f} to {rb['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s). "
                f"Conclusion: {ans_rvd}."
            )
            qa_records.append(
                {
                    "id": f"T1C_S{sid:02d}_{st_a}_to_{st_b}",
                    "subtask": "T1C_sd_rvd_decrease",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st_a,
                    "state_b": st_b,
                    "images": [ra["dashboard_path"], rb["dashboard_path"]],
                    "prompt": prompt_c,
                    "answer": ans_rvd,
                    "label": lbl_rvd,
                    "delta_value": round(d_rvd, 3),
                    "cot_reference": cot_c,
                }
            )
            tabular_rows.append(
                {
                    "id": f"T1C_S{sid:02d}_{st_a}_to_{st_b}",
                    "subtask": "T1C_sd_rvd_decrease",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st_a,
                    "state_b": st_b,
                    "label": lbl_rvd,
                }
            )

    # ------------------------------------------------------------------
    # Task 1D: Cross-Modal EIT-Flow Consistency / Signal Quality QA (all 316 states)
    # ------------------------------------------------------------------
    for sid in subject_ids:
        fold = s2f[sid]
        for st in ("ZEEP", "PEEP_LOW", "PEEP_MID", "PEEP_HIGH"):
            r = by_key[(sid, st)]
            r_val = float(r["eit_flow_r"]) if np.isfinite(r["eit_flow_r"]) else 0.0
            lbl_qc = int(r_val >= 0.85)
            ans_qc = "Yes" if lbl_qc == 1 else "No"
            # Withhold exact eit_flow_r from prompt so the model inspects Panel 3 waveforms!
            prompt_d = (
                "Inspect Panel 3 (Synchronized Waveforms) of this 3-panel clinical EIT dashboard showing "
                "Global EIT dZ overlaid with Airway Flow Q(t) and Pressure P(t).\n"
                f"Context: PEEP={r['peep_cmh2o']:.1f} cmH2O, VT={r['vt_l']:.2f} L, RR={r['rr_bpm']:.1f} bpm, "
                f"GI={r['gi_index']:.3f}, SD_RVD={r['sd_rvd_pct']:.1f}%.\n"
                "Question: Is the global EIT aeration waveform strongly consistent with the airway flow tidal cycle "
                "(high synchrony, Pearson r >= 0.85, no major belt-contact or motion artifact)? Answer 'Yes' or 'No'."
            )
            cot_d = (
                f"Regional Pattern: TV map ROI covers {r['roi_area_pct']:.1f}% of thoracic grid with GI={r['gi_index']:.3f}. "
                f"Mechanics Alignment: Global EIT dZ tracks integrated airway flow with Pearson r={r_val:.2f}. "
                f"Conclusion: {ans_qc}."
            )
            qa_records.append(
                {
                    "id": f"T1D_S{sid:02d}_{st}",
                    "subtask": "T1D_eit_flow_qc",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st,
                    "state_b": None,
                    "images": [r["dashboard_path"]],
                    "prompt": prompt_d,
                    "answer": ans_qc,
                    "label": lbl_qc,
                    "eit_flow_r": round(r_val, 4),
                    "cot_reference": cot_d,
                }
            )
            tabular_rows.append(
                {
                    "id": f"T1D_S{sid:02d}_{st}",
                    "subtask": "T1D_eit_flow_qc",
                    "subject_id": sid,
                    "fold": fold,
                    "state_a": st,
                    "state_b": "",
                    "label": lbl_qc,
                }
            )

    qa_path = processed_dir / "task1_qa.jsonl"
    with open(qa_path, "w", encoding="utf-8") as f:
        for rec in qa_records:
            f.write(json.dumps(rec) + "\n")

    tab_df = pd.DataFrame(tabular_rows)
    tab_df.to_csv(processed_dir / "task1_tabular.csv", index=False)

    summary = tab_df.groupby("subtask")["label"].agg(["count", "mean"]).to_dict(orient="index")
    print(f"Built Task 1 QA dataset: {len(qa_records)} total pairs -> {qa_path}")
    for k, v in summary.items():
        print(f"  {k:22s}: n={int(v['count']):3d}, positive_rate={v['mean']:.3f}")
    print(f"Built Task 2 subject dataset: {len(subj_df)} subjects -> {processed_dir / 'task2_subjects.csv'}")
    return {k: int(v["count"]) for k, v in summary.items()}


if __name__ == "__main__":
    build_task_datasets()
