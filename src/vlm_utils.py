"""Shared utilities for Qwen/Qwen3.5-2B multimodal inference, calibrated scoring, and prompt construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

MODEL_DIR = Path("models/Qwen3.5-2B")

# Linear modules covering BOTH full-attention (q/k/v/o) AND Gated DeltaNet linear-attention
# (in_proj_qkv/out_proj) + MLP layers in Qwen3.5-2B.
QWEN35_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_qwen35(
    model_dir: str | Path = MODEL_DIR,
    quantization: str = "4bit",
    device_index: int = 0,
) -> tuple[Any, Any]:
    """Load local Qwen/Qwen3.5-2B in 4-bit NF4 or BF16 strictly offline (`use_kernels=False`)."""
    model_dir = str(model_dir)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    load_kwargs: dict[str, Any] = dict(
        device_map={"": device_index},
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
    )
    if quantization == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization != "bf16":
        raise ValueError(f"Unsupported quantization: {quantization}")

    model = AutoModelForImageTextToText.from_pretrained(model_dir, **load_kwargs)
    return model, processor


def build_multimodal_inputs(
    processor: Any,
    user_text: str,
    images: list[Image.Image] | None = None,
    assistant_prefix: str = "",
    system_text: str = (
        "You are a senior cardiopulmonary physiology and Electrical Impedance Tomography (EIT) specialist. "
        "Reason strictly from the provided EIT maps, synchronized waveforms, and airway mechanics."
    ),
) -> dict[str, torch.Tensor]:
    """Construct Qwen3.5 chat inputs with optional images and optional assistant prefix (e.g. 'Answer: ')."""
    content: list[dict[str, Any]] = []
    if images:
        for img in images:
            content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": user_text})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_text}]},
        {"role": "user", "content": content},
    ]
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if assistant_prefix:
        text = text + assistant_prefix

    if images:
        inputs = processor(text=[text], images=images, return_tensors="pt")
    else:
        inputs = processor(text=[text], return_tensors="pt")
    return inputs


@torch.inference_mode()
def score_choice_probs(
    model: Any,
    processor: Any,
    user_text: str,
    candidate_letters: list[str],
    images: list[Image.Image] | None = None,
    assistant_prefix: str = "Answer:",
) -> np.ndarray:
    """Compute exact calibrated softmax probabilities over BPE-aligned single-token choice letters.

    NOTE: Qwen3.5 BPE tokenizes 'Answer: A' as ['Answer', ':', ' A'] (NOT ['Answer', ':', ' ', 'A']).
    Therefore we feed `assistant_prefix='Answer:'` (no trailing space) and score [' A', ' B', ...].
    """
    tok = processor.tokenizer
    use_leading_space = assistant_prefix.endswith(":")
    cand_strs = [f" {ch}" if use_leading_space else ch for ch in candidate_letters]
    cand_ids = [tok.encode(s, add_special_tokens=False)[0] for s in cand_strs]
    inputs = build_multimodal_inputs(
        processor, user_text=user_text, images=images, assistant_prefix=assistant_prefix
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    logits = model(**inputs, use_cache=False).logits[0, -1, cand_ids].float()
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return probs


@torch.inference_mode()
def generate_cot(
    model: Any,
    processor: Any,
    user_text: str,
    images: list[Image.Image] | None = None,
    max_new_tokens: int = 128,
) -> str:
    """Generate a grounded clinical Chain-of-Thought response."""
    inputs = build_multimodal_inputs(processor, user_text=user_text, images=images)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    return processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0].strip()


# ------------------------------------------------------------------
# Structured Prompt Builders (shared across Day 4 Zero-Shot & Day 5 QLoRA)
# ------------------------------------------------------------------

def fmt_state_metrics(
    row: pd.Series,
    include_peep: bool = True,
    include_dorsal: bool = True,
    include_rvd: bool = True,
    include_r: bool = False,
) -> str:
    """Format quantitative physiological metrics with explicit task-specific redactions."""
    parts = []
    if include_peep:
        parts.append(f"PEEP={row['peep_cmh2o']:.2f} cmH2O (swing={row['p_swing_cmh2o']:.2f} cmH2O)")
    parts.append(f"VT={row['vt_l']:.2f} L")
    parts.append(f"RR={row['rr_bpm']:.1f} bpm (I:E={row['ie_ratio']:.2f})")
    if np.isfinite(row["r_dyn_cmh2o_l_s"]):
        parts.append(f"R_dyn={row['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s)")
    if np.isfinite(row["r_reo_cmh2o_l_s"]):
        parts.append(f"R_reo={row['r_reo_cmh2o_l_s']:.2f} cmH2O/(L/s)")
    if np.isfinite(row["tau_e_s"]):
        parts.append(f"tau_E={row['tau_e_s']:.2f} s")
    if np.isfinite(row["c_proxy_l_cmh2o"]):
        parts.append(f"C_proxy={row['c_proxy_l_cmh2o']:.3f} L/cmH2O")
    parts.append(f"GI={row['gi_index']:.3f}")
    parts.append(f"ROI={row['roi_area_pct']:.1f}%")
    if include_dorsal:
        parts.append(
            f"CoV_y={row['cov_y_pct']:.1f}% (Ventral={row['ventral_share_pct']:.1f}%, "
            f"Dorsal={row['dorsal_share_pct']:.1f}%, V/D={row['vd_ratio']:.2f})"
        )
    if include_rvd:
        parts.append(f"SD_RVD={row['sd_rvd_pct']:.1f}% (D-V delay={row['rvd_d_minus_v_pct']:+.1f}%)")
    if include_r and np.isfinite(row["eit_flow_r"]):
        parts.append(f"EIT-Flow r={row['eit_flow_r']:.2f}")
    return "; ".join(parts)


def build_benchmark_examples(
    processed_dir: Path = Path("data/processed"),
) -> dict[str, list[dict[str, Any]]]:
    """Construct canonical multimodal examples for Task 1 (A/B/C/D) and Task 2 (A/B).

    For each example, provides:
      - `subject_id`, `fold`, `label`, `candidate_letters`, `answer_letter`, `answer_text`
      - `image_paths`: list[Path] (1 or 2 clinical dashboards)
      - `prompt_multimodal`: question + sensor metrics (with visual targets redacted where appropriate)
      - `prompt_image_only`: question ONLY (no numeric sensor block)
      - `prompt_text_only`: question + sensor metrics (explicitly notes no image provided)
      - `cot_target`: grounded `Answer: <L>\nRegional Pattern: ...\nMechanics Alignment: ...\nConclusion: ...`
    """
    state_df = pd.read_csv(processed_dir / "state_features.csv")
    subj_df = pd.read_csv(processed_dir / "task2_subjects.csv")
    tab1_df = pd.read_csv(processed_dir / "task1_tabular.csv")

    by_key = {(int(r["subject_id"]), r["state"]): r for _, r in state_df.iterrows()}
    s2f = {int(r["subject_id"]): int(r["fold"]) for _, r in subj_df.iterrows()}

    tasks: dict[str, list[dict[str, Any]]] = {
        "T1A_peep_state": [],
        "T1B_dorsal_increase": [],
        "T1C_sd_rvd_decrease": [],
        "T1D_eit_flow_qc": [],
        "T2A_binary_screening": [],
        "T2B_4class_phenotype": [],
    }

    # --- Task 1A: ZEEP vs High-PEEP (pressure redacted from text; visible in Panel 3 & EIT!) ---
    for _, row in tab1_df[tab1_df["subtask"] == "T1A_peep_state"].iterrows():
        sid, st, lbl = int(row["subject_id"]), row["state_a"], int(row["label"])
        r = by_key[(sid, st)]
        metrics_txt = fmt_state_metrics(r, include_peep=False, include_dorsal=True, include_rvd=True, include_r=False)
        q_core = (
            "Task: Classify whether this functional EIT + respiratory recording was acquired at "
            "baseline ZEEP (~0 cmH2O) or High-PEEP (~10-12 cmH2O CPAP).\n"
            "Options:\nA. ZEEP (~0 cmH2O)\nB. High-PEEP (~10-12 cmH2O CPAP)\n"
            "Respond with 'Answer: A' or 'Answer: B' followed by brief grounded reasoning."
        )
        ans_letter = "B" if lbl == 1 else "A"
        ans_name = "High-PEEP" if lbl == 1 else "ZEEP"
        cot = (
            f"Answer: {ans_letter}\n"
            f"Regional Pattern: CoV_y={r['cov_y_pct']:.1f}% (dorsal {r['dorsal_share_pct']:.1f}%), "
            f"GI={r['gi_index']:.3f}, SD_RVD={r['sd_rvd_pct']:.1f}%.\n"
            f"Mechanics Alignment: VT={r['vt_l']:.2f} L, R_dyn={r['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s), "
            f"and Panel 3 airway pressure baseline is {r['peep_cmh2o']:.1f} cmH2O.\n"
            f"Conclusion: {ans_name}."
        )
        tasks["T1A_peep_state"].append(
            {
                "id": row["id"],
                "subject_id": sid,
                "fold": s2f[sid],
                "label": lbl,
                "candidate_letters": ["A", "B"],
                "answer_letter": ans_letter,
                "image_paths": [processed_dir / r["dashboard_path"]],
                "prompt_multimodal": f"Inspect the 3-panel EIT dashboard.\nSensor metrics (PEEP redacted): {metrics_txt}\n{q_core}",
                "prompt_image_only": f"Inspect the 3-panel EIT dashboard (Panel 1: TV & CoV; Panel 2: RVD40; Panel 3: EIT, Flow, Pressure).\n{q_core}",
                "prompt_text_only": f"Sensor metrics (no image; PEEP redacted): {metrics_txt}\n{q_core}",
                "cot_target": cot,
            }
        )

    # --- Task 1B: Dorsal Ventilation Increase (dorsal/CoV redacted from text -> must read Panel 1!) ---
    for _, row in tab1_df[tab1_df["subtask"] == "T1B_dorsal_increase"].iterrows():
        sid, sta, stb, lbl = int(row["subject_id"]), row["state_a"], row["state_b"], int(row["label"])
        ra, rb = by_key[(sid, sta)], by_key[(sid, stb)]
        ma = fmt_state_metrics(ra, include_peep=True, include_dorsal=False, include_rvd=True)
        mb = fmt_state_metrics(rb, include_peep=True, include_dorsal=False, include_rvd=True)
        q_core = (
            "Task: Compare Image 1 (State A, lower PEEP) vs Image 2 (State B, higher PEEP) for the same subject. "
            "Did dorsal ventilation share (DR + DL quadrants / CoV-y) increase from State A to State B?\n"
            "Options:\nA. No (dorsal share stayed same or decreased)\nB. Yes (dorsal share increased)\n"
            "Respond with 'Answer: A' or 'Answer: B' followed by brief grounded reasoning."
        )
        ans_letter = "B" if lbl == 1 else "A"
        dd = float(rb["dorsal_share_pct"] - ra["dorsal_share_pct"])
        cot = (
            f"Answer: {ans_letter}\n"
            f"Regional Pattern: Dorsal share shifted from {ra['dorsal_share_pct']:.1f}% to {rb['dorsal_share_pct']:.1f}% "
            f"({dd:+.1f}%), with CoV_y moving {ra['cov_y_pct']:.1f}% -> {rb['cov_y_pct']:.1f}%.\n"
            f"Mechanics Alignment: PEEP increased {ra['peep_cmh2o']:.1f} -> {rb['peep_cmh2o']:.1f} cmH2O "
            f"with GI {ra['gi_index']:.3f} -> {rb['gi_index']:.3f}.\n"
            f"Conclusion: {'Yes, dorsal recruitment occurred' if lbl == 1 else 'No dorsal ventilation increase'}."
        )
        tasks["T1B_dorsal_increase"].append(
            {
                "id": row["id"],
                "subject_id": sid,
                "fold": s2f[sid],
                "label": lbl,
                "candidate_letters": ["A", "B"],
                "answer_letter": ans_letter,
                "image_paths": [processed_dir / ra["dashboard_path"], processed_dir / rb["dashboard_path"]],
                "prompt_multimodal": (
                    f"Image 1 = State A, Image 2 = State B.\n"
                    f"State A mechanics (dorsal/CoV redacted): {ma}\n"
                    f"State B mechanics (dorsal/CoV redacted): {mb}\n{q_core}"
                ),
                "prompt_image_only": f"Image 1 = State A, Image 2 = State B.\n{q_core}",
                "prompt_text_only": (
                    f"No images provided.\nState A mechanics (dorsal/CoV redacted): {ma}\n"
                    f"State B mechanics (dorsal/CoV redacted): {mb}\n{q_core}"
                ),
                "cot_target": cot,
            }
        )

    # --- Task 1C: SD_RVD Decrease (SD_RVD redacted from text -> must read Panel 2!) ---
    for _, row in tab1_df[tab1_df["subtask"] == "T1C_sd_rvd_decrease"].iterrows():
        sid, sta, stb, lbl = int(row["subject_id"]), row["state_a"], row["state_b"], int(row["label"])
        ra, rb = by_key[(sid, sta)], by_key[(sid, stb)]
        ma = fmt_state_metrics(ra, include_peep=True, include_dorsal=True, include_rvd=False)
        mb = fmt_state_metrics(rb, include_peep=True, include_dorsal=True, include_rvd=False)
        q_core = (
            "Task: Compare Image 1 (State A, lower PEEP) vs Image 2 (State B, higher PEEP) for the same subject. "
            "Did regional ventilation delay dispersion (SD-RVD in Panel 2) decrease from State A to State B?\n"
            "Options:\nA. No (SD-RVD stayed same or increased)\nB. Yes (SD-RVD decreased)\n"
            "Respond with 'Answer: A' or 'Answer: B' followed by brief grounded reasoning."
        )
        ans_letter = "B" if lbl == 1 else "A"
        dr = float(rb["sd_rvd_pct"] - ra["sd_rvd_pct"])
        cot = (
            f"Answer: {ans_letter}\n"
            f"Regional Pattern: SD_RVD changed from {ra['sd_rvd_pct']:.1f}% to {rb['sd_rvd_pct']:.1f}% ({dr:+.1f}%).\n"
            f"Mechanics Alignment: PEEP increased {ra['peep_cmh2o']:.1f} -> {rb['peep_cmh2o']:.1f} cmH2O "
            f"with R_dyn {ra['r_dyn_cmh2o_l_s']:.2f} -> {rb['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s).\n"
            f"Conclusion: {'Yes, regional inflation became more synchronous' if lbl == 1 else 'No reduction in SD_RVD'}."
        )
        tasks["T1C_sd_rvd_decrease"].append(
            {
                "id": row["id"],
                "subject_id": sid,
                "fold": s2f[sid],
                "label": lbl,
                "candidate_letters": ["A", "B"],
                "answer_letter": ans_letter,
                "image_paths": [processed_dir / ra["dashboard_path"], processed_dir / rb["dashboard_path"]],
                "prompt_multimodal": (
                    f"Image 1 = State A, Image 2 = State B.\n"
                    f"State A mechanics (SD_RVD redacted): {ma}\n"
                    f"State B mechanics (SD_RVD redacted): {mb}\n{q_core}"
                ),
                "prompt_image_only": f"Image 1 = State A, Image 2 = State B.\n{q_core}",
                "prompt_text_only": (
                    f"No images provided.\nState A mechanics (SD_RVD redacted): {ma}\n"
                    f"State B mechanics (SD_RVD redacted): {mb}\n{q_core}"
                ),
                "cot_target": cot,
            }
        )

    # --- Task 1D: EIT-Flow Synchrony QC (r redacted from BOTH image & text!) ---
    for _, row in tab1_df[tab1_df["subtask"] == "T1D_eit_flow_qc"].iterrows():
        sid, st, lbl = int(row["subject_id"]), row["state_a"], int(row["label"])
        r = by_key[(sid, st)]
        metrics_txt = fmt_state_metrics(r, include_peep=True, include_dorsal=True, include_rvd=True, include_r=False)
        q_core = (
            "Task: Inspect Panel 3 (Synchronized Waveforms: Global EIT dZ in blue vs Airway Flow Q in gold) "
            "and Panels 1-2 for belt-contact or motion artifacts. Is the global EIT waveform strongly synchronized "
            "with the airway flow breathing cycle (high quality, r >= 0.85)?\n"
            "Options:\nA. No (noisy, discordant, or belt/motion artifact)\nB. Yes (strongly synchronized, high quality)\n"
            "Respond with 'Answer: A' or 'Answer: B' followed by brief grounded reasoning."
        )
        ans_letter = "B" if lbl == 1 else "A"
        rv = float(r["eit_flow_r"]) if np.isfinite(r["eit_flow_r"]) else 0.0
        cot = (
            f"Answer: {ans_letter}\n"
            f"Regional Pattern: Lung ROI={r['roi_area_pct']:.1f}%, GI={r['gi_index']:.3f}, SD_RVD={r['sd_rvd_pct']:.1f}%.\n"
            f"Mechanics Alignment: Panel 3 EIT aeration tracks integrated flow with Pearson r={rv:.2f}.\n"
            f"Conclusion: {'High-quality synchronized EIT recording' if lbl == 1 else 'Low EIT-flow synchrony / artifact detected'}."
        )
        tasks["T1D_eit_flow_qc"].append(
            {
                "id": row["id"],
                "subject_id": sid,
                "fold": s2f[sid],
                "label": lbl,
                "candidate_letters": ["A", "B"],
                "answer_letter": ans_letter,
                "image_paths": [processed_dir / r["dashboard_path"]],
                "prompt_multimodal": f"Inspect the 3-panel EIT dashboard.\nSensor metrics: {metrics_txt}\n{q_core}",
                "prompt_image_only": f"Inspect the 3-panel EIT dashboard.\n{q_core}",
                "prompt_text_only": f"Sensor metrics (no image): {metrics_txt}\n{q_core}",
                "cot_target": cot,
            }
        )

    # --- Task 2A (Binary Screening) & Task 2B (4-Class Phenotype), N = 79 subjects ---
    class_to_idx = {"healthy": 0, "asthma": 1, "smoker": 2, "vaper": 3}
    idx_to_letter = {0: "A", 1: "B", 2: "C", 3: "D"}
    for _, srow in subj_df.iterrows():
        sid = int(srow["subject_id"])
        fold = int(srow["fold"])
        rz = by_key[(sid, "ZEEP")]
        rh = by_key[(sid, "PEEP_HIGH")]
        summary_txt = (
            f"Subject ZEEP: {fmt_state_metrics(rz, include_peep=True, include_dorsal=True, include_rvd=True, include_r=True)}\n"
            f"Subject High-PEEP: {fmt_state_metrics(rh, include_peep=True, include_dorsal=True, include_rvd=True, include_r=True)}\n"
            f"Recruitment Deltas (High-PEEP minus ZEEP): "
            f"dCoV_y={srow['delta_cov_y_pct_high_minus_zeep']:+.2f}%, "
            f"dDorsal={srow['delta_dorsal_share_pct_high_minus_zeep']:+.2f}%, "
            f"dGI={srow['delta_gi_index_high_minus_zeep']:+.3f}, "
            f"dSD_RVD={srow['delta_sd_rvd_pct_high_minus_zeep']:+.2f}%, "
            f"dEELI={srow['eeli_shift_vt_units_peep_high']:+.2f} VT units, "
            f"dR_dyn={srow['delta_r_dyn_cmh2o_l_s_high_minus_zeep']:+.2f} cmH2O/(L/s)."
        )
        imgs = [processed_dir / rz["dashboard_path"], processed_dir / rh["dashboard_path"]]

        # Task 2A: Binary
        lbl_bin = int(srow["phenotype_binary"])
        ans_bin = "B" if lbl_bin == 1 else "A"
        q2a = (
            "Task: Screen this volunteer's multimodal EIT + airway mechanics response (Image 1: ZEEP; Image 2: High-PEEP) "
            "as Healthy Control vs Respiratory Risk (Asthma, Smoker, or Vaper).\n"
            "Options:\nA. Healthy\nB. Respiratory Risk (Asthma / Smoker / Vaper)\n"
            "Respond with 'Answer: A' or 'Answer: B' followed by brief grounded reasoning."
        )
        cot_2a = (
            f"Answer: {ans_bin}\n"
            f"Regional Pattern: ZEEP GI={rz['gi_index']:.3f} -> High-PEEP GI={rh['gi_index']:.3f}; "
            f"CoV_y {rz['cov_y_pct']:.1f}% -> {rh['cov_y_pct']:.1f}%; SD_RVD {rz['sd_rvd_pct']:.1f}% -> {rh['sd_rvd_pct']:.1f}%.\n"
            f"Mechanics Alignment: ZEEP R_dyn={rz['r_dyn_cmh2o_l_s']:.2f} -> High-PEEP {rh['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s), "
            f"EELI shift={srow['eeli_shift_vt_units_peep_high']:+.2f} VT units.\n"
            f"Conclusion: {'Respiratory Risk' if lbl_bin == 1 else 'Healthy'}."
        )
        tasks["T2A_binary_screening"].append(
            {
                "id": f"T2A_S{sid:02d}",
                "subject_id": sid,
                "fold": fold,
                "label": lbl_bin,
                "candidate_letters": ["A", "B"],
                "answer_letter": ans_bin,
                "image_paths": imgs,
                "prompt_multimodal": f"Image 1 = ZEEP, Image 2 = High-PEEP.\n{summary_txt}\n{q2a}",
                "prompt_image_only": f"Image 1 = ZEEP, Image 2 = High-PEEP.\n{q2a}",
                "prompt_text_only": f"No images provided.\n{summary_txt}\n{q2a}",
                "cot_target": cot_2a,
            }
        )

        # Task 2B: 4-Class
        p4 = str(srow["phenotype_4class"])
        lbl_4 = class_to_idx[p4]
        ans_4 = idx_to_letter[lbl_4]
        q2b = (
            "Task: Classify this volunteer's respiratory phenotype from ZEEP (Image 1) and High-PEEP (Image 2) "
            "functional EIT and airway mechanics.\n"
            "Options:\nA. Healthy\nB. Asthma\nC. Smoker\nD. Vaper\n"
            "Respond with 'Answer: A', 'Answer: B', 'Answer: C', or 'Answer: D' followed by brief grounded reasoning."
        )
        cot_2b = (
            f"Answer: {ans_4}\n"
            f"Regional Pattern: ZEEP GI={rz['gi_index']:.3f} -> High-PEEP GI={rh['gi_index']:.3f}; "
            f"dCoV_y={srow['delta_cov_y_pct_high_minus_zeep']:+.1f}%, dSD_RVD={srow['delta_sd_rvd_pct_high_minus_zeep']:+.1f}%.\n"
            f"Mechanics Alignment: R_dyn {rz['r_dyn_cmh2o_l_s']:.2f} -> {rh['r_dyn_cmh2o_l_s']:.2f} cmH2O/(L/s), "
            f"EELI shift={srow['eeli_shift_vt_units_peep_high']:+.2f} VT units.\n"
            f"Conclusion: {p4.capitalize()}."
        )
        tasks["T2B_4class_phenotype"].append(
            {
                "id": f"T2B_S{sid:02d}",
                "subject_id": sid,
                "fold": fold,
                "label": lbl_4,
                "candidate_letters": ["A", "B", "C", "D"],
                "answer_letter": ans_4,
                "image_paths": imgs,
                "prompt_multimodal": f"Image 1 = ZEEP, Image 2 = High-PEEP.\n{summary_txt}\n{q2b}",
                "prompt_image_only": f"Image 1 = ZEEP, Image 2 = High-PEEP.\n{q2b}",
                "prompt_text_only": f"No images provided.\n{summary_txt}\n{q2b}",
                "cot_target": cot_2b,
            }
        )

    return tasks
