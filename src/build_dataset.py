"""Build compressed .npz functional EIT summaries, feature tables, and 3-panel dashboards for all subjects."""

from __future__ import annotations

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.dashboard import render_dashboard
from src.eit_reader import find_eit_bin_path, read_bin_data
from src.features import PEEP_STATES, extract_subject_states
from src.metadata import load_subject_metadata
from src.pq_reader import align_pq_and_eit, load_pq_raw


def process_one_subject(
    subject_id: int,
    raw_dir: Path,
    out_dir: Path,
    render_images: bool = True,
) -> tuple[int, list[dict[str, Any]] | None, str | None]:
    """Parse one subject's EIT .bin + PQ .csv, save compressed .npz + 4 PNG dashboards, return metrics."""
    bin_path = find_eit_bin_path(raw_dir, subject_id)
    if bin_path is None:
        return (subject_id, None, f"Missing EIT binary file for S{subject_id:02d}")

    try:
        eit = read_bin_data(bin_path)
        pq = load_pq_raw(subject_id, raw_dir=raw_dir)
        aligned = align_pq_and_eit(subject_id, pq, eit)
        states = extract_subject_states(aligned)

        # Save compressed per-subject .npz containing all 4 PEEP states' 32x32 arrays & 3-breath waveforms
        npz_dir = out_dir / "npz"
        npz_dir.mkdir(parents=True, exist_ok=True)
        npz_payload: dict[str, Any] = {
            "subject_id": np.int32(subject_id),
            "t_align_s": np.float32(aligned.t_align_s),
        }
        state_rows: list[dict[str, Any]] = []
        dash_dir = out_dir / "dashboards"

        for st in PEEP_STATES:
            sr = states[st]
            npz_payload[f"{st}_tv_map"] = sr.tv_map
            npz_payload[f"{st}_tv_norm"] = sr.tv_norm
            npz_payload[f"{st}_rvd_map"] = sr.rvd_map
            npz_payload[f"{st}_lung_mask"] = sr.lung_mask.astype(np.uint8)
            npz_payload[f"{st}_wf_t"] = sr.wf_t
            npz_payload[f"{st}_wf_eit"] = sr.wf_eit
            npz_payload[f"{st}_wf_flow"] = sr.wf_flow
            npz_payload[f"{st}_wf_pressure"] = sr.wf_pressure

            row = dict(sr.metrics)
            row["t_align_s"] = round(aligned.t_align_s, 3)
            img_rel = f"dashboards/S{subject_id:02d}_{st}.png"
            row["dashboard_path"] = img_rel
            if render_images:
                render_dashboard(sr, dash_dir / f"S{subject_id:02d}_{st}.png")
            state_rows.append(row)

        np.savez_compressed(npz_dir / f"S{subject_id:02d}.npz", **npz_payload)
        return (subject_id, state_rows, None)
    except Exception as exc:
        return (subject_id, None, f"{exc}\n{traceback.format_exc()}")


def build_subject_level_table(state_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot state_features into one row per subject with multi-PEEP features + ZEEP->PEEP_HIGH deltas."""
    numeric_cols = [
        "peep_cmh2o", "p_swing_cmh2o", "vt_l", "vt_cv", "rr_bpm", "ti_s", "te_s", "ie_ratio",
        "q_insp_peak_ls", "q_exp_peak_ls", "r_dyn_cmh2o_l_s", "r_reo_cmh2o_l_s", "tau_e_s", "c_proxy_l_cmh2o",
        "chest_exp_mm", "abd_exp_mm", "thoraco_abd_ratio",
        "cov_y_pct", "cov_x_pct", "ventral_share_pct", "dorsal_share_pct", "vd_ratio",
        "right_share_pct", "left_share_pct", "rl_ratio",
        "layer1_v_pct", "layer2_mv_pct", "layer3_md_pct", "layer4_d_pct",
        "gi_index", "roi_area_pct", "rvd_mean_pct", "sd_rvd_pct", "rvd_d_minus_v_pct",
        "eeli_shift_vt_units", "eit_tv_ratio_vs_zeep", "eit_flow_r",
    ]

    piv = state_df.pivot(index="subject_id", columns="state", values=numeric_cols)
    piv.columns = [f"{col}_{st.lower()}" for col, st in piv.columns]
    piv = piv.reset_index()

    # Add physics-meaningful recruitment deltas (PEEP_HIGH minus ZEEP)
    delta_cols = [
        "peep_cmh2o", "vt_l", "rr_bpm", "r_dyn_cmh2o_l_s", "r_reo_cmh2o_l_s", "tau_e_s", "c_proxy_l_cmh2o",
        "cov_y_pct", "dorsal_share_pct", "vd_ratio", "gi_index", "roi_area_pct",
        "sd_rvd_pct", "rvd_mean_pct", "rvd_d_minus_v_pct", "eeli_shift_vt_units",
        "chest_exp_mm", "abd_exp_mm",
    ]
    for col in delta_cols:
        hi = f"{col}_peep_high"
        lo = f"{col}_zeep"
        if hi in piv.columns and lo in piv.columns:
            piv[f"delta_{col}_high_minus_zeep"] = piv[hi] - piv[lo]

    # Mean EIT-flow quality across states
    r_cols = [f"eit_flow_r_{st.lower()}" for st in PEEP_STATES if f"eit_flow_r_{st.lower()}" in piv.columns]
    piv["eit_flow_r_mean"] = piv[r_cols].mean(axis=1)

    merged = meta_df.merge(piv, on="subject_id", how="inner")
    return merged.sort_values("subject_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build processed EIT/PQ dataset and 3-panel dashboards")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--subjects", type=int, nargs="*", default=None, help="Specific subject IDs (default: all 1..80)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--no-images", action="store_true", help="Skip rendering PNG dashboards")
    args = parser.parse_args()

    meta_df = load_subject_metadata(args.raw_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_df.to_csv(args.out_dir / "subjects_metadata.csv", index=False)

    target_ids = args.subjects if args.subjects else [int(x) for x in meta_df["subject_id"].tolist()]
    available_ids = [
        sid for sid in target_ids
        if find_eit_bin_path(args.raw_dir, sid) is not None
    ]
    missing_ids = sorted(set(target_ids) - set(available_ids))
    print(f"Processing {len(available_ids)} subjects with EIT .bin files (missing/skipped: {missing_ids})", flush=True)

    t0 = time.time()
    all_rows: list[dict[str, Any]] = []
    errors: list[tuple[int, str]] = []

    if args.workers <= 1 or len(available_ids) == 1:
        for sid in tqdm(available_ids, desc="Subjects"):
            sid_out, rows, err = process_one_subject(sid, args.raw_dir, args.out_dir, render_images=not args.no_images)
            if err:
                errors.append((sid_out, err))
            elif rows:
                all_rows.extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(process_one_subject, sid, args.raw_dir, args.out_dir, not args.no_images): sid
                for sid in available_ids
            }
            with tqdm(total=len(available_ids), desc="Subjects") as pbar:
                for fut in as_completed(futs):
                    sid_out, rows, err = fut.result()
                    if err:
                        errors.append((sid_out, err))
                    elif rows:
                        all_rows.extend(rows)
                    pbar.update(1)

    elapsed = time.time() - t0
    print(f"Processed {len(all_rows)//len(PEEP_STATES)} subjects in {elapsed:.1f}s ({len(errors)} errors).", flush=True)
    for sid_e, msg in errors:
        print(f"  [ERROR] S{sid_e:02d}: {msg.splitlines()[0]}")

    if all_rows and args.subjects is None:
        state_df = pd.DataFrame(all_rows).sort_values(["subject_id", "state"]).reset_index(drop=True)
        # Attach subject phenotype metadata to state_df for convenience
        state_df = state_df.merge(
            meta_df[["subject_id", "subject_code", "sex", "age", "bmi", "phenotype_4class", "phenotype_binary", "strat_group"]],
            on="subject_id",
            how="left",
        )
        state_df.to_csv(args.out_dir / "state_features.csv", index=False)

        subj_df = build_subject_level_table(state_df, meta_df)
        subj_df.to_csv(args.out_dir / "subject_features.csv", index=False)
        print(
            f"Saved {args.out_dir / 'state_features.csv'} ({len(state_df)} rows) "
            f"and {args.out_dir / 'subject_features.csv'} ({len(subj_df)} rows).",
            flush=True,
        )
    elif all_rows:
        # Partial subset test run: print summary
        df_sub = pd.DataFrame(all_rows)
        cols = ["subject_id", "state", "n_breaths", "peep_cmh2o", "vt_l", "cov_y_pct", "gi_index", "sd_rvd_pct", "eeli_shift_vt_units", "eit_flow_r"]
        print(df_sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
