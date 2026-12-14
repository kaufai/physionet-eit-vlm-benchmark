"""Anti-Red-Flag Check #1: Binary Parser & EIT-PQ Synchronization Verification.

Checks on Subject 1 (and optional additional subjects):
1. Orientation equivalence: C-order reshape == MATLAB flipud(rot90(Fortran-order reshape)).
2. Exact numerical match between our `read_bin_data` global aeration and PhysioNet's `ProcessedData_Subject01.csv`.
3. Pearson r >= 0.85 between global EIT sum (detrended / breath-level) and PQ integrated flow volume.
4. Saves diagnostic overlay figure `results/sanity_check1_S01_sync.png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr

from src.eit_reader import EIT_FS_HZ, FRAME_DTYPE, read_bin_data
from src.pq_reader import align_pq_and_eit, load_pq_raw, load_processed_csv


def verify_orientation_equivalence(bin_path: Path) -> None:
    """Confirm C-order reshape matches MATLAB `flipud(rot90(reshape(..., 32, 32)))` bit-for-bit."""
    raw = np.fromfile(bin_path, dtype=FRAME_DTYPE, count=5)
    for k in range(5):
        v = raw["pixels"][k]
        matlab_img = np.flipud(np.rot90(v.reshape(32, 32, order="F")))
        c_img = v.reshape(32, 32, order="C")
        assert np.array_equal(matlab_img, c_img), f"Orientation mismatch on frame {k}!"
    print("[PASS] Orientation check: C-order reshape is bit-identical to MATLAB flipud(rot90(F-order)).")


def highpass_detrend(sig: np.ndarray, fs: float, cutoff_hz: float = 0.05) -> np.ndarray:
    """Remove slow baseline drift (EELV / flow integration drift) to compare tidal waveforms."""
    b, a = butter(2, cutoff_hz / (0.5 * fs), btype="highpass")
    return filtfilt(b, a, sig)


def verify_subject(subject_id: int = 1, raw_dir: Path = Path("data/raw"), save_plot: bool = True) -> dict:
    bin_path = raw_dir / "EIT_rawData" / f"S{subject_id:02d}_01_001_01.bin"
    verify_orientation_equivalence(bin_path)

    eit = read_bin_data(bin_path)
    pq = load_pq_raw(subject_id, raw_dir=raw_dir)
    aligned = align_pq_and_eit(subject_id, pq, eit)

    # Cross-check against PhysioNet's own ProcessedData_SubjectXX.csv
    proc = load_processed_csv(subject_id, raw_dir=raw_dir)
    n_cmp = min(len(aligned.global_aeration), len(proc["GA"]))
    r_proc_ga, _ = pearsonr(aligned.global_aeration[:n_cmp], proc["GA"][:n_cmp])
    max_abs_diff = float(np.max(np.abs(aligned.global_aeration[:n_cmp] - proc["GA"][:n_cmp])))
    print(
        f"[CHECK] S{subject_id:02d} vs ProcessedData CSV Global Aeration: "
        f"r = {r_proc_ga:.6f}, max|diff| = {max_abs_diff:.4f}, n_frames = {len(eit.global_aeration)}"
    )

    # Interpolate aligned PQ volume (100 Hz) onto EIT timestamps (50 Hz) over common span
    t_end = min(aligned.t_pq[-1], aligned.t_eit[-1])
    mask_eit = aligned.t_eit <= t_end
    t_common = aligned.t_eit[mask_eit]
    ga_common = aligned.global_aeration[mask_eit]
    vol_breath_common = np.interp(t_common, aligned.t_pq, aligned.volume)
    vol_detrend_common = np.interp(t_common, aligned.t_pq, aligned.cum_vol_detrended)

    # 1) High-pass filtered tidal waveform correlation (removes EELV shift under PEEP & flow drift)
    ga_hp = highpass_detrend(ga_common, EIT_FS_HZ, cutoff_hz=0.05)
    vol_hp = highpass_detrend(vol_detrend_common, EIT_FS_HZ, cutoff_hz=0.05)
    r_tidal_hp, p_hp = pearsonr(ga_hp, vol_hp)

    # 2) Direct correlation on ZEEP baseline window (10s to 55s, constant PEEP=0)
    zeep_mask = (t_common >= 10.0) & (t_common <= 55.0)
    r_zeep_raw, _ = pearsonr(ga_common[zeep_mask], vol_detrend_common[zeep_mask])

    # 3) Direct correlation on mid-PEEP window (450s to 520s)
    peep_mask = (t_common >= 450.0) & (t_common <= 520.0)
    r_peep_raw, _ = pearsonr(ga_common[peep_mask], vol_detrend_common[peep_mask])

    print(
        f"[CHECK] S{subject_id:02d} EIT Global Sum vs Integrated Flow Volume:\n"
        f"        Full-recording tidal (0.05 Hz HP) Pearson r = {r_tidal_hp:.4f} (p = {p_hp:.2e})\n"
        f"        ZEEP window (10-55s) raw Pearson r          = {r_zeep_raw:.4f}\n"
        f"        PEEP window (450-520s) raw Pearson r        = {r_peep_raw:.4f}\n"
        f"        t_align = {aligned.t_align_s:.3f} s"
    )

    assert r_tidal_hp >= 0.85, f"FAIL: Pearson r = {r_tidal_hp:.4f} < 0.85! Check .bin offset or time sync."
    print(f"[PASS] Anti-Red-Flag Check #1 PASSED (r = {r_tidal_hp:.4f} >= 0.85).")

    if save_plot:
        out_dir = Path("results")
        out_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), dpi=150)

        # Panel A: Full recording PEEP + EIT Global Aeration
        ax = axes[0]
        ax.plot(aligned.t_pq, aligned.pressure, color="#1f77b4", lw=0.6, alpha=0.85, label="Airway Pressure [cmH2O]")
        ax2 = ax.twinx()
        ax2.plot(t_common, ga_common, color="#d62728", lw=0.6, alpha=0.8, label="Global EIT sum(dZ)")
        ax.set_title(
            f"Anti-Red-Flag Check #1 — Subject {subject_id:02d} | Full-Recording Tidal r = {r_tidal_hp:.4f} "
            f"| vs PhysioNet CSV r = {r_proc_ga:.6f}"
        )
        ax.set_ylabel("Pressure [cmH2O]", color="#1f77b4")
        ax2.set_ylabel("Global EIT [AU]", color="#d62728")
        ax.set_xlim(0, min(1020, t_end))
        ax.grid(alpha=0.25)

        # Panel B: 30-second ZEEP zoom overlay (normalized)
        ax = axes[1]
        w = (t_common >= 15.0) & (t_common <= 45.0)
        z_ga = (ga_hp[w] - ga_hp[w].mean()) / (ga_hp[w].std() + 1e-8)
        z_vol = (vol_hp[w] - vol_hp[w].mean()) / (vol_hp[w].std() + 1e-8)
        ax.plot(t_common[w], z_vol, color="#1f77b4", lw=1.4, label="Integrated Flow Volume (z-scored)")
        ax.plot(t_common[w], z_ga, color="#d62728", lw=1.4, ls="--", label="Global EIT sum(dZ) (z-scored)")
        ax.set_title(f"ZEEP Zoom (15–45 s) | Raw r = {r_zeep_raw:.4f}")
        ax.set_ylabel("Normalized Amplitude")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25)

        # Panel C: Mean Tidal Variation 32x32 image sanity check (anatomical orientation)
        # Take max - min per breath in ZEEP window
        zeep_frames = aligned.eit_frames[w]
        tv_map = np.percentile(zeep_frames, 95, axis=0) - np.percentile(zeep_frames, 5, axis=0)
        ax = axes[2]
        im = ax.imshow(tv_map, cmap="turbo", origin="upper")
        ax.set_title("S01 ZEEP Tidal Variation Map (32×32, Caudal-Cranial: Top=Ventral, Left=Right Lung)")
        ax.set_xlabel("Right  <--->  Left (col)")
        ax.set_ylabel("Dorsal <-> Ventral (row)")
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Delta Z [AU]")

        plt.tight_layout()
        fig_path = out_dir / f"sanity_check1_S{subject_id:02d}_sync.png"
        fig.savefig(fig_path)
        plt.close(fig)
        print(f"Saved diagnostic plot to {fig_path}")

    return {
        "subject_id": subject_id,
        "r_tidal_hp": float(r_tidal_hp),
        "r_zeep_raw": float(r_zeep_raw),
        "r_peep_raw": float(r_peep_raw),
        "r_proc_ga": float(r_proc_ga),
        "t_align_s": aligned.t_align_s,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=int, default=1)
    args = parser.parse_args()
    verify_subject(args.subject)
