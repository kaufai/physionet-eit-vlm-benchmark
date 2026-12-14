"""Physics-grounded functional EIT and respiratory mechanics feature extraction.

Extracts 4 canonical PEEP states per subject:
  - ZEEP      (nominal 0 cmH2O baseline, pre-CPAP)
  - PEEP_LOW  (nominal 4-5.5 cmH2O CPAP)
  - PEEP_MID  (nominal 7.5-8.5 cmH2O CPAP)
  - PEEP_HIGH (nominal 10.5-12 cmH2O CPAP)

For each state, computes:
  - 32x32 median Tidal Variation (TV) map (raw AU and normalized [0, 1])
  - 32x32 median Regional Ventilation Delay (RVD_40, % of T_insp) map
  - Lung ROI mask (> 20% of max TV, Frerichs et al. 2017 consensus)
  - CoV_y (ventral=0% to dorsal=100%), CoV_x (right=0% to left=100%)
  - Quadrant shares (VR, VL, DR, DL), ventral/dorsal ratio, right/left ratio, 4-layer shares
  - Global Inhomogeneity (GI) index (Zhao et al. 2009)
  - RVD mean, SD_RVD, dorsal-minus-ventral RVD (Muders et al. 2012)
  - EELI shift normalized by baseline ZEEP tidal variation (dimensionless FRC shift)
  - Synchronized PQ mechanics: mean/median PEEP, pressure swing, tidal volume (V_T),
    respiratory rate, Ti/Te, peak inspiratory/expiratory flow, dynamic resistance R_dyn,
    expiratory time constant tau_E, dynamic compliance proxy C_proxy, chest/abd excursion,
    and within-state EIT-to-flow Pearson r (belt contact / synchrony QC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import pearsonr

from src.eit_reader import EIT_FS_HZ
from src.pq_reader import BOB_DT, BOB_FS_HZ, AlignedMultimodal

PEEP_STATES = ("ZEEP", "PEEP_LOW", "PEEP_MID", "PEEP_HIGH")


@dataclass
class BreathSegment:
    pq_start: int
    pq_end: int
    eit_start: int
    eit_end: int
    t_start: float
    t_end: float
    duration_s: float
    p_median: float
    p_mean: float
    p_swing: float
    vt_l: float
    ti_s: float
    te_s: float
    q_insp_peak: float
    q_exp_peak: float
    r_dyn: float
    r_reo: float
    tau_e: float
    c_proxy: float
    chest_exp_mm: float
    abd_exp_mm: float
    eit_peak_idx: int
    eit_trough_idx: int
    eit_tv_global: float
    eit_eeli: float


@dataclass
class StateResult:
    state: str
    t_start: float
    t_end: float
    n_breaths: int
    tv_map: np.ndarray  # (32, 32) float32, AU
    tv_norm: np.ndarray  # (32, 32) float32, [0, 1]
    rvd_map: np.ndarray  # (32, 32) float32, % of T_insp (NaN outside ROI)
    lung_mask: np.ndarray  # (32, 32) bool
    # 3-breath synchronized waveform snippet at 50 Hz
    wf_t: np.ndarray  # (M,) seconds relative to snippet start
    wf_eit: np.ndarray  # (M,) global EIT dZ
    wf_flow: np.ndarray  # (M,) flow [L/s]
    wf_pressure: np.ndarray  # (M,) airway pressure [cmH2O]
    metrics: dict[str, float]


def _extract_valid_breaths(aligned: AlignedMultimodal) -> list[BreathSegment]:
    """Segment aligned recording into individual quality-filtered breaths."""
    insp_pq = aligned.insp_idx_pq
    insp_eit = aligned.insp_idx_eit
    t_pq = aligned.t_pq
    p = aligned.pressure
    q = aligned.flow
    v = aligned.volume
    cc = aligned.chest_mm
    ac = aligned.abd_mm
    ga = aligned.global_aeration

    breaths: list[BreathSegment] = []
    n_eit = len(ga)

    for k in range(len(insp_pq) - 1):
        a_pq, b_pq = int(insp_pq[k]), int(insp_pq[k + 1])
        a_eit, b_eit = int(insp_eit[k]), int(insp_eit[k + 1])
        if b_pq <= a_pq + 10 or b_eit <= a_eit + 5 or b_eit >= n_eit:
            continue

        dur = float(t_pq[b_pq] - t_pq[a_pq])
        if dur < 1.2 or dur > 14.0:
            continue

        p_b = p[a_pq:b_pq]
        q_b = q[a_pq:b_pq]
        v_b = v[a_pq:b_pq]
        cc_b = cc[a_pq:b_pq]
        ac_b = ac[a_pq:b_pq]
        ga_b = ga[a_eit:b_eit]

        # Leak-compensated per-breath flow & volume (removes constant CPAP mask leak / sensor DC drift)
        q_corr = q_b - float(np.mean(q_b))
        v_corr = cumulative_trapezoid(q_corr, dx=BOB_DT, initial=0.0)
        v_corr = v_corr - float(np.min(v_corr))
        pk_pq = int(np.argmax(v_corr))
        vt = float(v_corr[pk_pq])
        if vt < 0.06 or vt > 4.0:
            continue

        ti = float(t_pq[a_pq + pk_pq] - t_pq[a_pq])
        te = dur - ti
        if ti < 0.30 or te < 0.30:
            continue

        # EIT trough (within first 35% of breath) and peak (around inspiration end)
        trough_end = max(2, int(0.35 * len(ga_b)))
        local_trough = int(np.argmin(ga_b[:trough_end]))
        peak_start = max(local_trough + 2, int(0.15 * len(ga_b)))
        peak_end = min(len(ga_b), max(peak_start + 2, int(0.90 * len(ga_b))))
        local_peak = peak_start + int(np.argmax(ga_b[peak_start:peak_end]))
        eit_tv = float(ga_b[local_peak] - ga_b[local_trough])
        if eit_tv <= 0:
            continue

        # Spontaneous CPAP mechanics (using leak-compensated q_corr & v_corr)
        p_med = float(np.median(p_b))
        p_mean = float(np.mean(p_b))
        p_swing = float(np.percentile(p_b, 95) - np.percentile(p_b, 5))
        q_insp_peak = float(np.percentile(q_corr, 98))
        q_exp_peak = float(np.percentile(q_corr, 2))

        # Dynamic airway resistance proxy: -Cov(P, Q_corr) / Var(Q_corr)
        q_var = float(np.var(q_corr))
        r_dyn = float(-np.cov(p_b, q_corr)[0, 1] / (q_var + 1e-8)) if q_var > 1e-5 else np.nan
        if r_dyn < 0 or r_dyn > 30.0:
            r_dyn = np.nan

        # Rapid Expiratory Occlusion (REO) resistance: dP_occ / dQ_occ across expiratory shutter pulses
        p_exp = p_b[pk_pq:]
        q_exp = q_corr[pk_pq:]
        r_reo = np.nan
        if len(p_exp) > 30:
            occ_peaks, _ = find_peaks(p_exp, prominence=0.45, distance=12)
            reo_vals = []
            for op in occ_peaks:
                pre_start = max(0, op - 10)
                pre_end = max(pre_start + 1, op - 2)
                p_pre = float(np.min(p_exp[pre_start:pre_end]))
                q_pre = float(np.min(q_exp[pre_start:pre_end]))  # negative expiratory flow
                dp_occ = float(p_exp[op] - p_pre)
                dq_occ = float(q_exp[op] - q_pre)  # positive jump toward 0
                if dp_occ > 0.35 and dq_occ > 0.08 and q_pre < -0.10:
                    val = dp_occ / dq_occ
                    if 0.2 < val < 25.0:
                        reo_vals.append(val)
            if reo_vals:
                r_reo = float(np.median(reo_vals))

        # Passive expiratory time constant tau_E = median(-V_exp / Q_exp) over 20-80% of expiration
        v_exp = v_corr[pk_pq:]
        v_pk = float(v_corr[pk_pq])
        valid_e = (v_exp > 0.20 * v_pk) & (v_exp < 0.80 * v_pk) & (q_exp < -0.04)
        tau_e = float(np.median(-v_exp[valid_e] / q_exp[valid_e])) if valid_e.sum() >= 5 else np.nan
        if tau_e is not None and (tau_e < 0.1 or tau_e > 10.0):
            tau_e = np.nan

        c_proxy = float(vt / (p_swing + 1e-6)) if p_swing > 0.2 else np.nan
        chest_exp = float(np.percentile(cc_b, 95) - np.percentile(cc_b, 5))
        abd_exp = float(np.percentile(ac_b, 95) - np.percentile(ac_b, 5))

        breaths.append(
            BreathSegment(
                pq_start=a_pq,
                pq_end=b_pq,
                eit_start=a_eit,
                eit_end=b_eit,
                t_start=float(t_pq[a_pq]),
                t_end=float(t_pq[b_pq]),
                duration_s=dur,
                p_median=p_med,
                p_mean=p_mean,
                p_swing=p_swing,
                vt_l=vt,
                ti_s=ti,
                te_s=te,
                q_insp_peak=q_insp_peak,
                q_exp_peak=q_exp_peak,
                r_dyn=r_dyn,
                r_reo=r_reo,
                tau_e=tau_e,
                c_proxy=c_proxy,
                chest_exp_mm=chest_exp,
                abd_exp_mm=abd_exp,
                eit_peak_idx=a_eit + local_peak,
                eit_trough_idx=a_eit + local_trough,
                eit_tv_global=eit_tv,
                eit_eeli=float(ga_b[local_trough]),
            )
        )
    return breaths


def _select_state_breaths(breaths: list[BreathSegment]) -> dict[str, list[BreathSegment]]:
    """Select clean breaths for ZEEP, PEEP_LOW, PEEP_MID, PEEP_HIGH using pressure-gated protocol windows."""
    if len(breaths) < 12:
        raise ValueError(f"Too few valid breaths ({len(breaths)}) to segment PEEP states")

    t_mid = np.array([0.5 * (b.t_start + b.t_end) for b in breaths])
    p_med = np.array([b.p_median for b in breaths])

    # Identify CPAP active phase (p_med > 1.2 cmH2O)
    cpap_mask = (p_med > 1.2) & (t_mid >= 60.0) & (t_mid <= 960.0)
    if cpap_mask.sum() < 15:
        # Fallback to quantile-based splitting if pressure offset shifted
        p_low_q, p_high_q = np.percentile(p_med, [20, 85])
        cpap_mask = p_med > p_low_q

    p_cpap = p_med[cpap_mask]
    p_p15, p_p50, p_p90 = np.percentile(p_cpap, [15, 50, 90])

    # 1) ZEEP: early baseline before CPAP starts (t < 85s, low pressure), fallback to post-CPAP ZEEP
    zeep_cand = [b for b in breaths if b.t_start >= 4.0 and b.t_end <= 85.0 and b.p_median < 1.2]
    if len(zeep_cand) < 4:
        zeep_cand = [b for b in breaths if b.t_end <= 120.0 and b.p_median < min(1.5, p_p15)]
    if len(zeep_cand) < 4:
        # Include post-CPAP ZEEP if pre-CPAP was truncated
        zeep_cand = [b for b in breaths if b.p_median < min(1.2, p_p15)]
    if len(zeep_cand) < 3:
        order = np.argsort(p_med)
        zeep_cand = [breaths[i] for i in order[:8]]

    # 2) PEEP_LOW: early CPAP ramp (85s - 310s) near p_p15 (nominal 4-5.5 cmH2O)
    low_cand = [
        b for b in breaths
        if 85.0 <= b.t_start <= 310.0 and abs(b.p_median - p_p15) <= 0.85
    ]
    if len(low_cand) < 4:
        cpap_list = [b for b, m in zip(breaths, cpap_mask) if m and b.t_start <= 360.0]
        cpap_list.sort(key=lambda b: abs(b.p_median - p_p15))
        low_cand = sorted(cpap_list[:10], key=lambda b: b.t_start)

    # 3) PEEP_MID: mid CPAP ramp (360s - 660s) near p_p50 (nominal 7.5-8.5 cmH2O)
    mid_cand = [
        b for b in breaths
        if 360.0 <= b.t_start <= 660.0 and abs(b.p_median - p_p50) <= 0.75
    ]
    if len(mid_cand) < 4:
        cpap_list = [b for b, m in zip(breaths, cpap_mask) if m]
        cpap_list.sort(key=lambda b: abs(b.p_median - p_p50))
        mid_cand = sorted(cpap_list[:12], key=lambda b: b.t_start)

    # 4) PEEP_HIGH: upper CPAP plateau (660s - 950s) near p_p90 (nominal 10.5-12 cmH2O)
    high_cand = [
        b for b in breaths
        if 660.0 <= b.t_start <= 950.0 and b.p_median >= p_p90 - 0.65
    ]
    if len(high_cand) < 4:
        cpap_list = [b for b, m in zip(breaths, cpap_mask) if m]
        cpap_list.sort(key=lambda b: -b.p_median)
        high_cand = sorted(cpap_list[:12], key=lambda b: b.t_start)

    # Trim outliers in tidal volume within each state (keep middle breaths if > 16)
    selected: dict[str, list[BreathSegment]] = {}
    for name, cands in [
        ("ZEEP", zeep_cand),
        ("PEEP_LOW", low_cand),
        ("PEEP_MID", mid_cand),
        ("PEEP_HIGH", high_cand),
    ]:
        cands = sorted(cands, key=lambda b: b.t_start)
        if len(cands) >= 6:
            vts = np.array([b.vt_l for b in cands])
            med_vt = np.median(vts)
            mad_vt = np.median(np.abs(vts - med_vt)) + 0.05
            filtered = [b for b in cands if abs(b.vt_l - med_vt) <= 3.0 * mad_vt]
            if len(filtered) >= 4:
                cands = filtered
        # Keep up to 15 representative contiguous breaths near center of state
        if len(cands) > 15:
            mid = len(cands) // 2
            cands = cands[max(0, mid - 7) : min(len(cands), mid + 8)]
        selected[name] = cands

    return selected


def _compute_rvd_for_breath(
    frames: np.ndarray,
    trough_idx: int,
    peak_idx: int,
    lung_mask: np.ndarray,
    threshold_frac: float = 0.40,
) -> np.ndarray:
    """Compute pixel-wise RVD_40 (% of inspiratory time) for one breath."""
    insp = frames[trough_idx : peak_idx + 1]  # (L, 32, 32)
    L = insp.shape[0]
    rvd = np.full((32, 32), np.nan, dtype=np.float32)
    if L < 4:
        return rvd

    z0 = insp[0]
    z_max = insp[-1]
    dz = z_max - z0
    valid = lung_mask & (dz > 1e-4)
    if not np.any(valid):
        return rvd

    # Target threshold per pixel
    target = z0 + threshold_frac * dz
    # Find first frame >= target
    crossed = insp >= target[None, :, :]  # (L, 32, 32)
    has_cross = crossed.any(axis=0) & valid
    first_idx = np.argmax(crossed, axis=0)  # (32, 32)
    rvd[has_cross] = (first_idx[has_cross] / float(L - 1)) * 100.0
    return rvd


def _compute_state_eit_flow_r(aligned: AlignedMultimodal, breaths: list[BreathSegment]) -> float:
    """Compute Pearson r between detrended global EIT and integrated flow volume over state span."""
    t0 = breaths[0].t_start
    t1 = breaths[-1].t_end
    m = (aligned.t_eit >= t0) & (aligned.t_eit <= t1)
    if m.sum() < 100:
        return np.nan
    t_w = aligned.t_eit[m]
    ga_w = aligned.global_aeration[m]
    vol_w = np.interp(t_w, aligned.t_pq, aligned.cum_vol_detrended)
    if np.std(ga_w) < 1e-8 or np.std(vol_w) < 1e-8:
        return np.nan
    # High-pass filter at 0.05 Hz if window is long enough, else linear detrend
    if len(ga_w) > 150:
        b, a = butter(2, 0.05 / (0.5 * EIT_FS_HZ), btype="highpass")
        ga_hp = filtfilt(b, a, ga_w)
        vol_hp = filtfilt(b, a, vol_w)
        r, _ = pearsonr(ga_hp, vol_hp)
    else:
        r, _ = pearsonr(ga_w, vol_w)
    return float(r)


def _extract_3breath_waveform(
    aligned: AlignedMultimodal, breaths: list[BreathSegment]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract a clean contiguous 3-breath synchronized snippet at 50 Hz."""
    n = len(breaths)
    if n >= 3:
        # Pick 3 contiguous breaths near the middle with minimal gaps
        best_i = max(0, (n - 3) // 2)
        best_span = 1e9
        for i in range(n - 2):
            span = breaths[i + 2].t_end - breaths[i].t_start
            # Prefer tightly contiguous 3-breath windows (~9-20s)
            if span < best_span:
                best_span = span
                best_i = i
        t0 = breaths[best_i].t_start
        t1 = breaths[best_i + 2].t_end
    else:
        t0 = breaths[0].t_start
        t1 = breaths[-1].t_end

    m = (aligned.t_eit >= t0) & (aligned.t_eit <= t1)
    wf_t = aligned.t_eit[m] - t0
    wf_eit = aligned.global_aeration[m]
    wf_flow = np.interp(aligned.t_eit[m], aligned.t_pq, aligned.flow)
    wf_pressure = np.interp(aligned.t_eit[m], aligned.t_pq, aligned.pressure)
    return (
        wf_t.astype(np.float32),
        wf_eit.astype(np.float32),
        wf_flow.astype(np.float32),
        wf_pressure.astype(np.float32),
    )


def extract_subject_states(aligned: AlignedMultimodal) -> dict[str, StateResult]:
    """Compute functional EIT maps and respiratory mechanics for all 4 PEEP states."""
    breaths = _extract_valid_breaths(aligned)
    state_breaths = _select_state_breaths(breaths)

    # First pass: compute median TV map and lung mask per state
    raw_tv_maps: dict[str, np.ndarray] = {}
    state_masks: dict[str, np.ndarray] = {}
    for state in PEEP_STATES:
        blist = state_breaths[state]
        tv_stack = np.stack(
            [
                np.maximum(0.0, aligned.eit_frames[b.eit_peak_idx] - aligned.eit_frames[b.eit_trough_idx])
                for b in blist
            ],
            axis=0,
        )
        tv_map = np.median(tv_stack, axis=0).astype(np.float32)
        raw_tv_maps[state] = tv_map
        tv_max = float(tv_map.max())
        state_masks[state] = tv_map > (0.20 * tv_max) if tv_max > 0 else np.zeros((32, 32), dtype=bool)

    # Baseline ZEEP EELI and global TV for dimensionless EELI recruitment shift
    zeep_breaths = state_breaths["ZEEP"]
    zeep_eeli_ref = float(np.median([b.eit_eeli for b in zeep_breaths]))
    zeep_tv_ref = float(np.median([b.eit_tv_global for b in zeep_breaths])) + 1e-6

    # Coordinate grids for CoV
    row_grid = np.arange(32, dtype=np.float64)[:, None] / 31.0  # 0=Ventral, 1=Dorsal
    col_grid = np.arange(32, dtype=np.float64)[None, :] / 31.0  # 0=Right, 1=Left

    results: dict[str, StateResult] = {}
    for state in PEEP_STATES:
        blist = state_breaths[state]
        tv_map = raw_tv_maps[state]
        mask = state_masks[state]

        # Standardized normalized TV map [0, 1] using 99th percentile (robust to single hot pixel)
        scale = float(np.percentile(tv_map[mask], 99)) if mask.any() else float(tv_map.max())
        tv_norm = np.clip(tv_map / (scale + 1e-6), 0.0, 1.0).astype(np.float32)

        # RVD_40 map (pixel-wise median across breaths in state)
        rvd_stack = np.stack(
            [
                _compute_rvd_for_breath(aligned.eit_frames, b.eit_trough_idx, b.eit_peak_idx, mask)
                for b in blist
            ],
            axis=0,
        )
        rvd_map = np.full((32, 32), np.nan, dtype=np.float32)
        valid_px = np.any(np.isfinite(rvd_stack), axis=0) & mask
        if np.any(valid_px):
            rvd_map[valid_px] = np.nanmedian(rvd_stack[:, valid_px], axis=0).astype(np.float32)

        # Spatial EIT indices
        tv_sum = float(tv_map.sum()) + 1e-8
        cov_y = float((tv_map * row_grid).sum() / tv_sum * 100.0)
        cov_x = float((tv_map * col_grid).sum() / tv_sum * 100.0)

        # Quadrants & layers (row 0..15 = Ventral, 16..31 = Dorsal; col 0..15 = Right, 16..31 = Left)
        vr = float(tv_map[:16, :16].sum() / tv_sum * 100.0)
        vl = float(tv_map[:16, 16:].sum() / tv_sum * 100.0)
        dr = float(tv_map[16:, :16].sum() / tv_sum * 100.0)
        dl = float(tv_map[16:, 16:].sum() / tv_sum * 100.0)
        ventral_share = vr + vl
        dorsal_share = dr + dl
        right_share = vr + dr
        left_share = vl + dl
        vd_ratio = float(ventral_share / (dorsal_share + 1e-6))
        rl_ratio = float(right_share / (left_share + 1e-6))

        layer1_v = float(tv_map[0:8, :].sum() / tv_sum * 100.0)
        layer2_mv = float(tv_map[8:16, :].sum() / tv_sum * 100.0)
        layer3_md = float(tv_map[16:24, :].sum() / tv_sum * 100.0)
        layer4_d = float(tv_map[24:32, :].sum() / tv_sum * 100.0)

        # Global Inhomogeneity (GI) index over lung ROI
        roi_vals = tv_map[mask]
        if len(roi_vals) > 5 and roi_vals.sum() > 0:
            gi_index = float(np.abs(roi_vals - np.median(roi_vals)).sum() / roi_vals.sum())
            roi_area_frac = float(mask.mean() * 100.0)
        else:
            gi_index = np.nan
            roi_area_frac = 0.0

        # RVD summary metrics
        rvd_valid = rvd_map[np.isfinite(rvd_map)]
        rvd_mean = float(np.mean(rvd_valid)) if len(rvd_valid) > 5 else np.nan
        sd_rvd = float(np.std(rvd_valid)) if len(rvd_valid) > 5 else np.nan
        rvd_v_vals = rvd_map[:16, :][np.isfinite(rvd_map[:16, :])]
        rvd_d_vals = rvd_map[16:, :][np.isfinite(rvd_map[16:, :])]
        rvd_d_minus_v = (
            float(np.mean(rvd_d_vals) - np.mean(rvd_v_vals))
            if (len(rvd_d_vals) > 3 and len(rvd_v_vals) > 3)
            else np.nan
        )

        # EELI & global EIT tidal amplitude relative to ZEEP
        state_eeli = float(np.median([b.eit_eeli for b in blist]))
        state_eit_tv = float(np.median([b.eit_tv_global for b in blist]))
        eeli_shift_vt_units = float((state_eeli - zeep_eeli_ref) / zeep_tv_ref)
        eit_tv_ratio = float(state_eit_tv / zeep_tv_ref)

        # PQ mechanics (medians across breaths in state)
        p_med_state = float(np.median([b.p_median for b in blist]))
        p_mean_state = float(np.median([b.p_mean for b in blist]))
        p_swing_state = float(np.median([b.p_swing for b in blist]))
        vt_state = float(np.median([b.vt_l for b in blist]))
        vt_cv = float(np.std([b.vt_l for b in blist]) / (np.mean([b.vt_l for b in blist]) + 1e-6))
        rr_bpm = float(60.0 / np.median([b.duration_s for b in blist]))
        ti_s = float(np.median([b.ti_s for b in blist]))
        te_s = float(np.median([b.te_s for b in blist]))
        ie_ratio = float(ti_s / (te_s + 1e-6))
        q_insp_peak = float(np.median([b.q_insp_peak for b in blist]))
        q_exp_peak = float(np.median([b.q_exp_peak for b in blist]))
        r_dyn_vals = [b.r_dyn for b in blist if np.isfinite(b.r_dyn)]
        r_reo_vals = [b.r_reo for b in blist if np.isfinite(b.r_reo)]
        tau_e_vals = [b.tau_e for b in blist if np.isfinite(b.tau_e)]
        c_proxy_vals = [b.c_proxy for b in blist if np.isfinite(b.c_proxy)]
        r_dyn_med = float(np.median(r_dyn_vals)) if r_dyn_vals else np.nan
        r_reo_med = float(np.median(r_reo_vals)) if r_reo_vals else np.nan
        tau_e_med = float(np.median(tau_e_vals)) if tau_e_vals else np.nan
        c_proxy_med = float(np.median(c_proxy_vals)) if c_proxy_vals else np.nan
        chest_exp = float(np.median([b.chest_exp_mm for b in blist]))
        abd_exp = float(np.median([b.abd_exp_mm for b in blist]))
        thoraco_abd_ratio = float(chest_exp / (abd_exp + 0.1))

        eit_flow_r = _compute_state_eit_flow_r(aligned, blist)
        wf_t, wf_eit, wf_flow, wf_pressure = _extract_3breath_waveform(aligned, blist)

        metrics: dict[str, Any] = {
            "subject_id": aligned.subject_id,
            "state": state,
            "t_start_s": blist[0].t_start,
            "t_end_s": blist[-1].t_end,
            "n_breaths": len(blist),
            "peep_cmh2o": round(p_med_state, 3),
            "p_mean_cmh2o": round(p_mean_state, 3),
            "p_swing_cmh2o": round(p_swing_state, 3),
            "vt_l": round(vt_state, 4),
            "vt_cv": round(vt_cv, 4),
            "rr_bpm": round(rr_bpm, 2),
            "ti_s": round(ti_s, 3),
            "te_s": round(te_s, 3),
            "ie_ratio": round(ie_ratio, 3),
            "q_insp_peak_ls": round(q_insp_peak, 3),
            "q_exp_peak_ls": round(q_exp_peak, 3),
            "r_dyn_cmh2o_l_s": round(r_dyn_med, 3) if np.isfinite(r_dyn_med) else np.nan,
            "r_reo_cmh2o_l_s": round(r_reo_med, 3) if np.isfinite(r_reo_med) else np.nan,
            "tau_e_s": round(tau_e_med, 3) if np.isfinite(tau_e_med) else np.nan,
            "c_proxy_l_cmh2o": round(c_proxy_med, 4) if np.isfinite(c_proxy_med) else np.nan,
            "chest_exp_mm": round(chest_exp, 3),
            "abd_exp_mm": round(abd_exp, 3),
            "thoraco_abd_ratio": round(thoraco_abd_ratio, 3),
            "cov_y_pct": round(cov_y, 2),
            "cov_x_pct": round(cov_x, 2),
            "ventral_share_pct": round(ventral_share, 2),
            "dorsal_share_pct": round(dorsal_share, 2),
            "vd_ratio": round(vd_ratio, 3),
            "right_share_pct": round(right_share, 2),
            "left_share_pct": round(left_share, 2),
            "rl_ratio": round(rl_ratio, 3),
            "quad_vr_pct": round(vr, 2),
            "quad_vl_pct": round(vl, 2),
            "quad_dr_pct": round(dr, 2),
            "quad_dl_pct": round(dl, 2),
            "layer1_v_pct": round(layer1_v, 2),
            "layer2_mv_pct": round(layer2_mv, 2),
            "layer3_md_pct": round(layer3_md, 2),
            "layer4_d_pct": round(layer4_d, 2),
            "gi_index": round(gi_index, 4) if np.isfinite(gi_index) else np.nan,
            "roi_area_pct": round(roi_area_frac, 2),
            "rvd_mean_pct": round(rvd_mean, 2) if np.isfinite(rvd_mean) else np.nan,
            "sd_rvd_pct": round(sd_rvd, 2) if np.isfinite(sd_rvd) else np.nan,
            "rvd_d_minus_v_pct": round(rvd_d_minus_v, 2) if np.isfinite(rvd_d_minus_v) else np.nan,
            "eeli_shift_vt_units": round(eeli_shift_vt_units, 3),
            "eit_tv_ratio_vs_zeep": round(eit_tv_ratio, 3),
            "eit_flow_r": round(eit_flow_r, 4) if np.isfinite(eit_flow_r) else np.nan,
        }

        results[state] = StateResult(
            state=state,
            t_start=blist[0].t_start,
            t_end=blist[-1].t_end,
            n_breaths=len(blist),
            tv_map=tv_map,
            tv_norm=tv_norm,
            rvd_map=rvd_map,
            lung_mask=mask,
            wf_t=wf_t,
            wf_eit=wf_eit,
            wf_flow=wf_flow,
            wf_pressure=wf_pressure,
            metrics=metrics,
        )

    return results
