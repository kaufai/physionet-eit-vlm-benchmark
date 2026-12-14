"""PQ_rawData and Processed_Dataset loader + exact MATLAB synchronization port (`DataProcessing_29AUG23.m`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import find_peaks

from src.eit_reader import EIT_FS_HZ, EITRecording

BOB_FS_HZ = 100.0
BOB_DT = 1.0 / BOB_FS_HZ

# Sensor calibration constants from DataProcessing_29AUG23.m
OFFSET_A = -0.150
OFFSET_B = -0.064
D1_M = 0.015
D2_M = 0.010
CD = 0.97
RHO_AIR = 1.225
A1_M2 = np.pi * (D1_M / 2.0) ** 2
A2_M2 = np.pi * (D2_M / 2.0) ** 2
VENTURI_DENOM = RHO_AIR * (1.0 - (A2_M2 / A1_M2) ** 2)

# Exact subject-level synchronization search windows [T_min_BOB, T_max_BOB, T_min_EIT, T_max_EIT]
# Ported verbatim from DataProcessing_29AUG23.m lines 273-368.
ALIGN_WINDOWS: dict[int, tuple[float, float, float, float]] = {
    1: (188, 189, 188, 189),
    2: (631, 632, 630, 632),
    3: (889, 890, 887, 888),
    4: (50, 51, 50, 51),
    5: (293, 294, 293, 294),
    6: (178, 179, 177, 179),
    7: (6, 7, 2, 3),
    8: (189, 190, 188, 189),
    9: (335, 336, 335, 336),
    10: (731, 732, 730, 731),
    11: (90, 91, 89, 90),
    12: (514, 515, 513, 514),
    13: (44, 46, 52, 53),
    14: (757, 758, 756, 757),
    15: (662, 663, 662, 663),
    16: (693, 696, 692, 695),
    17: (106, 107, 106, 107),
    18: (293, 294, 292, 293),
    19: (458, 459, 475, 476),
    20: (81, 82, 80, 81),
    21: (53, 54, 51, 52),
    22: (66, 67, 65, 66),
    23: (923, 924, 923, 924),
    24: (529, 530, 528, 529),
    25: (329, 330, 328, 329),
    26: (337, 339, 337, 339),
    27: (75, 76, 76, 77),
    28: (23, 25, 23, 24),
    29: (296, 297, 296, 297),
    30: (333, 334, 332, 333),
    31: (66, 68, 65, 66),
    32: (81, 82, 81, 82),
    33: (256, 257, 255, 256),
    34: (195, 196, 208, 209),
    35: (877, 878, 875, 876),
    36: (65, 66, 64, 65),
    37: (381, 382, 381, 382),
    38: (243, 246, 243, 244),
    39: (448, 450, 447, 449),
    40: (507, 508, 506, 507),
    41: (45, 46, 44, 45),
    42: (573, 573.8, 571, 573),
    43: (640, 641, 639, 640),
    44: (184, 186, 183, 185),
    45: (829, 830, 827, 828),
    46: (477, 478, 476, 477),
    47: (254, 256, 255, 257),
    48: (143, 147, 143, 145),
    49: (466, 468, 465, 467),
    50: (74, 75, 72, 74),
    51: (759, 780, 758, 759),
    52: (515, 516, 514, 515),
    53: (690, 692, 691, 693),
    54: (322, 323, 322, 323),
    55: (724, 725, 723, 724),
    56: (596, 599, 596, 598),
    57: (78, 79, 77, 78),
    58: (71, 73, 71, 73),
    59: (539, 541, 539, 541),
    60: (720, 721, 718, 719),
    61: (6.5, 7.5, 6.5, 7.5),
    62: (1.5, 4, 0.5, 2),
    63: (977, 979, 976, 978),
    64: (58, 60, 58, 60),
    65: (12, 15, 12, 15),
    66: (761, 762, 759, 760),
    67: (958, 960, 978, 980),
    68: (114, 116, 113, 115),
    69: (0, 0, 0, 0),
    70: (67, 68, 66, 67),
    71: (960, 961, 966, 967),
    72: (916, 917, 929, 930),
    73: (750, 751, 749, 750),
    74: (58, 61, 53, 56),
    75: (45, 50, 45, 50),
    76: (1026, 1030, 1026, 1030),
    77: (207, 209, 207, 209),
    78: (160, 162, 160, 162),
    79: (187, 188, 188, 189),
    80: (924, 925, 924, 925),
}


@dataclass
class PQRecording:
    time_s: np.ndarray  # 100 Hz
    pressure_cmh2o: np.ndarray
    flow_ls: np.ndarray
    volume_l: np.ndarray  # breath-reset tidal volume [L]
    cum_volume_detrended_l: np.ndarray  # VC - movmean(VC, 5000) [L]
    chest_mm: np.ndarray
    abd_mm: np.ndarray
    insp_indices: np.ndarray  # 0-based indices into 100 Hz arrays


@dataclass
class AlignedMultimodal:
    subject_id: int
    t_align_s: float  # LMT_EIT - LMT_BOB
    # Aligned 100 Hz PQ signals
    t_pq: np.ndarray
    pressure: np.ndarray
    flow: np.ndarray
    volume: np.ndarray
    cum_vol_detrended: np.ndarray
    chest_mm: np.ndarray
    abd_mm: np.ndarray
    insp_idx_pq: np.ndarray
    # Aligned 50 Hz EIT signals
    t_eit: np.ndarray
    eit_frames: np.ndarray  # (N_eit, 32, 32)
    global_aeration: np.ndarray  # (N_eit,)
    insp_idx_eit: np.ndarray


def _moving_mean(x: np.ndarray, window: int = 5000) -> np.ndarray:
    """MATLAB movmean(x, window) equivalent (centered, shrinking at edges)."""
    s = pd.Series(x)
    return s.rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=np.float64)


def _remove_tape_jumps(sig: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    out = sig.astype(np.float64).copy()
    diffs = np.diff(out)
    jumps = np.where(np.abs(diffs) > threshold, diffs, 0.0)
    out[1:] -= np.cumsum(jumps)
    return out


def load_pq_raw(subject_id: int, raw_dir: str | Path = "data/raw") -> PQRecording:
    """Load `PQ_rawData/Subject{id}.csv` and compute Flow, Volume, and breath indices identically to MATLAB."""
    pq_path = Path(raw_dir) / "PQ_rawData" / f"Subject{subject_id}.csv"
    df = pd.read_csv(pq_path)

    raw_time = df.iloc[:, 0].to_numpy(dtype=np.float64)
    neg_idx = np.where(raw_time < 0)[0]
    te = int(neg_idx[0]) if len(neg_idx) > 0 else len(raw_time)

    gauge_p = df.iloc[:te, 1].to_numpy(dtype=np.float64)
    inhale_dp = df.iloc[:te, 2].to_numpy(dtype=np.float64) - OFFSET_A
    exhale_dp = df.iloc[:te, 3].to_numpy(dtype=np.float64) - OFFSET_B
    chest = _remove_tape_jumps(df.iloc[:te, 4].to_numpy(dtype=np.float64), threshold=1.0)
    abd = _remove_tape_jumps(df.iloc[:te, 5].to_numpy(dtype=np.float64), threshold=1.0)

    time_s = np.arange(te, dtype=np.float64) * BOB_DT

    # Venturi flow equation (DataProcessing_29AUG23.m lines 84-93)
    delta_p = exhale_dp - inhale_dp
    mag = 1000.0 * CD * A2_M2 * np.sqrt((2.0 * np.abs(delta_p) * 98.0665) / VENTURI_DENOM)
    flow = np.where(delta_p < 0.0, mag, -mag)

    # Cumulative volume and detrended volume for breath onset detection
    vc = cumulative_trapezoid(flow, dx=BOB_DT, initial=0.0)
    vcm = _moving_mean(vc, window=5000)
    vc_detrend = vc - vcm

    # Local minima of (VC - VCM) with prominence >= 0.05 L (50 mL)
    minima, _ = find_peaks(-vc_detrend, prominence=0.05, distance=int(0.8 * BOB_FS_HZ))
    insp_indices = minima.astype(np.int64)

    # Breath-wise reset tidal volume
    # Trapezoidal increments integrated between consecutive breath starts
    dv = np.zeros_like(flow)
    dv[1:] = 0.5 * (flow[:-1] + flow[1:]) * BOB_DT
    volume = np.zeros_like(flow)
    reset_mask = np.zeros(len(flow), dtype=bool)
    reset_mask[insp_indices] = True
    v_work = 0.0
    for i in range(1, len(flow)):
        if reset_mask[i]:
            v_work = 0.0
        else:
            v_work += dv[i]
        volume[i] = v_work

    return PQRecording(
        time_s=time_s,
        pressure_cmh2o=gauge_p,
        flow_ls=flow,
        volume_l=volume,
        cum_volume_detrended_l=vc_detrend,
        chest_mm=chest,
        abd_mm=abd,
        insp_indices=insp_indices,
    )


def load_processed_csv(subject_id: int, raw_dir: str | Path = "data/raw") -> dict[str, np.ndarray]:
    """Load PhysioNet's `Processed_Dataset/ProcessedData_Subject{id:02d}.csv` for cross-verification."""
    path = Path(raw_dir) / "Processed_Dataset" / f"ProcessedData_Subject{subject_id:02d}.csv"
    df = pd.read_csv(path)
    out: dict[str, np.ndarray] = {
        "T": df["Time [s]"].to_numpy(dtype=np.float64),
        "P": df["Pressure [cmH2O]"].to_numpy(dtype=np.float64),
        "Q": df["Flow [L/s]"].to_numpy(dtype=np.float64),
        "V": df["V_tidal [L]"].to_numpy(dtype=np.float64),
        "CC": df["Chest [mm]"].to_numpy(dtype=np.float64),
        "AC": df["Abd [mm]"].to_numpy(dtype=np.float64),
    }
    ind = df["Inspiratory Indicies"].to_numpy(dtype=np.float64)
    out["Ind"] = ind[ind > 0].astype(np.int64) - 1  # convert MATLAB 1-based to 0-based

    if "Global Aeration" in df.columns:
        t_ga = df["Time (Aeration Data)_[s]"].to_numpy(dtype=np.float64)
        ga = df["Global Aeration"].to_numpy(dtype=np.float64)
        # Trailing rows in CSV are zero-padded to match length(T)
        valid = np.where((t_ga != 0) | (ga != 0))[0]
        last = int(valid[-1]) + 1 if len(valid) > 0 else 0
        out["T_GA"] = t_ga[:last]
        out["GA"] = ga[:last]
        ind_ga = df["Inspiratory Indicies (Aeration Data)"].to_numpy(dtype=np.float64)
        out["Ind_GA"] = ind_ga[ind_ga > 0].astype(np.int64) - 1
    return out


def align_pq_and_eit(
    subject_id: int,
    pq: PQRecording,
    eit: EITRecording,
) -> AlignedMultimodal:
    """Synchronize PQ (100 Hz) and EIT (50 Hz) using `DataProcessing_29AUG23.m` alignment windows."""
    t_min_bob, t_max_bob, t_min_eit, t_max_eit = ALIGN_WINDOWS[subject_id]
    if t_max_bob <= t_min_bob or t_max_eit <= t_min_eit:
        raise ValueError(f"Subject {subject_id} has invalid alignment window {ALIGN_WINDOWS[subject_id]}")

    i_min_bob = max(0, int(np.floor(t_min_bob * BOB_FS_HZ)) - 1)
    i_max_bob = min(len(pq.volume_l), int(np.floor(t_max_bob * BOB_FS_HZ)))
    i_min_eit = max(0, int(np.floor(t_min_eit * EIT_FS_HZ)) - 1)
    i_max_eit = min(len(eit.global_aeration), int(np.floor(t_max_eit * EIT_FS_HZ)))

    lmi_bob = int(np.argmax(pq.volume_l[i_min_bob:i_max_bob]))
    lmi_eit = int(np.argmax(eit.global_aeration[i_min_eit:i_max_eit]))

    lmt_bob = pq.time_s[i_min_bob + lmi_bob]
    lmt_eit = eit.time_s[i_min_eit + lmi_eit]
    t_align = float(lmt_eit - lmt_bob)

    if t_align < 0:
        # PQ started earlier than EIT -> trim beginning of PQ
        i_align = max(0, int(round(abs(t_align) * BOB_FS_HZ)) - 1)
        t_pq = pq.time_s[i_align:] + t_align
        t_pq = t_pq - t_pq[0]
        p = pq.pressure_cmh2o[i_align:]
        q = pq.flow_ls[i_align:]
        v = pq.volume_l[i_align:]
        vc_det = pq.cum_volume_detrended_l[i_align:]
        cc = pq.chest_mm[i_align:]
        ac = pq.abd_mm[i_align:]
        insp_pq = pq.insp_indices - i_align
        insp_pq = insp_pq[(insp_pq >= 0) & (insp_pq < len(t_pq))]

        t_eit = eit.time_s - eit.time_s[0]
        frames = eit.frames
        ga = eit.global_aeration
    else:
        # EIT started earlier than PQ -> trim beginning of EIT
        i_align = max(0, int(round(abs(t_align) * EIT_FS_HZ)))
        t_pq = pq.time_s - pq.time_s[0]
        p = pq.pressure_cmh2o
        q = pq.flow_ls
        v = pq.volume_l
        vc_det = pq.cum_volume_detrended_l
        cc = pq.chest_mm
        ac = pq.abd_mm
        insp_pq = pq.insp_indices[(pq.insp_indices >= 0) & (pq.insp_indices < len(t_pq))]

        t_eit = eit.time_s[i_align:] - eit.time_s[i_align]
        frames = eit.frames[i_align:]
        ga = eit.global_aeration[i_align:]

    insp_eit = (insp_pq // 2).astype(np.int64)
    valid_mask = (insp_eit >= 0) & (insp_eit < len(ga))
    insp_eit = insp_eit[valid_mask]
    insp_pq = insp_pq[valid_mask]

    return AlignedMultimodal(
        subject_id=subject_id,
        t_align_s=t_align,
        t_pq=t_pq,
        pressure=p,
        flow=q,
        volume=v,
        cum_vol_detrended=vc_det,
        chest_mm=cc,
        abd_mm=ac,
        insp_idx_pq=insp_pq,
        t_eit=t_eit,
        eit_frames=frames,
        global_aeration=ga,
        insp_idx_eit=insp_eit,
    )
