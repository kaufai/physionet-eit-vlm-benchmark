"""Exact Python port of Dräger PulmoVista 500 `read_binData.m` (Rongqing Chen, 2020).

Binary frame layout (4358 bytes per frame, little-endian):
  - time_stamp   : 2 x float32  (8 bytes)
  - dummy        : 1 x float32  (4 bytes)
  - pixels       : 1024 x float32 (4096 bytes) -> 32x32 caudal-cranial projection
  - int_value    : 2 x int32    (8 bytes)  [MinMax, Event Marker]
  - event_text   : 30 x int8    (30 bytes)
  - timing_error : 1 x int32    (4 bytes)
  - medibus      : 52 x float32 (208 bytes)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EIT_FS_HZ = 50.0
FRAME_BYTES = 4358

FRAME_DTYPE = np.dtype(
    [
        ("time_stamp", "<f4", (2,)),
        ("dummy", "<f4"),
        ("pixels", "<f4", (1024,)),
        ("int_value", "<i4", (2,)),
        ("event_text", "S30"),
        ("timing_error", "<i4"),
        ("medibus", "<f4", (52,)),
    ],
    align=False,
)

assert FRAME_DTYPE.itemsize == FRAME_BYTES, f"Expected {FRAME_BYTES}, got {FRAME_DTYPE.itemsize}"


@dataclass
class EITRecording:
    frames: np.ndarray  # shape (N, 32, 32), float32, caudal-cranial view (row 0 = ventral, col 0 = right)
    time_s: np.ndarray  # shape (N,), float64, 1-based MATLAB convention: [0.02, 0.04, ...]
    global_aeration: np.ndarray  # shape (N,), float64, sum over 32x32 pixels
    fs_hz: float = EIT_FS_HZ
    timestamps_raw: np.ndarray | None = None
    event_markers: np.ndarray | None = None


def find_eit_bin_path(raw_dir: str | Path, subject_id: int) -> Path | None:
    """Locate the EIT .bin file for a subject (handles e.g. S68_03_001_01.bin)."""
    eit_dir = Path(raw_dir) / "EIT_rawData"
    standard = eit_dir / f"S{subject_id:02d}_01_001_01.bin"
    if standard.exists():
        return standard
    matches = sorted(eit_dir.glob(f"S{subject_id:02d}_*.bin"))
    return matches[0] if matches else None


def read_bin_data(path: str | Path, include_meta: bool = False) -> EITRecording:
    """Read a Dräger PulmoVista 500 .bin file identically to `read_binData.m`.

    MATLAB reference:
        binData = reshape(binData1024, 32, 32, frame_length);  % Fortran order
        binData = rot90(binData);
        binData = flipud(binData);

    Algebraically, for each frame v of length 1024:
        M = reshape(v, (32, 32), order='F') -> M[r, c] = v[r + 32*c]
        rot90(M)[r, c] = M[c, 31 - r]
        flipud(rot90(M))[r, c] = M[c, r] = v[c + 32*r] = reshape(v, (32, 32), order='C')[r, c]
    """
    path = Path(path)
    file_size = path.stat().st_size
    n_frames = file_size // FRAME_BYTES
    if n_frames == 0:
        raise ValueError(f"EIT file {path} is too small ({file_size} bytes)")

    raw = np.fromfile(path, dtype=FRAME_DTYPE, count=n_frames)
    # C-order reshape is mathematically identical to flipud(rot90(Fortran-order reshape))
    frames = np.ascontiguousarray(raw["pixels"].reshape(n_frames, 32, 32), dtype=np.float32)

    # Global aeration sum(sum(EIT_data)) in float64 to match MATLAB double summation
    global_aeration = frames.astype(np.float64).sum(axis=(1, 2))
    time_s = (np.arange(1, n_frames + 1, dtype=np.float64)) / EIT_FS_HZ

    return EITRecording(
        frames=frames,
        time_s=time_s,
        global_aeration=global_aeration,
        fs_hz=EIT_FS_HZ,
        timestamps_raw=raw["time_stamp"].copy() if include_meta else None,
        event_markers=raw["int_value"].copy() if include_meta else None,
    )
