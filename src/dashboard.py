"""Standardized 3-panel clinical EIT dashboard renderer (768 x 384 PNG, fixed scales across all subjects).

Panels:
  1. Tidal Variation (TV) Map (32x32, normalized [0, 1], fixed 'turbo' colormap):
     - Explicit Ventral/Dorsal & Right/Left quadrant dividers + quadrant % labels
     - Center of Ventilation (CoV) crosshair
  2. Regional Ventilation Delay (RVD_40) Map (32x32, fixed [10%, 70%] 'RdYlBu_r' colormap):
     - Highlights fast-inflating (blue) vs delayed/recruiting (red) lung regions
     - Displays SD_RVD and Dorsal-Ventral delay delta
  3. Synchronized 3-Breath Waveforms (fixed axis limits across all subjects):
     - Global EIT dZ (normalized 0..1), Airway Flow Q(t) [-1.5, 1.5 L/s], Airway Pressure P(t) [-5, 12 cmH2O]

Anti-leakage design: NEVER renders subject phenotype labels or cohort names anywhere on the image.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.features import StateResult


def render_dashboard(state_res: StateResult, out_path: str | Path) -> Path:
    """Render standardized 768x384 PNG clinical EIT dashboard for a subject-PEEP state."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m = state_res.metrics

    # Exact 768 x 384 pixels (8.0 x 4.0 inches @ 96 DPI)
    fig = plt.figure(figsize=(8.0, 4.0), dpi=96, facecolor="#0f1117")
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[0.11, 0.89],
        width_ratios=[1.0, 1.0, 1.25],
        left=0.04, right=0.96, top=0.95, bottom=0.10, wspace=0.22, hspace=0.08,
    )

    # Top title banner (strictly blinded to subject ID, PEEP state label, and phenotype)
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.axis("off")
    hdr_text = (
        f"Functional EIT Clinical Dashboard  |  "
        f"CoV-y: {m['cov_y_pct']:.1f}%  |  GI: {m['gi_index']:.2f}  |  "
        f"SD-RVD: {m['sd_rvd_pct']:.1f}%  |  V/D: {m['vd_ratio']:.2f}"
    )
    ax_hdr.text(
        0.5, 0.5, hdr_text,
        color="#f0f4f8", fontsize=8.3, fontweight="bold",
        ha="center", va="center", family="monospace",
    )

    # ------------------------------------------------------------------
    # Panel 1: Tidal Variation (TV) Map with Quadrants & CoV Crosshair
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.set_facecolor("#000000")
    im1 = ax1.imshow(
        state_res.tv_norm,
        cmap="turbo",
        vmin=0.0,
        vmax=1.0,
        origin="upper",
        interpolation="bilinear",
    )
    # Quadrant dividers
    ax1.axhline(15.5, color="white", ls="--", lw=0.8, alpha=0.65)
    ax1.axvline(15.5, color="white", ls="--", lw=0.8, alpha=0.65)

    # CoV crosshair (white + black outline for high visibility)
    cov_x_px = (m["cov_x_pct"] / 100.0) * 31.0
    cov_y_px = (m["cov_y_pct"] / 100.0) * 31.0
    ax1.plot(cov_x_px, cov_y_px, marker="+", color="black", markersize=11, markeredgewidth=2.6)
    ax1.plot(cov_x_px, cov_y_px, marker="+", color="white", markersize=9.5, markeredgewidth=1.4)

    # Anatomical orientation & quadrant % overlays
    txt_kw = dict(color="white", fontsize=6.5, fontweight="bold", bbox=dict(fc="#00000088", ec="none", pad=1.0))
    ax1.text(1.0, 2.5, f"VR {m['quad_vr_pct']:.0f}%", ha="left", va="top", **txt_kw)
    ax1.text(30.0, 2.5, f"VL {m['quad_vl_pct']:.0f}%", ha="right", va="top", **txt_kw)
    ax1.text(1.0, 29.5, f"DR {m['quad_dr_pct']:.0f}%", ha="left", va="bottom", **txt_kw)
    ax1.text(30.0, 29.5, f"DL {m['quad_dl_pct']:.0f}%", ha="right", va="bottom", **txt_kw)

    ax1.set_title("1. Tidal Variation (TV) & CoV", color="#e2e8f0", fontsize=8.5, pad=4)
    ax1.set_xlabel("Right  <-->  Left", color="#94a3b8", fontsize=7)
    ax1.set_ylabel("Dorsal <--> Ventral", color="#94a3b8", fontsize=7)
    ax1.set_xticks([])
    ax1.set_yticks([])
    cb1 = fig.colorbar(im1, ax=ax1, orientation="horizontal", fraction=0.055, pad=0.14)
    cb1.set_ticks([0.0, 0.5, 1.0])
    cb1.ax.tick_params(colors="#cbd5e1", labelsize=6.5)
    cb1.set_label("Norm. dZ [0-1]", color="#94a3b8", fontsize=6.5, labelpad=1)

    # ------------------------------------------------------------------
    # Panel 2: Regional Ventilation Delay (RVD_40) Map
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_facecolor("#111827")
    cmap_rvd = plt.get_cmap("RdYlBu_r").copy()
    cmap_rvd.set_bad(color="#111827")

    im2 = ax2.imshow(
        state_res.rvd_map,
        cmap=cmap_rvd,
        vmin=10.0,
        vmax=70.0,
        origin="upper",
        interpolation="nearest",
    )
    ax2.axhline(15.5, color="white", ls="--", lw=0.7, alpha=0.5)
    ax2.axvline(15.5, color="white", ls="--", lw=0.7, alpha=0.5)

    dv_str = f"D-V: {m['rvd_d_minus_v_pct']:+.1f}%" if np.isfinite(m["rvd_d_minus_v_pct"]) else "D-V: N/A"
    ax2.text(1.0, 29.5, f"SD={m['sd_rvd_pct']:.1f}% | {dv_str}", ha="left", va="bottom", **txt_kw)
    ax2.set_title("2. Regional Vent. Delay (RVD40)", color="#e2e8f0", fontsize=8.5, pad=4)
    ax2.set_xlabel("Right  <-->  Left", color="#94a3b8", fontsize=7)
    ax2.set_xticks([])
    ax2.set_yticks([])
    cb2 = fig.colorbar(im2, ax=ax2, orientation="horizontal", fraction=0.055, pad=0.14)
    cb2.set_ticks([10, 40, 70])
    cb2.ax.tick_params(colors="#cbd5e1", labelsize=6.5)
    cb2.set_label("Delay [% T_insp]", color="#94a3b8", fontsize=6.5, labelpad=1)

    # ------------------------------------------------------------------
    # Panel 3: Synchronized 3-Breath Waveforms (EIT + Flow + Pressure)
    # ------------------------------------------------------------------
    sub_gs = gs[1, 2].subgridspec(2, 1, hspace=0.18)
    ax3a = fig.add_subplot(sub_gs[0, 0])
    ax3b = fig.add_subplot(sub_gs[1, 0], sharex=ax3a)

    t = state_res.wf_t
    eit_sig = state_res.wf_eit
    e_lo, e_hi = float(np.percentile(eit_sig, 2)), float(np.percentile(eit_sig, 98))
    eit_norm = np.clip((eit_sig - e_lo) / (e_hi - e_lo + 1e-6), -0.1, 1.1)

    # Top subplot: Global EIT (0..1) + Flow [-1.6, 1.6 L/s]
    ax3a.set_facecolor("#161b22")
    l1 = ax3a.plot(t, eit_norm, color="#38bdf8", lw=1.3, label="EIT dZ (norm)")
    ax3a.set_ylim(-0.15, 1.25)
    ax3a.set_ylabel("EIT [0-1]", color="#38bdf8", fontsize=7)
    ax3a.tick_params(axis="y", colors="#38bdf8", labelsize=6.5)
    ax3a.tick_params(axis="x", labelbottom=False)
    ax3a.grid(alpha=0.18, color="#94a3b8")

    ax3a_r = ax3a.twinx()
    l2 = ax3a_r.plot(t, state_res.wf_flow, color="#fbbf24", lw=1.0, alpha=0.9, label="Flow Q [L/s]")
    ax3a_r.axhline(0.0, color="#64748b", lw=0.5, ls=":")
    ax3a_r.set_ylim(-1.6, 1.6)
    ax3a_r.set_ylabel("Flow [L/s]", color="#fbbf24", fontsize=7)
    ax3a_r.tick_params(axis="y", colors="#fbbf24", labelsize=6.5)
    ax3a.set_title("3. Sync Waveforms (EIT + Flow)", color="#e2e8f0", fontsize=8.5, pad=4)

    # Compact legend inside ax3a
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax3a.legend(lines, labels, loc="upper right", fontsize=5.8, frameon=True, facecolor="#0f1117cc", edgecolor="none", labelcolor="#e2e8f0")

    # Bottom subplot: Airway Pressure P(t) fixed [-5, 14 cmH2O]
    ax3b.set_facecolor("#161b22")
    ax3b.plot(t, state_res.wf_pressure, color="#f472b6", lw=1.1, label="Pressure [cmH2O]")
    ax3b.axhline(0.0, color="#64748b", lw=0.5, ls=":")
    ax3b.set_ylim(-5.0, 14.0)
    ax3b.set_xlim(0.0, max(1.0, float(t[-1])))
    ax3b.set_ylabel("P [cmH2O]", color="#f472b6", fontsize=7)
    ax3b.set_xlabel("Time [s] (3 breaths)", color="#94a3b8", fontsize=7)
    ax3b.tick_params(colors="#cbd5e1", labelsize=6.5)
    ax3b.grid(alpha=0.18, color="#94a3b8")
    r_reo_str = f"{m['r_reo_cmh2o_l_s']:.1f}" if np.isfinite(m.get("r_reo_cmh2o_l_s", np.nan)) else "N/A"
    ax3b.text(
        0.02, 0.94,
        f"P_med={m['peep_cmh2o']:.1f} | R_reo={r_reo_str} | tauE={m['tau_e_s']:.2f}s",
        transform=ax3b.transAxes, color="#e2e8f0", fontsize=6.0, va="top",
        bbox=dict(fc="#0f1117cc", ec="none", pad=1.2),
    )

    for ax in (ax1, ax2, ax3a, ax3a_r, ax3b):
        for spine in ax.spines.values():
            spine.set_color("#334155")

    fig.savefig(out_path, dpi=96, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
