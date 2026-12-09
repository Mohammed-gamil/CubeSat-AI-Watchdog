"""Generate cohesive, publication-grade IEEE figures from verified JSON results."""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "fdir_ai" / "results"
OUT = ROOT / "paper" / "figs"

# Cohesive IEEE / Nature light-mode palette (colorblind-safe)
NAVY = "#1B365D"
TEAL = "#0D9488"
AMBER = "#D97706"
SLATE = "#64748B"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
GRID_COLOR = "#CBD5E1"
BG_PANEL = "#F8FAFC"


def set_pub_style():
    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def save_both(fig, stem: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=240)
    plt.close(fig)


def make_ablation_combined():
    """2-panel ablation + prognostics figure from benchmark_summary.json."""
    with open(RES / "benchmark_summary.json", "r", encoding="utf-8") as f:
        bs = json.load(f)
    ab = bs["ablation"]

    methods = [
        ("Rolling Z-Score (W=64)", "Rolling Z\n(W=64)", SLATE),
        ("PCA + Mahalanobis", "PCA +\nMahalanobis", AMBER),
        ("OrbitFiLM-TCN (Max-Only)", "OrbitFiLM\n(Max-Only)", TEAL),
        ("OrbitFiLM-TCN v2.1 (Full)", "OrbitFiLM v2.1\n(Full)", NAVY),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    # Panel (a): Event F1, VUS-PR, 1.5-sigma Catch Rate
    x = np.arange(len(methods))
    w = 0.25
    f1_vals = [ab[k]["mean_event_f1"] for k, _, _ in methods]
    vus_vals = [ab[k]["mean_vus_pr"] for k, _, _ in methods]
    catch_vals = [ab[k]["compound_1p5sigma_catch_pct"] / 100.0 for k, _, _ in methods]

    b1 = ax1.bar(x - w, f1_vals, width=w, color=NAVY, label="Unadjusted Event F1", zorder=3)
    b2 = ax1.bar(x, vus_vals, width=w, color=TEAL, label="VUS-PR (Threshold-Free)", zorder=3)
    b3 = ax1.bar(x + w, catch_vals, width=w, color=AMBER, label=r"1.5$\sigma$ Compound Catch (frac.)", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.018,
                f"{h:.2f}" if h > 0.005 else "0",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1E293B",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in methods])
    ax1.set_ylim(0.0, 1.02)
    ax1.set_ylabel("Score / Detection Fraction")
    ax1.set_title("(a) Detection, VUS-PR & Sub-Threshold Drift")
    ax1.grid(axis="y", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)
    ax1.legend(loc="upper left", ncol=2, frameon=True)

    # Panel (b): Prognostic Lead Time (left y) + Clean FPR badge
    leads = [ab[k]["slow_ramp_lead_s"] for k, _, _ in methods]
    fprs = [ab[k]["clean_fpr_pct"] for k, _, _ in methods]
    colors = [c for _, _, c in methods]

    bars = ax2.bar(x, leads, width=0.52, color=colors, zorder=3, edgecolor="#1E293B", linewidth=0.5)
    for idx, (bar, fpr) in enumerate(zip(bars, fprs)):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 4.0,
            f"{h:.1f} s\n(FPR {fpr:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if idx == 3 else "normal",
            color=NAVY if idx == 3 else "#334155",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in methods])
    ax2.set_ylim(0.0, 175.0)
    ax2.set_ylabel("Mean Early-Warning Lead Time (s)")
    ax2.set_title("(b) Gradual Ramp Lead Time & Clean FPR")
    ax2.grid(axis="y", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)

    fig.tight_layout(w_pad=2.2)
    save_both(fig, "fig_ablation_combined")


def make_external_smap_msl():
    """2-panel SMAP/MSL external transfer figure from real_dataset_external.json."""
    with open(RES / "real_dataset_external.json", "r", encoding="utf-8") as f:
        ext = json.load(f)

    panels = [
        ("strict_zero_shot", "(a) Strict Zero-Shot (CubeSat Operating Point)"),
        ("external_self_cal", "(b) External Self-Calibration (Nominal Train Split)"),
    ]
    methods = [
        ("full", "OrbitFiLM\nFull"),
        ("maxonly", "Max-Only"),
        ("rz", "Rolling Z"),
        ("pca", "PCA+Mahal"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), sharey=True)
    x = np.arange(len(methods))
    w = 0.34

    for ax, (pkey, title) in zip(axes, panels):
        sub = ext[pkey]
        f1s = [sub[k]["event_f1"] for k, _ in methods]
        vuss = [sub[k]["vus_pr"] for k, _ in methods]
        fprs = [sub[k]["clean_fpr_pct"] for k, _ in methods]

        b1 = ax.bar(x - w / 2, f1s, width=w, color=NAVY, label="Unadjusted Event F1", zorder=3)
        b2 = ax.bar(x + w / 2, vuss, width=w, color=TEAL, label="VUS-PR", zorder=3)

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color="#0F172A")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color="#0F172A")
        for xi, fpr in zip(x, fprs):
            ax.text(xi, 0.77, f"FPR {fpr:.1f}%", ha="center", va="center",
                    fontsize=7.0, color=CRIMSON if fpr > 10 else "#475569",
                    bbox=dict(boxstyle="round,pad=0.2", fc=BG_PANEL, ec="#E2E8F0", lw=0.6))

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in methods])
        ax.set_ylim(0.0, 0.88)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)

    axes[0].set_ylabel("Score (81 Unique NASA Channels, Zero PA)")
    axes[1].legend(loc="upper right", ncol=2)
    fig.tight_layout(w_pad=1.8)
    save_both(fig, "fig_external_smap_msl")


def _clean_fault_name(raw: str) -> str:
    mapping = {
        "SYNTHETIC_4CH_1.5SIGMA_DRIFT": "Compound 4-Ch 1.5-sig Drift",
        "GPS_SPOOF_OR_LOSS": "GPS Spoof / Loss",
        "ADCS_MCU_FREEZE_DESYNC": "ADCS MCU Freeze Desync",
        "THERMAL_RUNAWAY_HEATER_STUCK": "Thermal Runaway (Heater)",
        "BATTERY_COLD_CUTOFF_FAULT": "Battery Cold Cutoff",
        "I2C_MUX_CHANNEL_FREEZE": "I2C MUX Channel Freeze",
        "SENSOR_FLATLINE_I2C_LOCKUP": "Sensor Flatline / I2C Lock",
        "SUN_SENSOR_DARK_LEAK": "Sun Sensor Dark Leak",
        "MAG_HARD_IRON_SHIFT": "Magnetometer Hard-Iron",
        "SOLAR_CELL_DEGRADATION": "Solar Cell Degradation",
        "GYRO_BIAS_DRIFT": "Gyroscope Bias Drift",
        "RW_FRICTION_STALL": "RW Friction / Stall",
        "BATTERY_INTERNAL_RES_HIGH": "Battery High R_int Creep",
        "PAYLOAD_OVERCURRENT_LATCHUP": "Payload Overcurrent Latch",
        "COMMS_PA_OVERCURRENT": "Comms PA Overcurrent",
        "MTQ_COIL_OPEN_SHORT": "MTQ Coil Open / Short",
        "RAIL_5V0_BROWNOUT": "5.0 V Rail Brownout",
        "RAIL_3V3_BROWNOUT": "3.3 V Rail Brownout",
        "RW_SPEED_RUNAWAY": "RW Speed Runaway",
    }
    return mapping.get(raw, raw.replace("_", " ").title())


def make_fault_matrix_18():
    """3-panel 18-mode breakdown from real_dataset_stress_fault_matrix.json."""
    with open(RES / "real_dataset_stress_fault_matrix.json", "r", encoding="utf-8") as f:
        fm = json.load(f)
    modes = fm["per_mode"]

    cat_colors = {
        "1 Abrupt step/spike": CRIMSON,
        "2 Gradual ramp (600 s)": NAVY,
        "3 Flatline/bus lockup": AMBER,
        "4 Intermittent (20 s on/off)": PURPLE,
        "5 Compound 1.5-sigma": TEAL,
    }

    labels = [_clean_fault_name(m["fault_type"]) for m in modes]
    f1s = [m["event_f1_local"] for m in modes]
    leads = [m["mean_lead_s"] for m in modes]
    twins = [m["clean_twin_events"] for m in modes]
    colors = [cat_colors.get(m["category"], SLATE) for m in modes]

    y = np.arange(len(modes))
    fig, axes = plt.subplots(
        1, 3, figsize=(11.2, 5.4), sharey=True, gridspec_kw={"width_ratios": [1.05, 0.9, 0.85]}
    )

    axes[0].barh(y, f1s, color=colors, height=0.72, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel("Fault-Local Event F1 (Zero PA)")
    axes[0].set_title("(a) Per-Mode Detectability")
    axes[0].grid(axis="x", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)

    axes[1].barh(y, leads, color=colors, height=0.72, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    axes[1].set_xlim(0.0, 315.0)
    axes[1].set_xlabel("Mean Warning Margin (s)")
    axes[1].set_title("(b) Pre-Failure Lead Time")
    axes[1].grid(axis="x", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)
    for yi, ld in zip(y, leads):
        if ld >= 15.0:
            axes[1].text(ld + 5.0, yi, f"{ld:.0f} s", va="center", fontsize=7.5, color="#0F172A")

    axes[2].barh(y, twins, color=SLATE, height=0.72, alpha=0.82, edgecolor="#1E293B", linewidth=0.35, zorder=3)
    axes[2].set_xlim(0.0, 11.5)
    axes[2].set_xlabel("Fault-Free Twin False-Alarm Events")
    axes[2].set_title("(c) Baseline Alarm Control")
    axes[2].grid(axis="x", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.0)

    legend_handles = [Patch(facecolor=c, edgecolor="#1E293B", linewidth=0.4, label=k) for k, c in cat_colors.items()]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 1.02),
        ncol=5,
        fontsize=7.8,
        frameon=True,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], w_pad=1.2)
    save_both(fig, "fig_fault_matrix_18")


def make_real_flight_and_heatmap():
    """Light-mode 3-panel real flight benchmark + heatmap from real_flight_stress_test.json."""
    with open(RES / "real_flight_stress_test.json", "r", encoding="utf-8") as f:
        rf = json.load(f)

    smap = rf["nasa_smap_msl"]["SMAP"]
    msl = rf["nasa_smap_msl"]["MSL"]
    ops = rf["esa_opssat"]

    # 1. Real flight 3-panel benchmark
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.45))

    datasets = ["NASA SMAP\n(55 ch)", "NASA MSL\n(27 ch)", "ESA OPS-SAT\n(529 segs)"]
    x = np.arange(3)
    w = 0.25

    f1_ours = [
        smap["OrbitFiLM-TCN v2.1 (c_orb=0)"]["event_f1"],
        msl["OrbitFiLM-TCN v2.1 (c_orb=0)"]["event_f1"],
        ops["OrbitFiLM-TCN v2.1 (c_orb=0)"]["segment_f1"],
    ]
    f1_pca = [
        smap["PCA + Mahalanobis"]["event_f1"],
        msl["PCA + Mahalanobis"]["event_f1"],
        ops["PCA (8-Lag)"]["segment_f1"],
    ]
    f1_rz = [
        smap["Rolling Z-Score (W=64)"]["event_f1"],
        msl["Rolling Z-Score (W=64)"]["event_f1"],
        ops["Rolling Z-Score (W=64)"]["segment_f1"],
    ]

    for off, vals, col, lbl in [
        (-w, f1_ours, NAVY, r"OrbitFiLM v2.1 ($c_{\mathrm{orb}}=0$)"),
        (0.0, f1_pca, AMBER, "PCA / 8-Lag PCA"),
        (w, f1_rz, SLATE, "Rolling Z (W=64)"),
    ]:
        bars = ax1.bar(x + off, vals, width=w, color=col, label=lbl, zorder=3)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.0, color="#0F172A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylim(0.0, 0.78)
    ax1.set_ylabel("Unadjusted Event / Segment F1")
    ax1.set_title("(a) Zero-Shot Flight Transfer F1")
    ax1.grid(axis="y", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)
    ax1.legend(loc="upper right", fontsize=7.3)

    # Panel (b): Nominal FPR (%)
    fpr_ours = [
        smap["OrbitFiLM-TCN v2.1 (c_orb=0)"]["clean_fpr_pct"],
        msl["OrbitFiLM-TCN v2.1 (c_orb=0)"]["clean_fpr_pct"],
        ops["OrbitFiLM-TCN v2.1 (c_orb=0)"]["nominal_fpr_pct"],
    ]
    fpr_pca = [
        smap["PCA + Mahalanobis"]["clean_fpr_pct"],
        msl["PCA + Mahalanobis"]["clean_fpr_pct"],
        ops["PCA (8-Lag)"]["nominal_fpr_pct"],
    ]
    fpr_rz = [
        smap["Rolling Z-Score (W=64)"]["clean_fpr_pct"],
        msl["Rolling Z-Score (W=64)"]["clean_fpr_pct"],
        ops["Rolling Z-Score (W=64)"]["nominal_fpr_pct"],
    ]
    for off, vals, col in [(-w, fpr_ours, NAVY), (0.0, fpr_pca, AMBER), (w, fpr_rz, SLATE)]:
        bars = ax2.bar(x + off, vals, width=w, color=col, zorder=3)
        for b in bars:
            h = b.get_height()
            lbl = f"{h:.1f}%" if h >= 0.05 else "0%"
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.25, lbl,
                     ha="center", va="bottom", fontsize=6.7, color="#0F172A")

    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets)
    ax2.set_ylim(0.0, 16.5)
    ax2.set_ylabel("Nominal False Positive Rate (%)")
    ax2.set_title("(b) Nominal FPR (Lower Better)")
    ax2.grid(axis="y", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)

    # Panel (c): NASA Point vs Contextual Recall
    cats = ["SMAP\nPoint", "SMAP\nContext.", "MSL\nPoint", "MSL\nContext."]
    x4 = np.arange(4)
    rec_ours = [
        smap["OrbitFiLM-TCN v2.1 (c_orb=0)"]["point_recall_pct"],
        smap["OrbitFiLM-TCN v2.1 (c_orb=0)"]["contextual_recall_pct"],
        msl["OrbitFiLM-TCN v2.1 (c_orb=0)"]["point_recall_pct"],
        msl["OrbitFiLM-TCN v2.1 (c_orb=0)"]["contextual_recall_pct"],
    ]
    rec_pca = [
        smap["PCA + Mahalanobis"]["point_recall_pct"],
        smap["PCA + Mahalanobis"]["contextual_recall_pct"],
        msl["PCA + Mahalanobis"]["point_recall_pct"],
        msl["PCA + Mahalanobis"]["contextual_recall_pct"],
    ]
    rec_rz = [
        smap["Rolling Z-Score (W=64)"]["point_recall_pct"],
        smap["Rolling Z-Score (W=64)"]["contextual_recall_pct"],
        msl["Rolling Z-Score (W=64)"]["point_recall_pct"],
        msl["Rolling Z-Score (W=64)"]["contextual_recall_pct"],
    ]
    for off, vals, col in [(-w, rec_ours, NAVY), (0.0, rec_pca, AMBER), (w, rec_rz, SLATE)]:
        bars = ax3.bar(x4 + off, vals, width=w, color=col, zorder=3)
        for b in bars:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%",
                     ha="center", va="bottom", fontsize=6.8, color="#0F172A")

    ax3.set_xticks(x4)
    ax3.set_xticklabels(cats)
    ax3.set_ylim(0.0, 102.0)
    ax3.set_ylabel("Event Recall (%)")
    ax3.set_title("(c) NASA Point vs. Contextual")
    ax3.grid(axis="y", linestyle="--", color=GRID_COLOR, alpha=0.7, zorder=0)

    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig_real_flight")

    # 2. Clean Light-Mode 5-Mode Stress Heatmap
    fmm = rf["failure_mode_matrix"]
    row_keys = [
        "OrbitFiLM-TCN v2.1 (Full)",
        "OrbitFiLM-TCN (Max-Only)",
        "PCA + Mahalanobis",
        "Rolling Z-Score (W=64)",
    ]
    row_labels = [
        "OrbitFiLM-TCN v2.1 (Full)",
        "OrbitFiLM-TCN (Max-Only)",
        "PCA + Mahalanobis",
        "Rolling Z-Score (W=64)",
    ]
    col_labels = [
        "Abrupt Step\n(n=4)",
        "Slow Ramp\n(600 s, n=7)",
        "Flatline / Stuck\n(n=3)",
        "Intermittent\n(20 s, n=6)",
        r"Compound" + "\n" + r"(1.5$\sigma$)",
        r"Compound" + "\n" + r"(2.0$\sigma$)",
    ]

    mat = np.zeros((4, 6), dtype=float)
    leads = np.zeros(4, dtype=float)
    for i, rk in enumerate(row_keys):
        r = fmm[rk]
        mat[i, 0] = r["abrupt_step_recall_pct"]
        mat[i, 1] = r["slow_ramp_recall_pct"]
        mat[i, 2] = r["flatline_recall_pct"]
        mat[i, 3] = r["intermittent_20s_recall_pct"]
        mat[i, 4] = r["compound_1p5sigma_pct"]
        mat[i, 5] = r["compound_2p0sigma_pct"]
        leads[i] = r["slow_ramp_lead_s"]

    fig, ax = plt.subplots(figsize=(9.6, 3.3))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")

    for i in range(4):
        for j in range(6):
            val = mat[i, j]
            txt = f"{val:.1f}%"
            if j == 1:
                txt += f"\n({leads[i]:.1f} s)"
            fg = "#FFFFFF" if val >= 55.0 else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", color=fg,
                    fontsize=8.3, fontweight="bold" if i == 0 else "normal")

    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels(row_labels, fontweight="medium")
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Recall / Catch Rate (%)", fontsize=8.5)
    ax.set_title("Five-Mode CubeSat Stress Breakdown (Zero PA, Weight-Frozen Guard Upgrade)")

    fig.tight_layout()
    save_both(fig, "fig_failure_matrix")


if __name__ == "__main__":
    set_pub_style()
    make_ablation_combined()
    make_external_smap_msl()
    make_fault_matrix_18()
    make_real_flight_and_heatmap()
    print("Generated all publication PDF+PNG figures in", OUT)
