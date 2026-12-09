"""CLI entrypoint for single-mission simulation and multi-orbit corpus generation."""

from __future__ import annotations

import argparse
import os
import time
import numpy as np

from .config import MissionConfig
from .presets import build_preset, get_preset_names, random_domain_mission
from .simulator import CubeSatSimulator


def save_dashboard_plot(res, out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_min = res.t_sec / 60.0
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, facecolor="#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9")
        ax.grid(True, alpha=0.22, color="#8b949e")
        for s in ax.spines.values():
            s.set_color("#30363d")

    # Panel 1: Eclipse & Beta & Altitude
    ax = axes[0]
    ax.plot(t_min, res.ground_truth["eclipse"], color="#f85149", lw=1.4, label="Eclipse Fraction")
    ax.plot(t_min, res.c_orb[:, 7], color="#a371f7", lw=1.2, label="Radiation Index")
    ax.set_ylabel("Orbital Context", color="#c9d1d9")
    ax.set_title(
        f"{res.mission_name} | Beta={np.mean(res.ground_truth['beta_deg']):.1f} deg | Alt={np.mean(res.ground_truth['alt_km']):.1f} km",
        color="#f0f6fc",
        fontweight="bold",
    )
    ax.legend(loc="upper right", facecolor="#161b22", labelcolor="#c9d1d9")

    # Panel 2: EPS Solar Power, Battery V, 3.3V Rail
    ax = axes[1]
    ax.plot(t_min, res.telemetry_32[:, 0], color="#58a6ff", lw=1.3, label="V_batt (V)")
    ax.plot(t_min, res.telemetry_32[:, 2], color="#3fb950", lw=1.2, label="V_3v3 (V)")
    ax2 = ax.twinx()
    ax2.plot(t_min, res.ground_truth["p_solar_W"], color="#d29922", lw=1.2, alpha=0.85, label="P_solar (W)")
    ax2.tick_params(colors="#d29922")
    ax.set_ylabel("Voltage (V)", color="#c9d1d9")
    ax2.set_ylabel("Solar Power (W)", color="#d29922")
    ax.legend(loc="upper left", facecolor="#161b22", labelcolor="#c9d1d9")

    # Panel 3: ADCS Gyro & Magnetometer Norm
    ax = axes[2]
    ax.plot(t_min, res.telemetry_32[:, 8], color="#79c0ff", lw=1.0, label="Gyro X (dps)")
    ax.plot(t_min, res.telemetry_32[:, 9], color="#ffa657", lw=1.0, label="Gyro Y (dps)")
    b_norm = np.linalg.norm(res.telemetry_32[:, 11:14], axis=1)
    ax3 = ax.twinx()
    ax3.plot(t_min, b_norm, color="#56d364", lw=1.0, alpha=0.8, label="|B_meas| (uT)")
    ax3.tick_params(colors="#56d364")
    ax.set_ylabel("Gyro (dps)", color="#c9d1d9")
    ax3.set_ylabel("|B| (uT)", color="#56d364")
    ax.legend(loc="upper left", facecolor="#161b22", labelcolor="#c9d1d9")

    # Panel 4: 6-Node Thermal & Fault Windows
    ax = axes[3]
    labels = ["T_chassis", "T_batt", "T_obc", "T_adcs", "T_rw", "T_comms"]
    colors = ["#ffa657", "#ff7b72", "#58a6ff", "#3fb950", "#d2a8ff", "#79c0ff"]
    for idx, (lb, cl) in enumerate(zip(labels, colors)):
        ax.plot(t_min, res.telemetry_32[:, 16 + idx], color=cl, lw=1.1, label=lb)
    fault_mask = res.fault_labels > 0
    if np.any(fault_mask):
        ymin, ymax = ax.get_ylim()
        ax.fill_between(t_min, ymin, ymax, where=fault_mask, color="#f85149", alpha=0.20, label="Injected Fault")
    ax.set_ylabel("Temp (C)", color="#c9d1d9")
    ax.set_xlabel("Mission Time (minutes)", color="#c9d1d9")
    ax.legend(loc="upper left", ncol=4, fontsize=8, facecolor="#161b22", labelcolor="#c9d1d9")

    plt.tight_layout()
    plt.savefig(out_png, dpi=150, facecolor="#0d1117")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Modular CubeSat Orbital Digital Twin CLI")
    parser.add_argument("--preset", choices=get_preset_names(), default="egypt_2u_dual_stm32_iss")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML MissionConfig file")
    parser.add_argument("--hours", type=float, default=None, help="Override simulation duration in hours")
    parser.add_argument("--fs", type=float, default=None, help="Override sampling rate in Hz")
    parser.add_argument("--faults", action="store_true", help="Inject fault schedule for preset runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Save result .npz path")
    parser.add_argument("--plot", type=str, default=None, help="Save 4-panel verification plot .png")
    parser.add_argument("--generate-corpus", action="store_true", help="Generate multi-orbit randomized corpus")
    parser.add_argument("--corpus-dir", type=str, default="cubesat_corpus")
    parser.add_argument("--corpus-episodes", type=int, default=6)
    args = parser.parse_args()

    if args.generate_corpus:
        os.makedirs(args.corpus_dir, exist_ok=True)
        for k in range(args.corpus_episodes):
            hrs = args.hours if args.hours is not None else 3.2
            fs = args.fs if args.fs is not None else 1.0
            cfg = random_domain_mission(seed=args.seed + k, duration_hours=hrs, sampling_hz=fs, inject_faults=(k % 2 == 1))
            t0 = time.time()
            res = CubeSatSimulator(cfg).run()
            out_p = os.path.join(args.corpus_dir, f"ep_{k:02d}_{cfg.name}.npz")
            res.save_npz(out_p)
            print(f"[{k+1}/{args.corpus_episodes}] {cfg.name} -> {out_p} | shape={res.telemetry_32.shape} | faults={int(np.sum(res.fault_labels > 0))} | {time.time()-t0:.2f}s")
        return

    if args.config:
        cfg = MissionConfig.from_yaml(args.config)
        if args.hours is not None:
            cfg.duration_hours = args.hours
        if args.fs is not None:
            cfg.sampling_hz = args.fs
    else:
        cfg = build_preset(
            args.preset,
            duration_hours=args.hours if args.hours is not None else 3.2,
            sampling_hz=args.fs if args.fs is not None else 1.0,
            inject_faults=args.faults,
            seed=args.seed,
        )

    t0 = time.time()
    res = CubeSatSimulator(cfg).run()
    dt_wall = time.time() - t0
    print(f"Simulated '{res.mission_name}': {res.telemetry_32.shape[0]} steps in {dt_wall:.2f}s | faults={int(np.sum(res.fault_labels > 0))}")

    if args.out:
        res.save_npz(args.out)
        print(f"Saved NPZ: {args.out}")
    if args.plot:
        save_dashboard_plot(res, args.plot)
        print(f"Saved Plot: {args.plot}")


if __name__ == "__main__":
    main()
