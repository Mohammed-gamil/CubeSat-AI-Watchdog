"""Comprehensive Zero-Shot, 1-Orbit Calibrated, Prognostics Lead-Time & Stress-Test Benchmarks."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .baselines import PCAMahalanobisDetector, RollingZScoreDetector, build_max_only_ablation_engine
from .dataset import (
    RobustBaselineNormalizer,
    generate_cubesat_corpus,
    load_mission_npz,
    load_nasa_smap_msl_if_available,
)
from .metrics import (
    compute_clean_fpr,
    compute_event_metrics,
    compute_prognostic_lead_time,
    compute_root_cause_accuracy,
    compute_vus_pr,
    run_compound_stress_test,
)
from .model import OrbitFiLMTCN, count_stm32_footprint
from .prognostics import FDIRPrognosticsEngine, PrognosticsConfig


def _unified_continuous_score(eng: FDIRPrognosticsEngine, out: Dict[str, np.ndarray], include_compound_prog: bool = True) -> np.ndarray:
    """Dimensionless severity ratio across normalized max, Mahalanobis, prognostic, system fusion, and Guard."""
    norm_max = np.max(
        np.stack([out["score_max"][:, s] / eng.sub_calibs[s].tau_max_warn for s in range(4)], axis=1),
        axis=1,
    )
    guard_boost = 2.5 * (np.max(out["guard_flags"], axis=1) > 0).astype(np.float32)
    if not include_compound_prog:
        return np.maximum(norm_max, guard_boost).astype(np.float32)
    norm_comp = np.max(
        np.stack([out["score_comp"][:, s] / eng.sub_calibs[s].tau_comp_warn for s in range(4)], axis=1),
        axis=1,
    )
    norm_prog = np.max(out["score_prog"], axis=1)
    norm_sys = out["score_sys_prog"] / max(eng.tau_sys_prog_warn, 0.5)
    return np.maximum.reduce([norm_max, norm_comp, norm_prog, norm_sys, guard_boost]).astype(np.float32)


def _split_eval_window(m: Dict[str, Any]) -> Dict[str, Any]:
    """Extract clean Orbit-1 commissioning [0:comm_end] and held-out operational window [comm_end:]."""
    comm_end = int(m["meta"].get("comm_end_s", 5940))
    assert np.all(m["fault_labels"][:comm_end] == 0), f"Fault leaked into commissioning window of {m['mission_name']}"
    return {
        "mission_name": m["mission_name"],
        "tel_comm": m["telemetry_32"][:comm_end],
        "c_comm": m["c_orb"][:comm_end],
        "telemetry_32": m["telemetry_32"][comm_end:],
        "c_orb": m["c_orb"][comm_end:],
        "fault_labels": m["fault_labels"][comm_end:],
        "fault_subsys": m["fault_subsys"][comm_end:],
        "datasheet_limits": m["datasheet_limits"],
        "t_sec": m["t_sec"][comm_end:] - m["t_sec"][comm_end],
    }


def run_benchmark(
    data_dir: str = "fdir_ai/data",
    ckpt_path: str = "fdir_ai/checkpoints/orbit_film_tcn_v2.pt",
    results_dir: str = "fdir_ai/results",
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    corpus = generate_cubesat_corpus(out_dir=data_dir, force=False, max_workers=4)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    short_model = OrbitFiLMTCN(long_horizon_heads=False)
    long_model = OrbitFiLMTCN(long_horizon_heads=True)
    short_model.load_state_dict(ckpt["short_state"])
    long_model.load_state_dict(ckpt["long_state"])
    short_model.set_qat(bool(ckpt.get("qat", True)))
    long_model.set_qat(bool(ckpt.get("qat", True)))
    fp = count_stm32_footprint(short_model, long_model)

    raw_tests = {Path(p).stem: load_mission_npz(p) for p in corpus["test"]}
    test_evals = {name: _split_eval_window(m) for name, m in raw_tests.items()}

    # 1. Full OrbitFiLM-TCN v2.1 Engine calibrated strictly on clean validation orbits (zero test leakage)
    full_engine = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=True), device=device)
    full_engine.fit_calibration(corpus["val"], use_mission_baseline=True, debias_per_mission=True)

    # Pure Zero-Shot Pre-Commissioning variant (Datasheet norm, L_s=I_8, no bias-integrating CUSUM)
    zs_engine = FDIRPrognosticsEngine(
        short_model,
        long_model,
        cfg=PrognosticsConfig(quantize_ring_q11=True, use_mahalanobis=False, enable_compound=True, enable_prognostics=False, enable_guard=True),
        device=device,
    )
    zs_engine.fit_calibration(corpus["val"], use_mission_baseline=False, debias_per_mission=False)

    # True single-tier Max-Only reactive ablation (no compound, no prognostics, no System Fusion)
    max_engine = build_max_only_ablation_engine(short_model, long_model, corpus["val"], device=device)

    # Classical strong baselines
    rz_det = RollingZScoreDetector(window=64, persist_ticks=3)
    rz_det.fit_calibration(corpus["val"])

    pca_det = PCAMahalanobisDetector(n_components=5, persist_ticks=4)
    pca_det.fit_calibration(corpus["val"])

    # Calibrate each test mission's 1-orbit normalizer & engine STRICTLY on its own Orbit-1 clean commissioning segment
    comm_norms: Dict[str, RobustBaselineNormalizer] = {}
    cal_engines: Dict[str, FDIRPrognosticsEngine] = {}
    for name, ev in test_evals.items():
        ce = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=True), device=device)
        ce.sub_calibs = copy.deepcopy(full_engine.sub_calibs)
        ce.tau_sys_prog_warn = full_engine.tau_sys_prog_warn
        ce.tau_sys_prog_crit = full_engine.tau_sys_prog_crit
        comm_norms[name] = ce.calibrate_mission_baseline_covariance(ev["tel_comm"], ev["c_comm"], datasheet_limits=ev["datasheet_limits"])
        cal_engines[name] = ce

    # --- Evaluate Zero-Shot vs 1-Orbit Calibrated across held-out operational windows ---
    scenario_rows: List[Dict[str, Any]] = []
    for name, ev_m in test_evals.items():
        y_bin = ev_m["fault_labels"] > 0
        norm_ds = RobustBaselineNormalizer.from_datasheet_limits(ev_m["datasheet_limits"])
        cal_engine = cal_engines[name]
        norm_1orb = comm_norms[name]

        if name == "test_clean_fpr_audit":
            out_cal = cal_engine.evaluate_mission(ev_m["telemetry_32"], ev_m["c_orb"], ev_m["datasheet_limits"], normalizer=norm_1orb)
            out_zs = zs_engine.evaluate_mission(ev_m["telemetry_32"], ev_m["c_orb"], ev_m["datasheet_limits"], normalizer=norm_ds)
            scenario_rows.append(
                {
                    "scenario": name,
                    "mode": "1-Orbit Calibrated",
                    "clean_fpr_pct": compute_clean_fpr(out_cal["state_sys"]),
                    "clean_fpr_zs_pct": compute_clean_fpr(out_zs["state_sys"]),
                }
            )
            continue

        # Pure Zero-Shot
        out_zs = zs_engine.evaluate_mission(ev_m["telemetry_32"], ev_m["c_orb"], ev_m["datasheet_limits"], normalizer=norm_ds)
        ev_zs = compute_event_metrics(y_bin, out_zs["state_sys"] > 0)
        cont_zs = _unified_continuous_score(zs_engine, out_zs, include_compound_prog=True)
        vus_zs = compute_vus_pr(y_bin, cont_zs)
        rca_zs = compute_root_cause_accuracy(ev_m["fault_labels"], ev_m["fault_subsys"], out_zs["state_sys"], out_zs["root_cause_sub"])
        scenario_rows.append(
            {
                "scenario": name,
                "mode": "Zero-Shot (Datasheet)",
                **ev_zs,
                "vus_pr": vus_zs,
                "rca_pct": rca_zs,
                "lead_s": compute_prognostic_lead_time(ev_m["fault_labels"], out_zs["state_sys"])["mean_lead_time_s"],
            }
        )

        # 1-Orbit Nominal Calibrated
        out_cal = cal_engine.evaluate_mission(ev_m["telemetry_32"], ev_m["c_orb"], ev_m["datasheet_limits"], normalizer=norm_1orb)
        ev_cal = compute_event_metrics(y_bin, out_cal["state_sys"] > 0)
        cont_cal = _unified_continuous_score(cal_engine, out_cal, include_compound_prog=True)
        vus_cal = compute_vus_pr(y_bin, cont_cal)
        rca_cal = compute_root_cause_accuracy(ev_m["fault_labels"], ev_m["fault_subsys"], out_cal["state_sys"], out_cal["root_cause_sub"])
        lead_cal = compute_prognostic_lead_time(ev_m["fault_labels"], out_cal["state_sys"])
        scenario_rows.append(
            {
                "scenario": name,
                "mode": "1-Orbit Calibrated",
                **ev_cal,
                "vus_pr": vus_cal,
                "rca_pct": rca_cal,
                "lead_s": lead_cal["mean_lead_time_s"],
                "lead_detail": lead_cal,
            }
        )

    # --- Head-to-Head Comparison across Held-Out Faulted Windows ---
    faulted_names = [
        "test_unseen_mixed_abrupt_ramp",
        "test_slow_prognostic_ramps",
        "test_unseen_flatsat_cairo",
        "test_unseen_custom_yaml_bom",
    ]
    method_names = [
        "Rolling Z-Score (W=64)",
        "PCA + Mahalanobis",
        "OrbitFiLM-TCN (Max-Only)",
        "OrbitFiLM-TCN v2.1 (Full)",
    ]
    ablation_summary: Dict[str, Dict[str, float]] = {}

    clean_audit = test_evals["test_clean_fpr_audit"]
    clean_norm = comm_norms["test_clean_fpr_audit"]
    cal_clean_engine = cal_engines["test_clean_fpr_audit"]

    # Quantization Q11 fidelity check on slow ramps & clean audit held-out windows
    m_ramp = test_evals["test_slow_prognostic_ramps"]
    norm_ramp = comm_norms["test_slow_prognostic_ramps"]
    cal_ramp_engine = cal_engines["test_slow_prognostic_ramps"]

    fp32_ramp_engine = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=False), device=device)
    fp32_ramp_engine.sub_calibs = copy.deepcopy(cal_ramp_engine.sub_calibs)
    fp32_ramp_engine.tau_sys_prog_warn = cal_ramp_engine.tau_sys_prog_warn
    fp32_ramp_engine.tau_sys_prog_crit = cal_ramp_engine.tau_sys_prog_crit

    out_q11 = cal_ramp_engine.evaluate_mission(m_ramp["telemetry_32"], m_ramp["c_orb"], m_ramp["datasheet_limits"], normalizer=norm_ramp)
    out_fp32 = fp32_ramp_engine.evaluate_mission(m_ramp["telemetry_32"], m_ramp["c_orb"], m_ramp["datasheet_limits"], normalizer=norm_ramp)
    f1_q11 = compute_event_metrics(m_ramp["fault_labels"] > 0, out_q11["state_sys"] > 0)["event_f1"]
    f1_fp32 = compute_event_metrics(m_ramp["fault_labels"] > 0, out_fp32["state_sys"] > 0)["event_f1"]
    q11_f1_delta = abs(f1_q11 - f1_fp32)

    fp32_clean_engine = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=False), device=device)
    fp32_clean_engine.sub_calibs = copy.deepcopy(cal_clean_engine.sub_calibs)
    fp32_clean_engine.tau_sys_prog_warn = cal_clean_engine.tau_sys_prog_warn
    fp32_clean_engine.tau_sys_prog_crit = cal_clean_engine.tau_sys_prog_crit

    out_cl_q11 = cal_clean_engine.evaluate_mission(clean_audit["telemetry_32"], clean_audit["c_orb"], clean_audit["datasheet_limits"], normalizer=clean_norm)
    out_cl_fp32 = fp32_clean_engine.evaluate_mission(clean_audit["telemetry_32"], clean_audit["c_orb"], clean_audit["datasheet_limits"], normalizer=clean_norm)
    clean_max_score_diff = float(np.max(np.abs(out_cl_q11["score_max"] - out_cl_fp32["score_max"])))
    clean_median_rel_diff_pct = float(100.0 * np.median(np.abs(out_cl_q11["score_max"] - out_cl_fp32["score_max"]) / np.maximum(out_cl_fp32["score_max"], 0.1)))

    for mname in method_names:
        f1s, precs, recs, vuss, leads = [], [], [], [], []
        for tname in faulted_names:
            tm = test_evals[tname]
            yn = tm["fault_labels"] > 0
            nm = comm_norms[tname]
            det = cal_engines[tname] if mname == "OrbitFiLM-TCN v2.1 (Full)" else (
                rz_det if mname == "Rolling Z-Score (W=64)" else (pca_det if mname == "PCA + Mahalanobis" else max_engine)
            )
            out = det.evaluate_mission(tm["telemetry_32"], tm["c_orb"], tm["datasheet_limits"], normalizer=nm)
            ev = compute_event_metrics(yn, out["state_sys"] > 0)
            f1s.append(ev["event_f1"])
            precs.append(ev["event_precision"])
            recs.append(ev["event_recall"])

            if mname == "OrbitFiLM-TCN v2.1 (Full)":
                cont = _unified_continuous_score(det, out, include_compound_prog=True)
            elif mname == "OrbitFiLM-TCN (Max-Only)":
                cont = _unified_continuous_score(det, out, include_compound_prog=False)
            else:
                cont = out["score"]
            vuss.append(compute_vus_pr(yn, cont))
            if tname == "test_slow_prognostic_ramps":
                leads.append(compute_prognostic_lead_time(tm["fault_labels"], out["state_sys"])["mean_lead_time_s"])

        det_cl = cal_clean_engine if mname == "OrbitFiLM-TCN v2.1 (Full)" else (
            rz_det if mname == "Rolling Z-Score (W=64)" else (pca_det if mname == "PCA + Mahalanobis" else max_engine)
        )
        out_cl = det_cl.evaluate_mission(clean_audit["telemetry_32"], clean_audit["c_orb"], clean_audit["datasheet_limits"], normalizer=clean_norm)
        fpr_cl = compute_clean_fpr(out_cl["state_sys"])
        stress = run_compound_stress_test(det_cl, clean_audit, clean_norm, n_trials=16, drift_sigma=1.5, n_channels=4, duration_s=120)

        ablation_summary[mname] = {
            "mean_event_f1": float(np.mean(f1s)),
            "mean_event_prec": float(np.mean(precs)),
            "mean_event_rec": float(np.mean(recs)),
            "mean_vus_pr": float(np.mean(vuss)),
            "slow_ramp_lead_s": float(leads[0]) if leads else 0.0,
            "clean_fpr_pct": float(fpr_cl),
            "compound_1p5sigma_catch_pct": float(stress["catch_rate_pct"]),
        }

    nasa_info: Dict[str, Any] = {"available": False}
    nasa_bundle = load_nasa_smap_msl_if_available()
    if nasa_bundle is not None:
        nasa_info = {"available": True, "keys": list(nasa_bundle.keys()), "shape_X": list(nasa_bundle["X_test"].shape)}

    summary = {
        "footprint": fp,
        "scenarios": scenario_rows,
        "ablation": ablation_summary,
        "q11_audit": {
            "f1_delta": q11_f1_delta,
            "clean_max_score_diff": clean_max_score_diff,
            "clean_median_rel_diff_pct": clean_median_rel_diff_pct,
        },
        "nasa_local_bundle": nasa_info,
    }
    with open(res_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ZERO-SHOT vs 1-ORBIT CALIBRATED BENCHMARK (NO POINT ADJUSTMENT) ===")
    for row in scenario_rows:
        if row["scenario"] == "test_clean_fpr_audit":
            print(f"  {row['scenario']:30s} | Clean FPR (1-Orb): {row['clean_fpr_pct']:.2f}% | Clean FPR (ZS): {row['clean_fpr_zs_pct']:.2f}%")
        else:
            print(
                f"  {row['scenario']:30s} | {row['mode']:21s} | F1={row['event_f1']:.3f} "
                f"(P={row['event_precision']:.2f}, R={row['event_recall']:.2f}) | VUS-PR={row['vus_pr']:.3f} | "
                f"Lead={row['lead_s']:.1f}s | RCA={row['rca_pct']:.1f}%"
            )

    print("\n=== HEAD-TO-HEAD BASELINES, ABLATION & STRESS TEST ===")
    for mname, stats in ablation_summary.items():
        print(
            f"  {mname:28s} | F1={stats['mean_event_f1']:.3f} | VUS-PR={stats['mean_vus_pr']:.3f} | "
            f"Lead={stats['slow_ramp_lead_s']:5.1f}s | 1.5s Catch={stats['compound_1p5sigma_catch_pct']:5.1f}% | "
            f"Clean FPR={stats['clean_fpr_pct']:.2f}%"
        )
    print(f"\n[Q11 Audit] F1 Delta={q11_f1_delta:.4f} | Clean Max Diff={clean_max_score_diff:.5f} | Clean Med Rel Diff={clean_median_rel_diff_pct:.3f}%")

    # Fig 1: Slow-Ramp Early Warning Trajectory
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.2), dpi=150, sharex=True)
    t_min = m_ramp["t_sec"] / 60.0
    axes[0].plot(t_min, out_q11["score_sys_prog"], label=r"System Prognostic Score $S_{\mathrm{sys,prog}}$", color="#1f77b4")
    axes[0].axhline(cal_ramp_engine.tau_sys_prog_warn, color="orange", linestyle="--", label="Prognostic Warning Threshold")
    axes[0].plot(t_min, np.max(out_q11["score_prog"], axis=1), alpha=0.65, label=r"Max Subsystem Prog Ratio", color="#2ca02c")
    axes[0].set_ylabel("Normalized Score")
    axes[0].set_title("Early Prognostics on 600s Gradual Degradation Ramps (Held-Out 3U Polar Orbits 2-4)")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].step(t_min, out_q11["state_sys"], where="post", label="OrbitFiLM-TCN v2.1 State (0=Nom, 1=Warn, 2=Crit)", color="#d62728", linewidth=1.6)
    axes[1].fill_between(t_min, 0, (m_ramp["fault_labels"] > 0).astype(float) * 2.0, alpha=0.18, color="gray", label="Ground-Truth Ramp Envelope")
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_yticklabels(["NOMINAL (0)", "WARN (1)", "CRIT (2)"])
    axes[1].set_xlabel("Operational Time After Commissioning Orbit 1 (minutes)")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "prognostics_leadtime.png")
    plt.close(fig)

    # Fig 2: Ablation + Compound Stress Comparison
    mnames = list(ablation_summary.keys())
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=150)
    x = np.arange(len(mnames))
    w = 0.35
    ax[0].bar(x - w / 2, [ablation_summary[k]["mean_event_f1"] for k in mnames], width=w, label="Unadjusted Event F1", color="#2ca02c")
    ax[0].bar(x + w / 2, [ablation_summary[k]["mean_vus_pr"] for k in mnames], width=w, label="VUS-PR", color="#1f77b4")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([n.replace(" ", "\n") for n in mnames], fontsize=8)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Unadjusted Event F1 & VUS-PR Across Baselines")
    ax[0].legend()
    ax[0].grid(axis="y", alpha=0.3)

    ax[1].bar(x, [ablation_summary[k]["compound_1p5sigma_catch_pct"] for k in mnames], width=0.5, color=["#7f7f7f", "#ff7f0e", "#9467bd", "#d62728"])
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([n.replace(" ", "\n") for n in mnames], fontsize=8)
    ax[1].set_ylim(0, 108)
    ax[1].set_ylabel("Catch Rate (%)")
    ax[1].set_title(r"Sub-Threshold 1.5$\sigma$ 4-Channel Compound Drift Catch Rate")
    ax[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "ablation_comparison.png")
    plt.close(fig)

    # Fig 3: Prognostic Lead Time comparison bar
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    ax.bar(x, [ablation_summary[k]["slow_ramp_lead_s"] for k in mnames], width=0.5, color=["#7f7f7f", "#ff7f0e", "#9467bd", "#1f77b4"])
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in mnames], fontsize=8)
    ax.set_ylabel("Mean Early Warning Lead Time (s)")
    ax.set_title("Prognostic Lead Time on 600s Gradual Degradation Faults")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "compound_stress_test.png")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    run_benchmark()
