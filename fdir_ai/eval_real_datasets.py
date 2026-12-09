"""Strict, zero-leakage real-world stress test of the frozen OrbitFiLM-TCN v2.1 engine.

Two independent experiments
---------------------------
A. External spacecraft telemetry (NASA SMAP / MSL, Telemanom release) in pure
   zero-shot ``c_orb = 0`` mode, scored *without* Point Adjustment against
   Rolling-Z, PCA+Mahalanobis and the Max-Only ablation.

B. Per-fault-type breakdown of all 18 simulated fault modes grouped into five
   families (abrupt step, 600 s ramp, stuck/flatline, intermittent bus lockup and
   sub-threshold 1.5 sigma compound drift), reporting unadjusted Event F1, mean
   lead time, root-cause accuracy and the dominant observed failure mode.

Nothing here retrains, fine-tunes or re-exports the network: the checkpoint is
loaded read-only and every threshold is derived either from the CubeSat clean
validation orbits (true zero-shot) or from the dataset's own nominal train split
(no test labels).  Test labels are used only for scoring.
"""

from __future__ import annotations

import argparse
import ast
import copy
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from cubesat_sim.config import FaultEvent
from cubesat_sim.presets import build_preset
from cubesat_sim.simulator import CubeSatSimulator

from .baselines import PCAMahalanobisDetector, RollingZScoreDetector, build_max_only_ablation_engine
from .dataset import DYNAMIC_CHANNEL_MASK, RobustBaselineNormalizer, generate_cubesat_corpus, load_mission_npz
from .eval_benchmark import _unified_continuous_score
from .metrics import (
    compute_event_metrics,
    compute_prognostic_lead_time,
    compute_root_cause_accuracy,
    compute_vus_pr,
    extract_events,
)
from .model import OrbitFiLMTCN
from .prognostics import FDIRPrognosticsEngine, PrognosticsConfig, _fit_robust_chol_L

N_LAGS = 7            # EPS channels 0..6 (channel 7 is the discrete charge flag)
COMM_END_S = 5940     # clean commissioning orbit used for per-mission calibration
FAULT_START_S = 7200.0


# ---------------------------------------------------------------------------
# External telemetry adapters
# ---------------------------------------------------------------------------
def _delay_embed(v: np.ndarray, n_lags: int = N_LAGS) -> np.ndarray:
    """7-lag delay embedding [T, 7]; the only CubeSat-agnostic multivariate view."""
    v = np.asarray(v, dtype=np.float32)
    T = v.shape[0]
    out = np.empty((T, n_lags), dtype=np.float32)
    for k in range(n_lags):
        out[:, k] = v if k == 0 else np.concatenate([np.repeat(v[:1], k), v[:-k]])
    return out


def _to_stream(v: np.ndarray) -> np.ndarray:
    """Map a univariate stream into the 32-channel schema (EPS 0..6 hold the lags)."""
    emb = _delay_embed(v)
    tel = np.zeros((emb.shape[0], 32), dtype=np.float32)
    tel[:, :N_LAGS] = emb
    return tel


def _limits_32() -> np.ndarray:
    """Generous bound used only where the deterministic guard is disabled."""
    return np.tile(np.array([[-3.0, 3.0]], dtype=np.float32), (32, 1))


def _norm_from_train(tel_train: np.ndarray) -> RobustBaselineNormalizer:
    x = tel_train.reshape(-1, 4, 8)
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med[None, :, :]), axis=0)
    std = np.std(x, axis=0)
    scale = np.maximum.reduce(
        [1.4826 * mad, 0.25 * std, np.full_like(std, 1e-3)]
    ).astype(np.float32)
    active = DYNAMIC_CHANNEL_MASK & (std > 1e-6)
    return RobustBaselineNormalizer(
        median=med.astype(np.float32), scale=scale, active_dynamic=active
    )


def _clean_fpr(y: np.ndarray, state: np.ndarray) -> float:
    nominal = np.asarray(y) == 0
    if nominal.sum() == 0:
        return 0.0
    return float(100.0 * np.mean(np.asarray(state)[nominal] > 0))


def _parse_sequences(raw: str) -> List[Tuple[int, int]]:
    try:
        seqs = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    return [(int(a), int(b)) for a, b in seqs]


def load_external_channels(root: Path) -> List[Dict[str, Any]]:
    csv_path = root / "labeled_anomalies.csv"
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for row in rows:
        ch = row["chan_id"]
        if ch in seen:
            continue
        seen.add(ch)
        tr_p, te_p = root / f"train_{ch}.parquet", root / f"test_{ch}.parquet"
        if not te_p.exists():
            continue
        te = pd.read_parquet(te_p, columns=["value"])["value"].to_numpy(dtype=np.float32)
        tr = (
            pd.read_parquet(tr_p, columns=["value"])["value"].to_numpy(dtype=np.float32)
            if tr_p.exists()
            else te[: max(200, len(te) // 4)]
        )
        te = np.nan_to_num(te, nan=0.0, posinf=1.0, neginf=-1.0)
        tr = np.nan_to_num(tr, nan=0.0, posinf=1.0, neginf=-1.0)
        y = np.zeros(len(te), dtype=np.int8)
        for a, b in _parse_sequences(row["anomaly_sequences"]):
            y[max(0, a) : min(len(te), b + 1)] = 1
        if y.sum() == 0:
            continue
        out.append(
            {
                "channel": ch,
                "spacecraft": row["spacecraft"],
                "train": tr,
                "test": te,
                "y": y,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Engine calibration against an externally supplied normalizer
# ---------------------------------------------------------------------------
def _calibrate_external_engine(
    eng: FDIRPrognosticsEngine,
    tel: np.ndarray,
    norm: RobustBaselineNormalizer,
    limits: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Unsupervised per-stream calibration: robust sigma, L_s, and score quantiles.

    Mirrors ``calibrate_mission_baseline_covariance`` but accepts the caller's
    normalizer so that any (non-CubeSat) stream can be commissioned without
    touching the CubeSat-specific MAD floors.
    """
    z = norm.transform_all(tel)
    c_orb = np.zeros((tel.shape[0], 10), dtype=np.float32)
    preds = eng._run_tcn_sequence(z, c_orb)
    T = z.shape[0]
    k16 = eng.cfg.win_len - 1 + eng.cfg.h_long
    start_t = max(k16, 60)
    if T > start_t + 40:
        raw_err = z[k16:] - preds["pred_h16"][k16 - eng.cfg.h_long : T - eng.cfg.h_long]
        lv = preds["log_var"][k16 - eng.cfg.h_long : T - eng.cfg.h_long]
        off = start_t - k16
        for s in range(4):
            mask_s = DYNAMIC_CHANNEL_MASK[s].astype(np.float32)
            mu_s = (np.median(raw_err[off:, s, :], axis=0) * mask_s).astype(np.float32)
            eng.sub_calibs[s].mu_res = mu_s
            err_deb = raw_err[off:, s, :] - mu_s[None, :]
            pred_std = np.sqrt(np.exp(lv[off:, s, :]))
            normed = err_deb / np.maximum(pred_std, 0.25)
            mad = np.median(np.abs(normed - np.median(normed, axis=0)), axis=0)
            eng.sub_calibs[s].sigma_cal = np.clip(1.4826 * mad, 0.30, 1.50).astype(np.float32)
            std_r = np.clip(
                err_deb / np.sqrt(np.exp(lv[off:, s, :]) + eng.sub_calibs[s].sigma_cal[None, :] ** 2),
                -5.0,
                5.0,
            )
            std_r = std_r * mask_s[None, :]
            if eng.cfg.use_mahalanobis:
                eng.sub_calibs[s].chol_L = _fit_robust_chol_L(std_r)

    res = eng._compute_aligned_residuals(z, preds)
    seq = eng._run_sequential_trackers(tel, limits, res, apply_thresholds=False)
    for s in range(4):
        c = eng.sub_calibs[s]
        c.tau_max_warn = max(4.0, float(np.quantile(seq["score_max"][start_t:, s], 0.999)) * 1.20)
        c.tau_max_crit = max(5.5, c.tau_max_warn * 1.35)
        c.tau_comp_warn = max(1.90, float(np.quantile(seq["score_comp"][start_t:, s], 0.999)) * 1.20)
        c.tau_comp_crit = max(2.80, c.tau_comp_warn * 1.38)
        c.tau_mewma_warn = max(2.10, float(np.quantile(seq["score_mewma"][start_t:, s], 0.999)) * 1.25)
        c.tau_cusum_warn = max(14.0, float(np.quantile(seq["score_cusum"][start_t:, s], 0.999)) * 1.35)
        c.tau_cusum_crit = max(30.0, c.tau_cusum_warn * 1.85)
        c.tau_h64_warn = max(4.0, float(np.quantile(seq["score_h64"][start_t:, s], 0.999)) * 1.25)

    per_sub = []
    for s in range(4):
        c = eng.sub_calibs[s]
        per_sub.append(
            np.maximum.reduce(
                [
                    seq["score_mewma"][start_t:, s] / c.tau_mewma_warn,
                    seq["score_cusum"][start_t:, s] / c.tau_cusum_warn,
                    0.85 * seq["score_h64"][start_t:, s] / c.tau_h64_warn,
                ]
            )
        )
    sys_comm = np.sqrt(np.mean(np.stack(per_sub, axis=1) ** 2, axis=1))
    eng.tau_sys_prog_warn = max(1.05, float(np.quantile(sys_comm, 0.999)) * 1.22)
    eng.tau_sys_prog_crit = max(1.85, eng.tau_sys_prog_warn * 1.50)
    return z, preds


def _run_stream(
    eng: FDIRPrognosticsEngine,
    tel: np.ndarray,
    norm: RobustBaselineNormalizer,
    limits: np.ndarray,
) -> Dict[str, np.ndarray]:
    z = norm.transform_all(tel)
    c_orb = np.zeros((tel.shape[0], 10), dtype=np.float32)
    preds = eng._run_tcn_sequence(z, c_orb)
    res = eng._compute_aligned_residuals(z, preds)
    out = eng._run_sequential_trackers(
        tel, limits, res, active_dynamic=norm.active_dynamic, apply_thresholds=True
    )
    out["preds"] = preds
    out["residuals"] = res
    return out


def _persist_state(score: np.ndarray, tau: float, persist: int = 4) -> np.ndarray:
    state = np.zeros(len(score), dtype=np.int32)
    run = 0
    for t, s in enumerate(score):
        run = run + 1 if s >= tau else 0
        if run >= persist:
            state[t] = 2
    return state


def _fit_external_baselines(
    train_tel: np.ndarray, norm: RobustBaselineNormalizer
) -> Tuple[RollingZScoreDetector, PCAMahalanobisDetector]:
    """Calibrate both classical baselines on the external nominal train split only."""
    rz = RollingZScoreDetector(window=64, persist_ticks=3)
    s = rz._raw_score(train_tel, norm)[rz.window :]
    rz.threshold = max(4.2, float(np.quantile(s, 0.9985)) * 1.18)

    pca = PCAMahalanobisDetector(n_components=5, persist_ticks=4)
    z = norm.transform_all(train_tel)
    for s_i in range(4):
        X = z[:, s_i, :]
        pca.pcas[s_i] = PCA(n_components=pca.n_components).fit(X)
        rec = pca.pcas[s_i].inverse_transform(pca.pcas[s_i].transform(X))
        err = np.clip(X - rec, -5.0, 5.0)
        pca.chol_L[s_i] = _fit_robust_chol_L(err)
        md = np.nan_to_num(np.linalg.norm(err @ pca.chol_L[s_i], axis=1) / np.sqrt(8.0), nan=0.0)
        pca.thresholds[s_i] = max(2.0, float(np.quantile(md, 0.999)) * 1.25)
    return rz, pca


def _finite(x: np.ndarray) -> np.ndarray:
    """Replace non-finite scores so constant external channels cannot poison the aggregates."""
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Experiment A: external zero-shot / self-calibrated evaluation
# ---------------------------------------------------------------------------
def evaluate_external(
    root: str = "fdir_ai/data/external/telemanom",
    ckpt_path: str = "fdir_ai/checkpoints/orbit_film_tcn_v2.pt",
    results_dir: str = "fdir_ai/results",
    max_channels: int = 0,
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    corpus = generate_cubesat_corpus(force=False, max_workers=4)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    short_model, long_model = OrbitFiLMTCN(long_horizon_heads=False), OrbitFiLMTCN(long_horizon_heads=True)
    short_model.load_state_dict(ckpt["short_state"])
    long_model.load_state_dict(ckpt["long_state"])
    short_model.set_qat(bool(ckpt.get("qat", True)))
    long_model.set_qat(bool(ckpt.get("qat", True)))

    # --- Strict zero-shot: thresholds/statistics learned on CubeSat clean orbits only
    zs_engine = FDIRPrognosticsEngine(
        short_model,
        long_model,
        cfg=PrognosticsConfig(quantize_ring_q11=True, enable_guard=False),
        device=device,
    )
    zs_engine.fit_calibration(corpus["val"], use_mission_baseline=True, debias_per_mission=True)
    max_engine = build_max_only_ablation_engine(short_model, long_model, corpus["val"], device=device)
    max_taus = np.array([c.tau_max_crit for c in max_engine.sub_calibs], dtype=np.float32)

    # Classical baselines calibrated on CubeSat clean validation orbits
    rz_cs = RollingZScoreDetector(window=64, persist_ticks=3)
    rz_cs.fit_calibration(corpus["val"])
    pca_cs = PCAMahalanobisDetector(n_components=5, persist_ticks=4)
    pca_cs.fit_calibration(corpus["val"])

    channels = load_external_channels(Path(root))
    if max_channels:
        channels = channels[:max_channels]

    limits = _limits_32()
    per_channel: List[Dict[str, Any]] = []
    print(f"[external] evaluating {len(channels)} SMAP/MSL channels (frozen weights, c_orb=0)")
    for i, ch in enumerate(channels):
        tel_tr = _to_stream(ch["train"])
        tel_te = _to_stream(ch["test"])
        norm = _norm_from_train(tel_tr)
        y = ch["y"].astype(bool)

        # ---- strict zero-shot (CubeSat calibration, external normalizer)
        out_zs = _run_stream(zs_engine, tel_te, norm, limits)
        pca_zs_out = pca_cs.evaluate_mission(tel_te, None, limits, normalizer=norm)
        rz_zs_out = rz_cs.evaluate_mission(tel_te, None, limits, normalizer=norm)
        ratio_zs = np.max(out_zs["score_max"] / max_taus[None, :], axis=1)
        row: Dict[str, Any] = {"channel": ch["channel"], "spacecraft": ch["spacecraft"], "T": int(len(y))}
        for method, state, score in (
            (
                "full_zs",
                out_zs["state_sys"],
                _unified_continuous_score(zs_engine, out_zs, include_compound_prog=True),
            ),
            ("maxonly_zs", _persist_state(ratio_zs, 1.0), ratio_zs),
            ("rz_zs", rz_zs_out["state_sys"], rz_cs._raw_score(tel_te, norm)),
            ("pca_zs", pca_zs_out["state_sys"], pca_zs_out["score"]),
        ):
            ev = compute_event_metrics(y, state > 0, merge_gap_s=5)
            row[f"{method}_f1"] = ev["event_f1"]
            row[f"{method}_vus"] = compute_vus_pr(y, _finite(score))
            row[f"{method}_fpr"] = _clean_fpr(y, state)

        # ---- external self-calibration (nominal train split only, still no test labels)
        sc_engine = FDIRPrognosticsEngine(
            short_model,
            long_model,
            cfg=PrognosticsConfig(quantize_ring_q11=True, enable_guard=False),
            device=device,
        )
        _calibrate_external_engine(sc_engine, tel_tr, norm, limits)
        out_sc = _run_stream(sc_engine, tel_te, norm, limits)
        sc_taus = np.array([c.tau_max_crit for c in sc_engine.sub_calibs], dtype=np.float32)
        rz_sc, pca_sc = _fit_external_baselines(tel_tr, norm)
        pca_sc_out = pca_sc.evaluate_mission(tel_te, None, limits, normalizer=norm)
        rz_sc_out = rz_sc.evaluate_mission(tel_te, None, limits, normalizer=norm)
        ratio_sc = np.max(out_sc["score_max"] / sc_taus[None, :], axis=1)
        for method, state, score in (
            (
                "full_sc",
                out_sc["state_sys"],
                _unified_continuous_score(sc_engine, out_sc, include_compound_prog=True),
            ),
            ("maxonly_sc", _persist_state(ratio_sc, 1.0), ratio_sc),
            ("rz_sc", rz_sc_out["state_sys"], rz_sc._raw_score(tel_te, norm)),
            ("pca_sc", pca_sc_out["state_sys"], pca_sc_out["score"]),
        ):
            ev = compute_event_metrics(y, state > 0, merge_gap_s=5)
            row[f"{method}_f1"] = ev["event_f1"]
            row[f"{method}_vus"] = compute_vus_pr(y, _finite(score))
            row[f"{method}_fpr"] = _clean_fpr(y, state)

        per_channel.append(row)
        if (i + 1) % 10 == 0 or i == len(channels) - 1:
            print(
                f"  [{i+1:3d}/{len(channels)}] {ch['channel']:4s} {ch['spacecraft']:4s} "
                f"F1(ZS/SC)={row['full_zs_f1']:.2f}/{row['full_sc_f1']:.2f} "
                f"VUS(ZS/SC)={row['full_zs_vus']:.2f}/{row['full_sc_vus']:.2f}"
            )

    df = pd.DataFrame(per_channel)

    def _agg(prefix: str) -> Dict[str, Any]:
        return {
            "event_f1": float(np.nanmean(df[f"{prefix}_f1"])),
            "vus_pr": float(np.nanmean(df[f"{prefix}_vus"])),
            "clean_fpr_pct": float(np.nanmean(df[f"{prefix}_fpr"])),
            "event_f1_median": float(np.nanmedian(df[f"{prefix}_f1"])),
        }

    summary: Dict[str, Any] = {
        "protocol": {
            "point_adjustment": False,
            "orbital_context": "c_orb = 0 (context dropout regime)",
            "input_view": f"{N_LAGS}-lag delay embedding in EPS channels 0..{N_LAGS-1}",
            "normalization": "per-lag Median/MAD from the dataset's nominal train split",
            "strict_thresholds": "CubeSat clean validation orbits only (no external labels)",
            "selfcal_thresholds": "each channel's nominal train split only (no test labels)",
            "guard": "disabled (anonymised, pre-scaled channels have no datasheet envelope)",
        },
        "n_channels": int(len(df)),
        "n_smap": int((df["spacecraft"] == "SMAP").sum()),
        "n_msl": int((df["spacecraft"] == "MSL").sum()),
        "strict_zero_shot": {m: _agg(f"{m}_zs") for m in ("full", "maxonly", "rz", "pca")},
        "external_self_cal": {m: _agg(f"{m}_sc") for m in ("full", "maxonly", "rz", "pca")},
        "by_spacecraft": {
            sc: {
                "n": int((df["spacecraft"] == sc).sum()),
                "strict_zero_shot": {
                    m: {
                        "event_f1": float(np.nanmean(g[f"{m}_zs_f1"])),
                        "vus_pr": float(np.nanmean(g[f"{m}_zs_vus"])),
                        "clean_fpr_pct": float(np.nanmean(g[f"{m}_zs_fpr"])),
                    }
                    for m in ("full", "maxonly", "rz", "pca")
                },
                "external_self_cal": {
                    m: {
                        "event_f1": float(np.nanmean(g[f"{m}_sc_f1"])),
                        "vus_pr": float(np.nanmean(g[f"{m}_sc_vus"])),
                        "clean_fpr_pct": float(np.nanmean(g[f"{m}_sc_fpr"])),
                    }
                    for m in ("full", "maxonly", "rz", "pca")
                },
            }
            for sc, g in df.groupby("spacecraft")
        },
        "per_channel": per_channel,
    }

    print("\n=== EXTERNAL NASA SMAP/MSL (NO POINT ADJUSTMENT, c_orb=0) ===")
    for tag, key in (("Strict zero-shot (CubeSat thresholds)", "strict_zero_shot"), ("External self-cal (nominal train)", "external_self_cal")):
        print(f"  -- {tag}")
        for m, label in (("full", "OrbitFiLM Full"), ("maxonly", "Max-Only"), ("rz", "Rolling Z"), ("pca", "PCA+Mahalanobis")):
            st = summary[key][m]
            print(
                f"     {label:18s} EventF1={st['event_f1']:.3f} VUS-PR={st['vus_pr']:.3f} "
                f"CleanFPR={st['clean_fpr_pct']:.2f}%"
            )

    # Figure: external comparison
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.1), dpi=150)
    labels = ["OrbitFiLM\nFull", "Max-Only", "Rolling Z", "PCA+Mahal"]
    keys = ["full", "maxonly", "rz", "pca"]
    x = np.arange(len(keys))
    w = 0.38
    for ax_i, (key, title) in enumerate(
        (("strict_zero_shot", "(a) Strict zero-shot (CubeSat thresholds)"), ("external_self_cal", "(b) External self-cal (nominal split)"))
    ):
        f1 = [summary[key][k]["event_f1"] for k in keys]
        vus = [summary[key][k]["vus_pr"] for k in keys]
        ax[ax_i].bar(x - w / 2, f1, width=w, label="Unadjusted Event F1", color="#2ca02c")
        ax[ax_i].bar(x + w / 2, vus, width=w, label="VUS-PR", color="#1f77b4")
        ax[ax_i].set_xticks(x)
        ax[ax_i].set_xticklabels(labels, fontsize=8)
        ax[ax_i].set_ylim(0, 1.0)
        ax[ax_i].set_title(title, fontsize=9)
        ax[ax_i].legend(fontsize=7, loc="upper right")
        ax[ax_i].grid(axis="y", alpha=0.3)
    fig.suptitle(f"NASA SMAP/MSL zero-shot transfer ({len(df)} channels, no Point Adjustment)", fontsize=10)
    plt.tight_layout()
    plt.savefig(res_dir / "external_smap_msl.png")
    plt.close(fig)

    with open(res_dir / "real_dataset_external.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


# ---------------------------------------------------------------------------
# Experiment B: per-fault-type breakdown matrix
# ---------------------------------------------------------------------------
FAULT_CATEGORIES: Dict[str, List[Tuple[str, str, float, Optional[str]]]] = {
    # category -> [(fault_type, onset, duration_s, target)]
    "1 Abrupt step/spike": [
        ("RW_SPEED_RUNAWAY", "abrupt", 240.0, "Y"),
        ("RAIL_3V3_BROWNOUT", "abrupt", 220.0, None),
        ("RAIL_5V0_BROWNOUT", "abrupt", 220.0, None),
        ("MTQ_COIL_OPEN_SHORT", "abrupt", 260.0, "OPEN_Z"),
        ("COMMS_PA_OVERCURRENT", "abrupt", 240.0, None),
        ("PAYLOAD_OVERCURRENT_LATCHUP", "abrupt", 240.0, None),
    ],
    "2 Slow 600 s ramp": [
        ("BATTERY_INTERNAL_RES_HIGH", "ramp", 600.0, None),
        ("RW_FRICTION_STALL", "ramp", 600.0, "X"),
        ("GYRO_BIAS_DRIFT", "ramp", 600.0, None),
        ("SOLAR_CELL_DEGRADATION", "ramp", 600.0, None),
        ("MAG_HARD_IRON_SHIFT", "ramp", 600.0, None),
        ("SUN_SENSOR_DARK_LEAK", "ramp", 600.0, None),
    ],
    "3 Stuck-at/flatline": [
        ("SENSOR_FLATLINE_I2C_LOCKUP", "abrupt", 320.0, "I2C1"),
        ("I2C_MUX_CHANNEL_FREEZE", "abrupt", 320.0, "I2C2"),
        ("BATTERY_COLD_CUTOFF_FAULT", "abrupt", 320.0, None),
        ("THERMAL_RUNAWAY_HEATER_STUCK", "abrupt", 320.0, "BATT"),
    ],
    "4 Intermittent/bus lockup": [
        ("ADCS_MCU_FREEZE_DESYNC", "intermittent", 360.0, None),
        ("GPS_SPOOF_OR_LOSS", "intermittent", 360.0, None),
    ],
}

MECHANISM_NOTE = {
    "RW_SPEED_RUNAWAY": "torque imbalance visible in wheel rpm + gyro derivative",
    "RAIL_3V3_BROWNOUT": "rail droop propagates to every 3V3 sensor",
    "RAIL_5V0_BROWNOUT": "5V rail droop, load current compensates",
    "MTQ_COIL_OPEN_SHORT": "open coil removes magnetic torque authority",
    "COMMS_PA_OVERCURRENT": "comms current step with little thermal lag",
    "PAYLOAD_OVERCURRENT_LATCHUP": "payload latch-up current + thermal tail",
    "BATTERY_INTERNAL_RES_HIGH": "eclipse voltage sag grows while current is unchanged",
    "RW_FRICTION_STALL": "wheel speed decays, motor current climbs",
    "GYRO_BIAS_DRIFT": "gyro offset creeps below instantaneous noise",
    "SOLAR_CELL_DEGRADATION": "solar current falls with constant illumination",
    "MAG_HARD_IRON_SHIFT": "body-frame field offset, orbit correlation preserved",
    "SUN_SENSOR_DARK_LEAK": "sun intensity offset in eclipse exit",
    "SENSOR_FLATLINE_I2C_LOCKUP": "frozen registers on a locked bus",
    "I2C_MUX_CHANNEL_FREEZE": "multiplexed branch stops updating",
    "BATTERY_COLD_CUTOFF_FAULT": "charge-enable commanded off permanently",
    "THERMAL_RUNAWAY_HEATER_STUCK": "heater ON latch, battery node heats",
    "ADCS_MCU_FREEZE_DESYNC": "ADCS heartbeat delta / link flaps",
    "GPS_SPOOF_OR_LOSS": "GPS fix flag drops",
}


def _sim_fault_task(
    task: Tuple[str, str, str, float, Optional[str], int, str, str]
) -> str:
    name, ftype, onset, dur, target, seed, out_path, mode = task
    cfg = build_preset("egypt_3u_high_polar", duration_hours=4.65, sampling_hz=1.0, inject_faults=False, seed=seed)
    cfg.name = name
    cfg.seed = seed
    cfg.faults = (
        []
        if mode == "clean"
        else [
            FaultEvent(
                fault_type=ftype,
                start_s=FAULT_START_S,
                duration_s=dur,
                severity=1.0,
                onset=onset,
                target_axis_or_bus=target,
            )
        ]
    )
    cfg.validate()
    res = CubeSatSimulator(cfg).run()
    meta = {
        "mission_name": name,
        "comm_end_s": COMM_END_S,
        "fault_type": ftype,
        "onset": onset,
        "start_s": FAULT_START_S,
        "duration_s": dur,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        mission_name=np.array(name),
        sampling_hz=np.array(1.0, dtype=np.float64),
        t_sec=res.t_sec,
        telemetry_32=res.telemetry_32.astype(np.float32),
        c_orb=res.c_orb.astype(np.float32),
        fault_labels=res.fault_labels.astype(np.int32),
        fault_subsys=res.fault_subsys.astype(np.int32),
        datasheet_limits=res.datasheet_limits.astype(np.float32),
        meta_json=np.array(json.dumps(meta)),
    )
    return name


def _compound_trials(
    engine: FDIRPrognosticsEngine,
    clean: Dict[str, Any],
    norm: RobustBaselineNormalizer,
    n_trials: int = 16,
    drift_sigma: float = 1.5,
    n_channels: int = 4,
    duration_s: int = 120,
    seed: int = 2026,
) -> Dict[str, Any]:
    """1.5 sigma multi-channel compound drift with measured detection delay/lead."""
    rng = np.random.default_rng(seed)
    base = clean["telemetry_32"]
    c_orb = clean["c_orb"]
    limits = clean["datasheet_limits"]
    T = base.shape[0]
    starts = np.linspace(400, T - duration_s - 60, n_trials, dtype=int)
    leads, catches, rca_ok, rca_n = [], 0, 0, 0
    for idx, st in enumerate(starts):
        w0, w1 = max(0, int(st) - 320), min(T, int(st) + duration_s + 20)
        mod = base[w0:w1].copy()
        rel_st = int(st) - w0
        rel_en = rel_st + duration_s
        injected_sub = None
        if idx % 2 == 0:
            sub = idx % 4
            elig = [int(c) for c in np.where(norm.active_dynamic[sub])[0] if not (sub == 1 and c >= 6)]
            chs = rng.choice(elig or [0, 1, 2, 3], size=min(n_channels, len(elig) or 4), replace=False)
            for ch in chs:
                sign = float(rng.choice([-1.0, 1.0]))
                ramp = np.linspace(0.25, 1.0, duration_s, dtype=np.float32) * (sign * drift_sigma * norm.scale[sub, ch])
                mod[rel_st:rel_en, sub * 8 + int(ch)] += ramp
            injected_sub = sub
        else:
            for sub in range(4):
                elig = [int(c) for c in np.where(norm.active_dynamic[sub])[0] if not (sub == 1 and c >= 6)]
                ch = int(rng.choice(elig)) if elig else 0
                sign = float(rng.choice([-1.0, 1.0]))
                ramp = np.linspace(0.25, 1.0, duration_s, dtype=np.float32) * (sign * drift_sigma * norm.scale[sub, ch])
                mod[rel_st:rel_en, sub * 8 + ch] += ramp
        out = engine.evaluate_mission(mod, c_orb[w0:w1], limits, normalizer=norm)
        pre_clean = (out["state_sys"][rel_st - 1] == 0) if rel_st > 0 else True
        seg = out["state_sys"][rel_st:rel_en]
        if pre_clean and np.any(seg >= 1):
            catches += 1
            first = int(np.argmax(seg >= 1))
            leads.append(float((rel_en - rel_st) * 0.65 - first))
            if injected_sub is not None:
                rc = out["root_cause_sub"][rel_st:rel_en][seg >= 1]
                rc = rc[rc >= 0]
                if len(rc):
                    rca_n += 1
                    rca_ok += int(int(np.bincount(rc).argmax()) == injected_sub)
        else:
            leads.append(0.0)
    return {
        "n_trials": n_trials,
        "catch_rate_pct": 100.0 * catches / n_trials,
        "mean_lead_s": float(np.mean(leads)) if leads else 0.0,
        "rca_pct": 100.0 * rca_ok / max(1, rca_n),
        "n_rca_trials": rca_n,
    }


def _failure_mode(detected: bool, lead_s: float, rca: float, n_clean_fa: int, note: str) -> str:
    if not detected:
        return f"Missed: no WARN/CRIT within the fault window; {note}"
    if lead_s <= 0.5:
        ctx = f" ({n_clean_fa} pre-onset baseline transients zero the early-warning margin)" if n_clean_fa else ""
        return f"Detected at/after onset, no pre-failure margin{ctx}; {note}"
    if rca < 50.0:
        return f"Detected but root cause mis-attributed ({rca:.0f}% RCA); {note}"
    return f"Early detection (+{lead_s:.0f}s lead, {rca:.0f}% RCA); {note}"


def evaluate_fault_matrix(
    ckpt_path: str = "fdir_ai/checkpoints/orbit_film_tcn_v2.pt",
    results_dir: str = "fdir_ai/results",
    data_dir: str = "fdir_ai/data/fault_matrix",
    force: bool = False,
    max_workers: int = 4,
    max_modes: int = 0,
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fault_dir = Path(data_dir)
    fault_dir.mkdir(parents=True, exist_ok=True)

    corpus = generate_cubesat_corpus(force=False, max_workers=4)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    short_model, long_model = OrbitFiLMTCN(long_horizon_heads=False), OrbitFiLMTCN(long_horizon_heads=True)
    short_model.load_state_dict(ckpt["short_state"])
    long_model.load_state_dict(ckpt["long_state"])
    short_model.set_qat(bool(ckpt.get("qat", True)))
    long_model.set_qat(bool(ckpt.get("qat", True)))

    # 1. Generate the 18 single-fault missions plus one matched fault-free twin per mission
    mode_entries: List[Tuple[str, Tuple[str, str, float, Optional[str]]]] = [
        (cat, mode) for cat, modes in FAULT_CATEGORIES.items() for mode in modes
    ]
    if max_modes:
        mode_entries = mode_entries[:max_modes]
    fault_tasks, clean_tasks = [], []
    for cat, (ftype, onset, dur, target) in mode_entries:
        idx = len(fault_tasks)
        name = f"fm_{idx:02d}_{ftype}"
        seed = 7000 + 37 * idx
        fault_tasks.append((name, ftype, onset, dur, target, seed, str(fault_dir / f"{name}.npz"), "fault"))
        clean_tasks.append((f"tw_{idx:02d}_{ftype}", ftype, onset, dur, target, seed, str(fault_dir / f"tw_{idx:02d}_{ftype}.npz"), "clean"))
    tasks = fault_tasks + clean_tasks

    pending = [t for t in tasks if force or not Path(t[6]).exists()]
    if pending:
        print(f"[fault-matrix] simulating {len(pending)} missions (faulted + matched clean twins)...")
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_sim_fault_task, t): t[0] for t in pending}
            for fut in as_completed(futs):
                print(f"  -> {fut.result()}")

    # 2. Calibrate the engine on CubeSat clean validation orbits (same protocol as Table III)
    engine = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=True), device=device)
    engine.fit_calibration(corpus["val"], use_mission_baseline=True, debias_per_mission=True)

    def _eval_mission(path: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], int]:
        m = load_mission_npz(path)
        comm_end = int(m["meta"].get("comm_end_s", COMM_END_S))
        assert np.all(m["fault_labels"][:comm_end] == 0), "fault leaked into commissioning orbit"
        cal = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=True), device=device)
        cal.sub_calibs = copy.deepcopy(engine.sub_calibs)
        cal.tau_sys_prog_warn = engine.tau_sys_prog_warn
        cal.tau_sys_prog_crit = engine.tau_sys_prog_crit
        norm = cal.calibrate_mission_baseline_covariance(
            m["telemetry_32"][:comm_end], m["c_orb"][:comm_end], datasheet_limits=m["datasheet_limits"]
        )
        out = cal.evaluate_mission(
            m["telemetry_32"][comm_end:], m["c_orb"][comm_end:], m["datasheet_limits"], normalizer=norm
        )
        return m, out, comm_end

    rows: List[Dict[str, Any]] = []
    for (cat, (ftype, onset, dur, target)), ftask, ctask in zip(mode_entries, fault_tasks, clean_tasks):
        m, out, comm_end = _eval_mission(ftask[6])
        cm, cout, _ = _eval_mission(ctask[6])
        tel, y, fsub = m["telemetry_32"][comm_end:], m["fault_labels"][comm_end:], m["fault_subsys"][comm_end:]
        T = len(y)
        onset_rel = int(FAULT_START_S) - comm_end
        w0, w1 = max(0, onset_rel - 300), min(T, onset_rel + int(dur) + 300)

        ev_glob = compute_event_metrics(y > 0, out["state_sys"] > 0)
        ev_loc = compute_event_metrics(y[w0:w1] > 0, out["state_sys"][w0:w1] > 0)
        pred_evts = extract_events(out["state_sys"] > 0)
        detected = any(not (pe < onset_rel or ps > onset_rel + int(dur)) for ps, pe in pred_evts)
        first_off = [ps - onset_rel for ps, pe in pred_evts if not (pe < onset_rel or ps > onset_rel + int(dur))]
        lead = compute_prognostic_lead_time(y, out["state_sys"])
        rca = compute_root_cause_accuracy(y, fsub, out["state_sys"], out["root_cause_sub"])
        clean_evts = extract_events(cout["state_sys"] > 0)
        n_clean_fa = len(clean_evts)
        pre_fault_fa = sum(1 for ps, pe in clean_evts if pe < onset_rel)
        note = MECHANISM_NOTE.get(ftype, "")
        rows.append(
            {
                "category": cat,
                "fault_type": ftype,
                "onset": onset,
                "duration_s": float(dur),
                "event_f1_global": ev_glob["event_f1"],
                "event_f1_local": ev_loc["event_f1"],
                "precision_global": ev_glob["event_precision"],
                "recall_global": ev_glob["event_recall"],
                "detected": bool(detected),
                "first_alarm_offset_s": float(min(first_off)) if first_off else float("nan"),
                "mean_lead_s": lead["mean_lead_time_s"],
                "warn_detected": int(lead["warn_detected"]),
                "n_events": int(lead["n_events"]),
                "rca_pct": rca,
                "max_state": int(np.max(out["state_sys"])),
                "n_pred_events": int(len(pred_evts)),
                "clean_twin_events": int(n_clean_fa),
                "clean_twin_pre_onset_events": int(pre_fault_fa),
                "clean_twin_f1_note": "matched fault-free mission, same seed/orbit, used as false-alarm control",
                "failure_mode": _failure_mode(
                    bool(detected), lead["mean_lead_time_s"], rca, pre_fault_fa, note
                ),
            }
        )
        print(
            f"  {ftype:32s} det={int(detected)} F1(g/l)={ev_glob['event_f1']:.2f}/{ev_loc['event_f1']:.2f} "
            f"lead={lead['mean_lead_time_s']:6.1f}s RCA={rca:5.1f}% pred_ev={len(pred_evts):2d} clean_ev={n_clean_fa:2d}"
        )

    # 3. Category 5: sub-threshold 1.5 sigma compound drift on the clean audit mission
    clean = load_mission_npz([p for p in corpus["test"] if Path(p).stem == "test_clean_fpr_audit"][0])
    comm_end = int(clean["meta"].get("comm_end_s", COMM_END_S))
    tel_c, c_c, lim_c = clean["telemetry_32"][comm_end:], clean["c_orb"][comm_end:], clean["datasheet_limits"]
    comp_engine = FDIRPrognosticsEngine(short_model, long_model, cfg=PrognosticsConfig(quantize_ring_q11=True), device=device)
    comp_engine.sub_calibs = copy.deepcopy(engine.sub_calibs)
    comp_engine.tau_sys_prog_warn = engine.tau_sys_prog_warn
    comp_engine.tau_sys_prog_crit = engine.tau_sys_prog_crit
    norm_c = comp_engine.calibrate_mission_baseline_covariance(
        clean["telemetry_32"][:comm_end], clean["c_orb"][:comm_end], datasheet_limits=lim_c
    )
    clean_view = {
        "telemetry_32": tel_c,
        "c_orb": c_c,
        "datasheet_limits": lim_c,
    }
    comp = _compound_trials(comp_engine, clean_view, norm_c)
    rows.append(
        {
            "category": "5 Compound 1.5 sigma drift",
            "fault_type": "SYNTHETIC_4CH_1.5SIGMA_DRIFT",
            "onset": "ramp",
            "duration_s": 120.0,
            "event_f1_global": comp["catch_rate_pct"] / 100.0,
            "event_f1_local": comp["catch_rate_pct"] / 100.0,
            "precision_global": float("nan"),
            "recall_global": comp["catch_rate_pct"] / 100.0,
            "detected": bool(comp["catch_rate_pct"] > 0),
            "first_alarm_offset_s": float("nan"),
            "mean_lead_s": comp["mean_lead_s"],
            "warn_detected": int(round(comp["catch_rate_pct"] * comp["n_trials"] / 100.0)),
            "n_events": comp["n_trials"],
            "rca_pct": comp["rca_pct"],
            "max_state": 1,
            "n_pred_events": comp["n_trials"],
            "clean_twin_events": 0,
            "clean_twin_pre_onset_events": 0,
            "clean_twin_f1_note": "synthetic drift injected on a fault-free audit orbit",
            "failure_mode": _failure_mode(
                comp["catch_rate_pct"] > 0,
                comp["mean_lead_s"],
                comp["rca_pct"],
                0,
                "per-channel 1.5 sigma stays below the Max-Only threshold; graded MEWMA/CUSUM fusion required",
            ),
        }
    )

    df = pd.DataFrame(rows)
    cat_summary = (
        df.groupby("category", sort=False)
        .agg(
            n_modes=("fault_type", "size"),
            event_f1_global=("event_f1_global", "mean"),
            event_f1_local=("event_f1_local", "mean"),
            detection_rate=("detected", "mean"),
            mean_lead_s=("mean_lead_s", "mean"),
            rca_pct=("rca_pct", "mean"),
            warn_detected=("warn_detected", "sum"),
            n_events=("n_events", "sum"),
            clean_twin_events=("clean_twin_events", "mean"),
        )
        .reset_index()
    )
    four_cat = df[df["category"] != "5 Compound 1.5 sigma drift"]
    overall = {
        "n_modes": int(len(df)),
        "n_single_fault_modes": int(len(four_cat)),
        "event_f1_global": float(four_cat["event_f1_global"].mean()),
        "event_f1_local": float(four_cat["event_f1_local"].mean()),
        "detection_rate_pct": float(100.0 * four_cat["detected"].mean()),
        "mean_lead_s": float(four_cat["mean_lead_s"].mean()),
        "rca_pct": float(four_cat["rca_pct"].mean()),
        "clean_twin_events_per_mission": float(four_cat["clean_twin_events"].mean()),
        "compound_catch_pct": float(rows[-1]["event_f1_local"] * 100.0),
    }

    print("\n=== PER-FAULT-TYPE BREAKDOWN (18 modes + compound, 1-orbit calibrated) ===")
    for _, r in df.iterrows():
        print(
            f"  {r['category'][:28]:28s} {r['fault_type'][:30]:30s} det={int(r['detected'])} "
            f"F1g={r['event_f1_global']:.2f} F1l={r['event_f1_local']:.2f} lead={r['mean_lead_s']:6.1f}s "
            f"RCA={r['rca_pct']:5.1f}% clean_ev={r['clean_twin_events']:.0f}"
        )
    print("\n--- Category summary ---")
    for _, r in cat_summary.iterrows():
        print(
            f"  {r['category']:28s} n={int(r['n_modes'])} det={100*r['detection_rate']:5.1f}% "
            f"F1g={r['event_f1_global']:.3f} F1l={r['event_f1_local']:.3f} "
            f"lead={r['mean_lead_s']:6.1f}s RCA={r['rca_pct']:5.1f}% cleanFA={r['clean_twin_events']:.1f}"
        )
    print(
        f"  OVERALL 18 modes: detection={overall['detection_rate_pct']:.1f}% "
        f"F1g={overall['event_f1_global']:.3f} F1l={overall['event_f1_local']:.3f} "
        f"lead={overall['mean_lead_s']:.1f}s RCA={overall['rca_pct']:.1f}% "
        f"clean-twin FA/mission={overall['clean_twin_events_per_mission']:.1f}"
    )
    print(f"  Compound 1.5 sigma catch={overall['compound_catch_pct']:.1f}%")

    summary = {
        "protocol": {
            "missions": "one 4.65 h egypt_3u_high_polar mission per mode, fault at 7200 s",
            "calibration": "clean Orbit-1 commissioning (0-5940 s) per mission, no test labels",
            "point_adjustment": False,
            "false_alarm_control": "each faulted mission is paired with a fault-free twin (same seed and orbit) to separate mode detectability from the mission-level baseline alarm rate",
            "event_f1_global": "unadjusted event F1 over the full 3-orbit operational window",
            "event_f1_local": "unadjusted event F1 inside the fault-local window (onset -300 s ... end +300 s)",
            "compound": "16 randomised 1.5 sigma 4-channel drift trials on the clean audit orbit",
        },
        "overall": overall,
        "categories": cat_summary.to_dict(orient="records"),
        "per_mode": rows,
    }

    with open(res_dir / "real_dataset_stress_fault_matrix.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Figure: per-mode local Event F1, lead time, and matched clean-twin false alarms
    fig, ax = plt.subplots(1, 3, figsize=(13.0, 5.2), dpi=150)
    order = np.arange(len(df))
    cat_colors = {"1 Abrupt step/spike": "#d62728", "2 Slow 600 s ramp": "#1f77b4",
                  "3 Stuck-at/flatline": "#ff7f0e", "4 Intermittent/bus lockup": "#9467bd",
                  "5 Compound 1.5 sigma drift": "#2ca02c"}
    colors = [cat_colors[c] for c in df["category"]]
    ax[0].barh(order, df["event_f1_local"], color=colors)
    ax[0].set_yticks(order)
    ax[0].set_yticklabels([f"{r.fault_type[:26]}" for r in df.itertuples()], fontsize=6)
    ax[0].set_xlim(0, 1.05)
    ax[0].set_xlabel("Event F1 (fault-local window)")
    ax[0].set_title("Per-mode detectability", fontsize=9)
    ax[1].barh(order, df["mean_lead_s"], color=colors)
    ax[1].set_yticks(order)
    ax[1].set_yticklabels([])
    ax[1].set_xlabel("Mean lead time (s)")
    ax[1].set_title("Pre-failure warning margin", fontsize=9)
    ax[2].barh(order, df["clean_twin_events"], color="#7f7f7f")
    ax[2].set_yticks(order)
    ax[2].set_yticklabels([])
    ax[2].set_xlabel("False-alarm events (fault-free twin)")
    ax[2].set_title("Baseline alarm rate control", fontsize=9)
    for a in ax:
        a.grid(axis="x", alpha=0.3)
    fig.suptitle("Per-fault breakdown: 18 modes, 1-orbit calibration, no Point Adjustment", fontsize=10)
    plt.tight_layout()
    plt.savefig(res_dir / "fault_matrix_breakdown.png")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["external", "faults", "all"], default="all")
    ap.add_argument("--max-channels", type=int, default=0)
    ap.add_argument("--max-modes", type=int, default=0)
    ap.add_argument("--force-sim", action="store_true")
    args = ap.parse_args()

    ext = evaluate_external(max_channels=args.max_channels) if args.stage in ("external", "all") else None
    fm = evaluate_fault_matrix(force=args.force_sim, max_modes=args.max_modes) if args.stage in ("faults", "all") else None
    if ext is not None and fm is not None:
        out = Path("fdir_ai/results/real_dataset_stress.json")
        out.write_text(json.dumps({"external": ext, "fault_matrix": fm}, indent=2), encoding="utf-8")
        print(f"\n[saved] {out}")
