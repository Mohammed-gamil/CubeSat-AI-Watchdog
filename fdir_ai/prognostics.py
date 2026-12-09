"""Hybrid Variance-Adaptive Prognostics, Shrinkage Mahalanobis Fusion, and 3-Tier FDIR State Machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
import torch

from .dataset import (
    DYNAMIC_CHANNEL_MASK,
    RobustBaselineNormalizer,
    SUBSYSTEM_NAMES,
    load_mission_npz,
)
from .model import OrbitFiLMTCN


class FDIRState(IntEnum):
    NOMINAL = 0
    PRE_FAILURE_WARNING = 1
    CRITICAL_FAULT = 2


def _quantize_q11(x: np.ndarray) -> np.ndarray:
    """Emulate STM32 int16_t Q11 ring buffer storage (+-16 sigma, 2^-11 step)."""
    q = np.clip(np.round(x * 2048.0), -32767.0, 32767.0).astype(np.int16)
    return q.astype(np.float32) / 2048.0


def _quantize_logvar_u8(lv: np.ndarray) -> np.ndarray:
    """Emulate STM32 uint8_t log-variance ring buffer storage over [-2.4, +3.2]."""
    u = np.clip(np.round((lv + 2.4) * (255.0 / 5.6)), 0.0, 255.0).astype(np.uint8)
    return (u.astype(np.float32) * (5.6 / 255.0)) - 2.4


def _fit_robust_chol_L(std_r: np.ndarray) -> np.ndarray:
    """Well-conditioned Shrinkage Mahalanobis Cholesky factor (max precision gain sqrt(2)=1.41x)."""
    lw = LedoitWolf(assume_centered=True).fit(std_r)
    cov = 0.65 * lw.covariance_.astype(np.float64) + 0.35 * np.eye(8)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.50)
    inv_cov = (eigvals_inv := (eigvecs / eigvals[None, :])) @ eigvecs.T
    del eigvals_inv
    return np.linalg.cholesky(inv_cov).astype(np.float32)


def _fit_spectral_basis_8lag(z_sub: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Fit [8, 4] orthonormal top-4 PCA basis over DC-removed 8-lag windows on active continuous channels."""
    wins: List[np.ndarray] = []
    if z_sub.shape[0] >= 16:
        for c in range(8):
            if not bool(active_mask[c]):
                continue
            wv = np.lib.stride_tricks.sliding_window_view(z_sub[:, c].astype(np.float32), 8)
            vc = wv - np.mean(wv, axis=1, keepdims=True)
            wins.append(vc)
    if not wins:
        return np.eye(8, 4, dtype=np.float32)
    X = np.concatenate(wins, axis=0)
    if X.shape[0] < 8:
        return np.eye(8, 4, dtype=np.float32)
    pca = PCA(n_components=4).fit(X)
    return pca.components_.T.astype(np.float32)


def _compute_spectral_score_sub(z_sub: np.ndarray, spec_V: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Compute max-across-active-channels L2 projection residual of DC-removed 8-lag windows."""
    T = z_sub.shape[0]
    out = np.zeros(T, dtype=np.float32)
    if T < 8 or not np.any(spec_V):
        return out
    V = spec_V.astype(np.float32)
    P_proj = V @ V.T
    for c in range(8):
        if not bool(active_mask[c]):
            continue
        wv = np.lib.stride_tricks.sliding_window_view(z_sub[:, c].astype(np.float32), 8)
        vc = wv - np.mean(wv, axis=1, keepdims=True)
        res = vc - (vc @ P_proj)
        err = np.linalg.norm(res, axis=1)
        out[7:] = np.maximum(out[7:], err)
    return out


@dataclass
class SubsystemCalib:
    sigma_cal: np.ndarray       # [8] float32 empirical floor on val_clean residuals
    chol_L: np.ndarray          # [8, 8] float32 lower Cholesky factor of Sigma_shrink^{-1}
    mu_res: np.ndarray          # [8] float32 1-orbit steady-state residual bias offset
    tau_max_warn: float         # Unsupervised clean-val quantile threshold for WARNING
    tau_max_crit: float         # Unsupervised clean-val threshold for CRITICAL
    tau_comp_warn: float        # Instantaneous Shrinkage Mahalanobis WARNING threshold
    tau_comp_crit: float        # Instantaneous Shrinkage Mahalanobis CRITICAL threshold
    tau_mewma_warn: float       # Variance-normalized MEWMA-Mahalanobis WARNING threshold
    tau_cusum_warn: float       # Channel CUSUM WARNING threshold
    tau_cusum_crit: float       # Channel CUSUM CRITICAL threshold
    tau_h64_warn: float         # Decimated H=64 residual WARNING threshold
    spec_V: np.ndarray = field(default_factory=lambda: np.zeros((8, 4), dtype=np.float32))
    tau_spec_warn: float = 1e6  # DC-removed 8-lag spectral subspace WARNING threshold


@dataclass
class PrognosticsConfig:
    win_len: int = 32
    h_short: int = 4
    h_long: int = 16
    h_trend: int = 64
    h_trend_stride: int = 4
    cusum_k: float = 1.35
    cusum_decay: float = 0.93
    cusum_cap: float = 100.0
    huber_clip: float = 6.0
    mewma_lambda: float = 0.04
    cal_skip_leop_ticks: int = 600
    flatline_ticks: int = 20
    flatline_latch_ticks: int = 20
    persist_warn_ticks: int = 6
    persist_crit_ticks: int = 4
    sys_warn_persist_ticks: int = 4
    link_drop_persist: int = 5
    i2c_err_persist: int = 3
    quantize_ring_q11: bool = True
    use_mahalanobis: bool = True
    enable_compound: bool = True
    enable_prognostics: bool = True
    enable_guard: bool = True
    enable_spectral_guard: bool = True


class FDIRPrognosticsEngine:
    """Exact causally aligned TCN inference + Variance-Adaptive CUSUM/MEWMA + Mahalanobis System Fusion."""

    def __init__(
        self,
        short_model: OrbitFiLMTCN,
        long_model: OrbitFiLMTCN,
        cfg: Optional[PrognosticsConfig] = None,
        device: str = "cpu",
    ):
        self.short_model = short_model.to(device).eval()
        self.long_model = long_model.to(device).eval()
        self.cfg = cfg or PrognosticsConfig()
        self.device = device
        self.sub_calibs: List[SubsystemCalib] = self._default_zero_shot_calibs()
        self.tau_sys_prog_warn: float = 1.65
        self.tau_sys_prog_crit: float = 2.60

    @staticmethod
    def _default_zero_shot_calibs() -> List[SubsystemCalib]:
        calibs = []
        for _ in range(4):
            calibs.append(
                SubsystemCalib(
                    sigma_cal=np.full(8, 0.35, dtype=np.float32),
                    chol_L=np.eye(8, dtype=np.float32),
                    mu_res=np.zeros(8, dtype=np.float32),
                    tau_max_warn=3.8,
                    tau_max_crit=5.2,
                    tau_comp_warn=2.1,
                    tau_comp_crit=3.1,
                    tau_mewma_warn=2.2,
                    tau_cusum_warn=18.0,
                    tau_cusum_crit=36.0,
                    tau_h64_warn=4.2,
                )
            )
        return calibs

    def _run_tcn_sequence(
        self,
        z_all: np.ndarray,
        c_orb: np.ndarray,
        batch_size: int = 1024,
    ) -> Dict[str, np.ndarray]:
        """Vectorized forward pass matching strict causal runtime windows for all 4 subsystems."""
        T = z_all.shape[0]
        W = self.cfg.win_len
        n_steps = max(0, T - W + 1)

        pred_h4 = np.zeros((T, 4, 8), dtype=np.float32)
        pred_dy4 = np.zeros((T, 4, 8), dtype=np.float32)
        pred_h16 = np.zeros((T, 4, 8), dtype=np.float32)
        pred_dy16 = np.zeros((T, 4, 8), dtype=np.float32)
        pred_h64 = np.zeros((T, 4, 8), dtype=np.float32)
        log_var = np.zeros((T, 4, 8), dtype=np.float32)

        if n_steps == 0:
            return {
                "pred_h4": pred_h4,
                "pred_dy4": pred_dy4,
                "pred_h16": pred_h16,
                "pred_dy16": pred_dy16,
                "pred_h64": pred_h64,
                "log_var": log_var,
            }

        # Build sliding windows [n_steps, 4, 8, W]
        win_view = np.lib.stride_tricks.sliding_window_view(z_all, window_shape=W, axis=0)
        # sliding_window_view gives [n_steps, 4, 8, W]
        win_flat = win_view.reshape(n_steps * 4, 8, W).copy()
        c_rep = np.repeat(c_orb[W - 1 : T, :], repeats=4, axis=0)

        out_p4, out_dy4, out_p16, out_dy16, out_p64, out_lv = [], [], [], [], [], []
        with torch.no_grad():
            for start in range(0, win_flat.shape[0], batch_size):
                end = min(start + batch_size, win_flat.shape[0])
                xb = torch.from_numpy(win_flat[start:end]).to(self.device)
                cb = torch.from_numpy(c_rep[start:end]).to(self.device)

                o_short = self.short_model(xb, cb)["pred"].cpu().numpy()
                o_long = self.long_model(xb, cb)
                p16 = o_long["pred"].cpu().numpy()
                p64 = o_long["pred_h64"].cpu().numpy()
                lv = o_long["log_var"].cpu().numpy()

                out_p4.append(o_short[:, :8])
                out_dy4.append(o_short[:, 8:])
                out_p16.append(p16[:, :8])
                out_dy16.append(p16[:, 8:])
                out_p64.append(p64)
                out_lv.append(lv)

        sl = slice(W - 1, T)
        p4_arr = np.concatenate(out_p4, axis=0).reshape(n_steps, 4, 8)
        dy4_arr = np.concatenate(out_dy4, axis=0).reshape(n_steps, 4, 8)
        p16_arr = np.concatenate(out_p16, axis=0).reshape(n_steps, 4, 8)
        dy16_arr = np.concatenate(out_dy16, axis=0).reshape(n_steps, 4, 8)
        p64_arr = np.concatenate(out_p64, axis=0).reshape(n_steps, 4, 8)
        lv_arr = np.concatenate(out_lv, axis=0).reshape(n_steps, 4, 8)

        if self.cfg.quantize_ring_q11:
            p4_arr = _quantize_q11(p4_arr)
            dy4_arr = _quantize_q11(dy4_arr)
            p16_arr = _quantize_q11(p16_arr)
            dy16_arr = _quantize_q11(dy16_arr)
            p64_arr = _quantize_q11(p64_arr)
            lv_arr = _quantize_logvar_u8(lv_arr)

        pred_h4[sl] = p4_arr
        pred_dy4[sl] = dy4_arr
        pred_h16[sl] = p16_arr
        pred_dy16[sl] = dy16_arr
        pred_h64[sl] = p64_arr
        log_var[sl] = lv_arr

        return {
            "pred_h4": pred_h4,
            "pred_dy4": pred_dy4,
            "pred_h16": pred_h16,
            "pred_dy16": pred_dy16,
            "pred_h64": pred_h64,
            "log_var": log_var,
        }

    def _compute_aligned_residuals(
        self,
        z_all: np.ndarray,
        preds: Dict[str, np.ndarray],
        sigma_cal_4x8: Optional[np.ndarray] = None,
        mu_res_4x8: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Align y[t] with pred_h[t - h] causally, debias 1-orbit offsets, and mask discrete flags."""
        T = z_all.shape[0]
        W = self.cfg.win_len
        h4, h16, h64 = self.cfg.h_short, self.cfg.h_long, self.cfg.h_trend
        stride = self.cfg.h_trend_stride

        dy = np.zeros_like(z_all)
        dy[1:] = np.clip(z_all[1:] - z_all[:-1], -6.0, 6.0)

        sig_cal = sigma_cal_4x8 if sigma_cal_4x8 is not None else np.stack([c.sigma_cal for c in self.sub_calibs], axis=0)
        sig_floor = np.maximum(sig_cal, 0.28)
        mu_res = mu_res_4x8 if mu_res_4x8 is not None else np.stack([c.mu_res for c in self.sub_calibs], axis=0)
        cont_mask = DYNAMIC_CHANNEL_MASK.astype(np.float32)[None, :, :]

        r4 = np.zeros((T, 4, 8), dtype=np.float32)
        r_dy4 = np.zeros((T, 4, 8), dtype=np.float32)
        r16 = np.zeros((T, 4, 8), dtype=np.float32)
        r_dy16 = np.zeros((T, 4, 8), dtype=np.float32)
        r64 = np.zeros((T, 4, 8), dtype=np.float32)
        eff_std16 = np.ones((T, 4, 8), dtype=np.float32)

        k4 = W - 1 + h4
        if T > k4:
            denom4 = sig_floor[None, :, :]
            r4[k4:] = ((z_all[k4:] - preds["pred_h4"][k4 - h4 : T - h4] - 0.5 * mu_res[None, :, :]) / denom4) * cont_mask
            r_dy4[k4:] = ((dy[k4:] - preds["pred_dy4"][k4 - h4 : T - h4]) / (denom4 * 1.2)) * cont_mask

        k16 = W - 1 + h16
        if T > k16:
            pred_var16 = np.exp(preds["log_var"][k16 - h16 : T - h16])
            denom16 = np.sqrt(pred_var16 + sig_floor[None, :, :] ** 2)
            eff_std16[k16:] = denom16
            r16[k16:] = ((z_all[k16:] - preds["pred_h16"][k16 - h16 : T - h16] - mu_res[None, :, :]) / denom16) * cont_mask
            r_dy16[k16:] = ((dy[k16:] - preds["pred_dy16"][k16 - h16 : T - h16]) / (denom16 * 1.2)) * cont_mask

        # Decimated H=64 ring buffer lookup (matches STM32 strided buffer at stride=4s)
        k64 = W - 1 + h64
        if T > k64:
            t_idx = np.arange(k64, T)
            emit_t = ((t_idx - h64) // stride) * stride
            emit_t = np.maximum(emit_t, W - 1)
            r64[k64:] = ((z_all[t_idx] - preds["pred_h64"][emit_t] - mu_res[None, :, :]) / np.maximum(eff_std16[t_idx] * 1.35, 0.35)) * cont_mask

        return {
            "r4": r4,
            "r_dy4": r_dy4,
            "r16": r16,
            "r_dy16": r_dy16,
            "r64": r64,
            "eff_std16": eff_std16,
        }

    def fit_calibration(
        self,
        clean_val_paths: Sequence[Any],
        use_mission_baseline: bool = True,
        debias_per_mission: bool = True,
        max_sigma_q: float = 0.999,
    ) -> None:
        """Strictly unsupervised calibration on clean validation orbits (skipping LEOP transient)."""
        all_r16: List[np.ndarray] = [[] for _ in range(4)]
        raw_evals = []

        # Pass 1: gather aligned post-LEOP clean residuals
        for p in clean_val_paths:
            m = load_mission_npz(p) if not isinstance(p, dict) else p
            norm = RobustBaselineNormalizer.fit_from_telemetry(m["telemetry_32"]) if use_mission_baseline else None
            if norm is None:
                norm = RobustBaselineNormalizer.from_datasheet_limits(m["datasheet_limits"])
            z_all = norm.transform_all(m["telemetry_32"])
            preds = self._run_tcn_sequence(z_all, m["c_orb"])
            T = z_all.shape[0]
            k16 = self.cfg.win_len - 1 + self.cfg.h_long
            start_t = max(k16 + self.cfg.h_trend, self.cfg.cal_skip_leop_ticks if T > 1200 else k16 + 30)
            mu_m = np.zeros((4, 8), dtype=np.float32)
            if T > start_t + 30:
                res16 = z_all[k16:] - preds["pred_h16"][k16 - self.cfg.h_long : T - self.cfg.h_long]
                lv16 = preds["log_var"][k16 - self.cfg.h_long : T - self.cfg.h_long]
                off = start_t - k16
                if debias_per_mission:
                    mu_m = (np.median(res16[off:], axis=0) * DYNAMIC_CHANNEL_MASK.astype(np.float32)).astype(np.float32)
                for s in range(4):
                    all_r16[s].append(((res16[off:, s, :] - mu_m[s][None, :]), lv16[off:, s, :]))
            raw_evals.append((m, z_all, preds, mu_m, start_t))

        sigma_cal_mat = np.zeros((4, 8), dtype=np.float32)
        chol_list: List[np.ndarray] = []
        for s in range(4):
            err_cat = np.concatenate([pair[0] for pair in all_r16[s]], axis=0)
            lv_cat = np.concatenate([pair[1] for pair in all_r16[s]], axis=0)
            pred_std = np.sqrt(np.exp(lv_cat))
            normed = err_cat / np.maximum(pred_std, 0.25)
            mad = np.median(np.abs(normed - np.median(normed, axis=0)), axis=0)
            sigma_s = np.clip(1.4826 * mad, 0.30, 1.50).astype(np.float32)
            sigma_cal_mat[s] = sigma_s

            std_r = np.clip(err_cat / np.sqrt(np.exp(lv_cat) + sigma_s[None, :] ** 2), -5.0, 5.0)
            std_r = std_r * DYNAMIC_CHANNEL_MASK[s].astype(np.float32)[None, :]
            L_s = _fit_robust_chol_L(std_r) if self.cfg.use_mahalanobis else np.eye(8, dtype=np.float32)
            chol_list.append(L_s)

        for s in range(4):
            self.sub_calibs[s].sigma_cal = sigma_cal_mat[s]
            self.sub_calibs[s].chol_L = chol_list[s]
            self.sub_calibs[s].mu_res = np.zeros(8, dtype=np.float32)

        sub_scores: Dict[int, Dict[str, List[np.ndarray]]] = {
            s: {"max": [], "comp": [], "mewma": [], "cusum": [], "h64": [], "spec": []} for s in range(4)
        }
        if self.cfg.enable_spectral_guard:
            for s in range(4):
                z_val_cat = np.concatenate([z_all[st_t:, s, :] for _, z_all, _, _, st_t in raw_evals if z_all.shape[0] > st_t + 16], axis=0)
                mask_s = DYNAMIC_CHANNEL_MASK[s].copy()
                if s == 1:
                    mask_s[6:] = False
                self.sub_calibs[s].spec_V = _fit_spectral_basis_8lag(z_val_cat, mask_s)
        else:
            for s in range(4):
                self.sub_calibs[s].spec_V = np.zeros((8, 4), dtype=np.float32)
                self.sub_calibs[s].tau_spec_warn = 1e6

        for m, z_all, preds, mu_m, start_t in raw_evals:
            res = self._compute_aligned_residuals(z_all, preds, sigma_cal_mat, mu_res_4x8=mu_m)
            seq = self._run_sequential_trackers(m["telemetry_32"], m["datasheet_limits"], res, apply_thresholds=False, z_all=z_all)
            sl = slice(start_t, z_all.shape[0])
            for s in range(4):
                sub_scores[s]["max"].append(seq["score_max"][sl, s])
                sub_scores[s]["comp"].append(seq["score_comp"][sl, s])
                sub_scores[s]["mewma"].append(seq["score_mewma"][sl, s])
                sub_scores[s]["cusum"].append(seq["score_cusum"][sl, s])
                sub_scores[s]["h64"].append(seq["score_h64"][sl, s])
                sub_scores[s]["spec"].append(seq["score_spec"][sl, s])

        for s in range(4):
            s_max = np.concatenate(sub_scores[s]["max"])
            s_comp = np.concatenate(sub_scores[s]["comp"])
            s_mewma = np.concatenate(sub_scores[s]["mewma"])
            s_cusum = np.concatenate(sub_scores[s]["cusum"])
            s_h64 = np.concatenate(sub_scores[s]["h64"])

            self.sub_calibs[s].tau_max_warn = max(3.6, float(np.quantile(s_max, 0.9985)) * 1.15)
            self.sub_calibs[s].tau_max_crit = max(5.2, float(np.quantile(s_max, 0.9995)) * 1.30)

            self.sub_calibs[s].tau_comp_warn = max(1.85, float(np.quantile(s_comp, 0.9985)) * 1.18)
            self.sub_calibs[s].tau_comp_crit = max(2.70, float(np.quantile(s_comp, 0.9995)) * 1.35)

            self.sub_calibs[s].tau_mewma_warn = float(np.clip(np.quantile(s_mewma, 0.9985) * 1.22, 1.85, 9.50))

            qcu9985 = float(np.quantile(s_cusum, 0.9985))
            qcu9995 = float(np.quantile(s_cusum, 0.9995))
            self.sub_calibs[s].tau_cusum_warn = float(np.clip(qcu9985 * 1.28, 12.0, 0.45 * self.cfg.cusum_cap))
            self.sub_calibs[s].tau_cusum_crit = float(
                np.clip(qcu9995 * 1.85, max(28.0, self.sub_calibs[s].tau_cusum_warn * 1.75), 0.85 * self.cfg.cusum_cap)
            )

            self.sub_calibs[s].tau_h64_warn = max(3.8, float(np.quantile(s_h64, 0.9985)) * 1.20)
            if self.cfg.enable_spectral_guard and len(sub_scores[s]["spec"]) > 0:
                s_spec = np.concatenate(sub_scores[s]["spec"])
                self.sub_calibs[s].tau_spec_warn = max(1.8, float(np.quantile(s_spec, 0.999)) * 1.30)

        # Recompute normalized system prognostic distribution AFTER updating per-subsystem tau values
        sys_prog_list: List[np.ndarray] = []
        n_vals = len(sub_scores[0]["mewma"])
        for v_idx in range(n_vals):
            per_sub = []
            for s in range(4):
                cal_s = self.sub_calibs[s]
                sp = np.maximum.reduce(
                    [
                        sub_scores[s]["mewma"][v_idx] / cal_s.tau_mewma_warn,
                        sub_scores[s]["cusum"][v_idx] / cal_s.tau_cusum_warn,
                        0.85 * sub_scores[s]["h64"][v_idx] / cal_s.tau_h64_warn,
                    ]
                )
                per_sub.append(sp)
            sys_arr = np.sqrt(np.mean(np.stack(per_sub, axis=1) ** 2, axis=1))
            sys_prog_list.append(sys_arr)

        sys_cat = np.concatenate(sys_prog_list)
        self.tau_sys_prog_warn = float(np.clip(np.quantile(sys_cat, 0.999) * 1.18, 0.95, 1.45))
        self.tau_sys_prog_crit = max(1.85, float(np.quantile(sys_cat, 0.9995)) * 1.40)

    def calibrate_mission_baseline_covariance(
        self,
        clean_orbit_telemetry_32: np.ndarray,
        c_orb: np.ndarray,
        datasheet_limits: Optional[np.ndarray] = None,
    ) -> RobustBaselineNormalizer:
        """1-Orbit Nominal Calibration on a new satellite: fit norm, mu_res, sigma_cal blend, L_s, and clean floors."""
        norm = RobustBaselineNormalizer.fit_from_telemetry(clean_orbit_telemetry_32)
        z_all = norm.transform_all(clean_orbit_telemetry_32)
        preds = self._run_tcn_sequence(z_all, c_orb)
        T = z_all.shape[0]
        k16 = self.cfg.win_len - 1 + self.cfg.h_long
        start_t = max(k16, self.cfg.cal_skip_leop_ticks if T > 1200 else k16)
        if T > start_t + 60:
            raw_err = z_all[k16:] - preds["pred_h16"][k16 - self.cfg.h_long : T - self.cfg.h_long]
            lv = preds["log_var"][k16 - self.cfg.h_long : T - self.cfg.h_long]
            off = start_t - k16
            for s in range(4):
                mu_s = (np.median(raw_err[off:, s, :], axis=0) * DYNAMIC_CHANNEL_MASK[s].astype(np.float32)).astype(np.float32)
                self.sub_calibs[s].mu_res = mu_s

                err_deb = raw_err[off:, s, :] - mu_s[None, :]
                pred_std = np.sqrt(np.exp(lv[off:, s, :]))
                normed = err_deb / np.maximum(pred_std, 0.25)
                mad = np.median(np.abs(normed - np.median(normed, axis=0)), axis=0)
                sigma_m = np.clip(1.4826 * mad, 0.30, 1.50).astype(np.float32)
                self.sub_calibs[s].sigma_cal = (0.5 * self.sub_calibs[s].sigma_cal + 0.5 * sigma_m).astype(np.float32)

                std_r = np.clip(err_deb / np.sqrt(np.exp(lv[off:, s, :]) + self.sub_calibs[s].sigma_cal[None, :] ** 2), -5.0, 5.0)
                std_r = std_r * DYNAMIC_CHANNEL_MASK[s].astype(np.float32)[None, :]
                if self.cfg.use_mahalanobis:
                    self.sub_calibs[s].chol_L = _fit_robust_chol_L(std_r)
                if self.cfg.enable_spectral_guard:
                    mask_s = norm.active_dynamic[s].copy()
                    if s == 1:
                        mask_s[6:] = False
                    self.sub_calibs[s].spec_V = _fit_spectral_basis_8lag(z_all[start_t:, s, :], mask_s)

            # Unsupervised clean-orbit threshold adaptation (zero test leakage)
            lim_dummy = (
                datasheet_limits
                if datasheet_limits is not None
                else np.tile(np.array([[-1e6, 1e6]], dtype=np.float32), (32, 1))
            )
            res = self._compute_aligned_residuals(z_all, preds)
            seq = self._run_sequential_trackers(
                clean_orbit_telemetry_32, lim_dummy, res, active_dynamic=norm.active_dynamic, apply_thresholds=False, z_all=z_all
            )
            for s in range(4):
                c = self.sub_calibs[s]
                c.tau_max_warn = max(4.0, float(np.quantile(seq["score_max"][start_t:, s], 0.999)) * 1.20)
                c.tau_max_crit = max(5.5, c.tau_max_warn * 1.35)
                c.tau_comp_warn = max(1.90, float(np.quantile(seq["score_comp"][start_t:, s], 0.999)) * 1.20)
                c.tau_comp_crit = max(2.80, c.tau_comp_warn * 1.38)
                c.tau_mewma_warn = max(2.10, float(np.quantile(seq["score_mewma"][start_t:, s], 0.999)) * 1.25)
                c.tau_cusum_warn = max(14.0, float(np.quantile(seq["score_cusum"][start_t:, s], 0.999)) * 1.35)
                c.tau_cusum_crit = max(30.0, c.tau_cusum_warn * 1.85)
                c.tau_h64_warn = max(4.0, float(np.quantile(seq["score_h64"][start_t:, s], 0.999)) * 1.25)
                if self.cfg.enable_spectral_guard:
                    c.tau_spec_warn = max(1.8, float(np.quantile(seq["score_spec"][start_t:, s], 0.999)) * 1.30)

            per_sub = []
            for s in range(4):
                c = self.sub_calibs[s]
                sp = np.maximum.reduce(
                    [
                        seq["score_mewma"][start_t:, s] / c.tau_mewma_warn,
                        seq["score_cusum"][start_t:, s] / c.tau_cusum_warn,
                        0.85 * seq["score_h64"][start_t:, s] / c.tau_h64_warn,
                    ]
                )
                per_sub.append(sp)
            sys_comm = np.sqrt(np.mean(np.stack(per_sub, axis=1) ** 2, axis=1))
            self.tau_sys_prog_warn = max(1.05, float(np.quantile(sys_comm, 0.999)) * 1.22)
            self.tau_sys_prog_crit = max(1.85, self.tau_sys_prog_warn * 1.50)
        return norm

    def _run_sequential_trackers(
        self,
        raw_telemetry_32: np.ndarray,
        limits_32: np.ndarray,
        res: Dict[str, np.ndarray],
        active_dynamic: Optional[np.ndarray] = None,
        apply_thresholds: bool = True,
        z_all: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Exact tick-by-tick causal CUSUM, MEWMA, Mahalanobis, System Fusion, and Guard."""
        T = raw_telemetry_32.shape[0]
        raw_sub = raw_telemetry_32.reshape(T, 4, 8).astype(np.float32)
        lim = limits_32.reshape(4, 8, 2).astype(np.float32)
        dyn_mask = active_dynamic if active_dynamic is not None else DYNAMIC_CHANNEL_MASK

        score_max = np.zeros((T, 4), dtype=np.float32)
        score_comp = np.zeros((T, 4), dtype=np.float32)
        score_mewma = np.zeros((T, 4), dtype=np.float32)
        score_cusum = np.zeros((T, 4), dtype=np.float32)
        score_h64 = np.zeros((T, 4), dtype=np.float32)
        score_prog = np.zeros((T, 4), dtype=np.float32)
        score_spec = np.zeros((T, 4), dtype=np.float32)
        score_sys_prog = np.zeros(T, dtype=np.float32)

        if self.cfg.enable_spectral_guard and z_all is not None:
            for s in range(4):
                mask_s = dyn_mask[s].copy()
                if s == 1:
                    mask_s[6:] = False
                score_spec[:, s] = _compute_spectral_score_sub(z_all[:, s, :], self.sub_calibs[s].spec_V, mask_s)

        state_sub = np.zeros((T, 4), dtype=np.int32)
        state_sys = np.zeros(T, dtype=np.int32)
        guard_flags = np.zeros((T, 4), dtype=np.int32)
        root_cause_sub = np.full(T, -1, dtype=np.int32)
        root_cause_ch = np.full(T, -1, dtype=np.int32)

        # Sequential accumulators
        cusum_p = np.zeros((4, 8), dtype=np.float32)
        cusum_m = np.zeros((4, 8), dtype=np.float32)
        mewma_z = np.zeros((4, 8), dtype=np.float32)
        mewma_scale = math.sqrt(self.cfg.mewma_lambda / (2.0 - self.cfg.mewma_lambda))

        freeze_run = np.zeros((4, 8), dtype=np.int32)
        prev_raw = raw_sub[0].copy()
        flatline_latch = np.zeros(4, dtype=np.int32)
        warn_persist = np.zeros(4, dtype=np.int32)
        crit_persist = np.zeros(4, dtype=np.int32)
        first_onset_t = np.full(4, -1, dtype=np.int32)
        link_drop_run = 0
        i2c_err_run = 0
        sys_warn_persist = 0

        r4, r_dy4, r16, r_dy16, r64 = res["r4"], res["r_dy4"], res["r16"], res["r_dy16"], res["r64"]
        k16 = self.cfg.win_len - 1 + self.cfg.h_long
        lam = self.cfg.mewma_lambda
        inv_sqrt8 = 1.0 / math.sqrt(8.0)

        for t in range(T):
            sub_prog_norm = np.zeros(4, dtype=np.float32)
            max_energy_sub = np.zeros(4, dtype=np.float32)
            max_energy_ch = np.zeros(4, dtype=np.int32)

            for s in range(4):
                cal = self.sub_calibs[s]

                # 1. Surgical Deterministic Guard (Case A envelope + Case B flatline + link/bus watchdog)
                g_flag = 0
                if self.cfg.enable_guard and t > 0:
                    cur = raw_sub[t, s]
                    # Case A: NaN/Inf or serious hard envelope overshoot
                    margin = 0.05 * np.maximum(lim[s, :, 1] - lim[s, :, 0], 0.5)
                    out_bounds = np.any(~np.isfinite(cur)) or np.any(cur < (lim[s, :, 0] - margin)) or np.any(cur > (lim[s, :, 1] + margin))
                    if out_bounds:
                        g_flag |= 1

                    # Case B: Stuck sensor flatline strictly on active continuous channels
                    same = (np.abs(cur - prev_raw[s]) < 1e-6) & dyn_mask[s]
                    freeze_run[s] = np.where(same, freeze_run[s] + 1, 0)
                    # Note: skip ADCS magnetometer/gyro exact zero only if all axes active; rw_rpm_norm may naturally stay 0 in coasting
                    if s == 1:
                        # Exclude rw_rpm_norm (ch 6) and i_rw_mA (ch 7) from flatline lockup if wheel is coasting at 0
                        freeze_run[s, 6:] = 0
                    if np.any(freeze_run[s] >= self.cfg.flatline_ticks):
                        flatline_latch[s] = self.cfg.flatline_latch_ticks
                    if flatline_latch[s] > 0:
                        g_flag |= 2
                        flatline_latch[s] -= 1

                    # Bus / ADCS MCU Watchdog with persistence (ignore single-tick nominal UART drops)
                    if s == 3:
                        link_drop_run = link_drop_run + 1 if (cur[3] < 0.5) else 0
                        i2c_err_run = i2c_err_run + 1 if (cur[6] >= 1.5) else 0
                        if (link_drop_run >= self.cfg.link_drop_persist) or (i2c_err_run >= self.cfg.i2c_err_persist):
                            g_flag |= 4
                    prev_raw[s] = cur
                guard_flags[t, s] = g_flag

                # 2. Instantaneous max score (H=4 and H=16 values & derivatives)
                e_vec = np.maximum.reduce(
                    [np.abs(r4[t, s]), np.abs(r_dy4[t, s]), np.abs(r16[t, s]), np.abs(r_dy16[t, s])]
                )
                s_max = float(np.max(e_vec))
                score_max[t, s] = s_max

                # 3. Robust Shrinkage Mahalanobis (or L2 RMS when chol_L == I) on Huber-clipped r16
                r_clip = np.clip(r16[t, s], -self.cfg.huber_clip, self.cfg.huber_clip)
                L_s = cal.chol_L if self.cfg.use_mahalanobis else np.eye(8, dtype=np.float32)
                w_r = r_clip @ L_s
                s_comp = float(np.linalg.norm(w_r) * inv_sqrt8)
                score_comp[t, s] = s_comp

                # 4. Prognostics: Leaky Signed CUSUM + Variance-Normalized MEWMA-Mahalanobis + H=64
                if t >= k16:
                    inc_p = r_clip - self.cfg.cusum_k
                    inc_m = -r_clip - self.cfg.cusum_k
                    cusum_p[s] = np.where(
                        inc_p > 0.0,
                        np.minimum(self.cfg.cusum_cap, cusum_p[s] + inc_p),
                        np.maximum(0.0, cusum_p[s] * self.cfg.cusum_decay + inc_p),
                    )
                    cusum_m[s] = np.where(
                        inc_m > 0.0,
                        np.minimum(self.cfg.cusum_cap, cusum_m[s] + inc_m),
                        np.maximum(0.0, cusum_m[s] * self.cfg.cusum_decay + inc_m),
                    )
                    mewma_z[s] = (1.0 - lam) * mewma_z[s] + lam * r_clip

                cusum_max_c = np.maximum(cusum_p[s], cusum_m[s])
                s_cusum = float(np.max(cusum_max_c))
                mewma_std = mewma_z[s] / mewma_scale
                w_mewma = mewma_std @ L_s
                s_mewma = float(np.linalg.norm(w_mewma) * inv_sqrt8)
                s_h64 = float(np.max(np.abs(r64[t, s])))

                score_cusum[t, s] = s_cusum
                score_mewma[t, s] = s_mewma
                score_h64[t, s] = s_h64

                # Normalized composite prognostic ratio (~1.0 at warning threshold)
                norm_mewma = s_mewma / cal.tau_mewma_warn
                norm_cusum = s_cusum / cal.tau_cusum_warn
                norm_h64 = s_h64 / cal.tau_h64_warn
                s_prog = max(norm_mewma, norm_cusum, 0.85 * norm_h64)
                score_prog[t, s] = s_prog
                sub_prog_norm[s] = s_prog

                # Track dominant channel contribution (whitened + CUSUM combined)
                ch_contrib = np.abs(w_mewma) + 0.5 * (cusum_max_c / cal.tau_cusum_warn) + 0.5 * e_vec
                max_energy_ch[s] = int(np.argmax(ch_contrib))
                max_energy_sub[s] = float(max(s_prog, s_max / cal.tau_max_warn, s_comp / cal.tau_comp_warn))

                if apply_thresholds:
                    s_spec = float(score_spec[t, s])
                    is_crit_raw = (
                        (g_flag != 0)
                        or (s_max >= cal.tau_max_crit)
                        or (self.cfg.enable_compound and s_comp >= cal.tau_comp_crit)
                        or (self.cfg.enable_prognostics and s_cusum >= cal.tau_cusum_crit)
                    )
                    is_warn_raw = (
                        (s_max >= cal.tau_max_warn)
                        or (self.cfg.enable_compound and s_comp >= cal.tau_comp_warn)
                        or (self.cfg.enable_spectral_guard and s_spec >= cal.tau_spec_warn)
                        or (
                            self.cfg.enable_prognostics
                            and ((s_mewma >= cal.tau_mewma_warn) or (s_cusum >= cal.tau_cusum_warn) or (s_h64 >= cal.tau_h64_warn))
                        )
                    )

                    crit_cap = self.cfg.persist_crit_ticks + 2
                    warn_cap = self.cfg.persist_warn_ticks + 2
                    crit_persist[s] = min(crit_cap, crit_persist[s] + 1) if is_crit_raw else max(0, crit_persist[s] - 1)
                    warn_persist[s] = min(warn_cap, warn_persist[s] + 1) if (is_warn_raw or is_crit_raw) else max(0, warn_persist[s] - 1)

                    if g_flag != 0 or crit_persist[s] >= self.cfg.persist_crit_ticks:
                        state_sub[t, s] = int(FDIRState.CRITICAL_FAULT)
                    elif warn_persist[s] >= self.cfg.persist_warn_ticks:
                        state_sub[t, s] = int(FDIRState.PRE_FAILURE_WARNING)
                    else:
                        state_sub[t, s] = int(FDIRState.NOMINAL)

                    if max_energy_sub[s] >= 0.75 and first_onset_t[s] < 0:
                        first_onset_t[s] = t
                    elif max_energy_sub[s] < 0.45 and state_sub[t, s] == 0:
                        first_onset_t[s] = -1

            # 5. Cross-Subsystem chi^2_32 Fusion
            s_sys_prog = float(np.sqrt(np.mean(sub_prog_norm ** 2)))
            score_sys_prog[t] = s_sys_prog

            if apply_thresholds:
                sys_state = int(np.max(state_sub[t]))
                if self.cfg.enable_prognostics:
                    sys_cap = self.cfg.sys_warn_persist_ticks + 2
                    sys_warn_persist = min(sys_cap, sys_warn_persist + 1) if (s_sys_prog >= self.tau_sys_prog_warn) else max(0, sys_warn_persist - 1)
                    if sys_state < int(FDIRState.CRITICAL_FAULT) and s_sys_prog >= self.tau_sys_prog_crit:
                        sys_state = int(FDIRState.CRITICAL_FAULT)
                    elif sys_state == int(FDIRState.NOMINAL) and sys_warn_persist >= self.cfg.sys_warn_persist_ticks:
                        # System-level normalized chi^2_32 fusion catches simultaneous multi-subsystem drift
                        sys_state = int(FDIRState.PRE_FAILURE_WARNING)
                state_sys[t] = sys_state

                if sys_state > 0:
                    # Root-cause isolation: prioritize first-onset subsystem weighted by severity
                    best_score = -1.0
                    best_sub = int(np.argmax(max_energy_sub))
                    for s in range(4):
                        early_bonus = 1.25 if (first_onset_t[s] >= 0 and (t - first_onset_t[s]) >= 5) else 1.0
                        cand = max_energy_sub[s] * early_bonus
                        if state_sub[t, s] == sys_state:
                            cand *= 1.3
                        if cand > best_score:
                            best_score = cand
                            best_sub = s
                    root_cause_sub[t] = best_sub
                    root_cause_ch[t] = max_energy_ch[best_sub]

        return {
            "state_sys": state_sys,
            "state_sub": state_sub,
            "score_max": score_max,
            "score_comp": score_comp,
            "score_mewma": score_mewma,
            "score_cusum": score_cusum,
            "score_h64": score_h64,
            "score_prog": score_prog,
            "score_spec": score_spec,
            "score_sys_prog": score_sys_prog,
            "guard_flags": guard_flags,
            "root_cause_sub": root_cause_sub,
            "root_cause_ch": root_cause_ch,
        }

    def evaluate_mission(
        self,
        telemetry_32: np.ndarray,
        c_orb: np.ndarray,
        datasheet_limits: np.ndarray,
        normalizer: Optional[RobustBaselineNormalizer] = None,
    ) -> Dict[str, np.ndarray]:
        """Run end-to-end causal FDIR & Prognostics on a telemetry stream."""
        norm = normalizer or RobustBaselineNormalizer.from_datasheet_limits(datasheet_limits)
        z_all = norm.transform_all(telemetry_32)
        preds = self._run_tcn_sequence(z_all, c_orb)
        res = self._compute_aligned_residuals(z_all, preds)
        out = self._run_sequential_trackers(
            telemetry_32,
            datasheet_limits,
            res,
            active_dynamic=norm.active_dynamic,
            apply_thresholds=True,
            z_all=z_all,
        )
        out["preds"] = preds
        out["residuals"] = res
        return out
