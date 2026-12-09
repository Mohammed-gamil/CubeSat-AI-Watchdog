"""Strong unsupervised baselines & OrbitFiLM-TCN Max-Only ablation for fair comparison."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

from .dataset import RobustBaselineNormalizer, load_mission_npz
from .model import OrbitFiLMTCN
from .prognostics import FDIRPrognosticsEngine, PrognosticsConfig, _fit_robust_chol_L


class RollingZScoreDetector:
    """Windowed rolling Z-score baseline (recommended strong baseline by Wu & Keogh / TSB-AD)."""

    def __init__(self, window: int = 64, persist_ticks: int = 3):
        self.window = window
        self.persist_ticks = persist_ticks
        self.threshold: float = 4.5

    def _raw_score(self, telemetry_32: np.ndarray, norm: RobustBaselineNormalizer) -> np.ndarray:
        z_all = norm.transform_all(telemetry_32).reshape(-1, 32)  # [T, 32]
        T = z_all.shape[0]
        w = self.window
        scores = np.zeros(T, dtype=np.float32)
        if T <= w:
            return scores
        csum = np.cumsum(z_all, axis=0, dtype=np.float64)
        csq = np.cumsum(z_all ** 2, axis=0, dtype=np.float64)
        mean = (csum[w:] - csum[:-w]) / float(w)
        var = np.maximum((csq[w:] - csq[:-w]) / float(w) - mean ** 2, 0.25)
        rz = np.abs(z_all[w:] - mean) / np.sqrt(var)
        scores[w:] = np.max(rz, axis=1).astype(np.float32)
        return scores

    def fit_calibration(self, clean_val_paths: Sequence[Any]) -> None:
        all_s: List[np.ndarray] = []
        for p in clean_val_paths:
            m = load_mission_npz(p) if not isinstance(p, dict) else p
            norm = RobustBaselineNormalizer.fit_from_telemetry(m["telemetry_32"])
            s = self._raw_score(m["telemetry_32"], norm)
            all_s.append(s[self.window :])
        cat = np.concatenate(all_s)
        self.threshold = max(4.2, float(np.quantile(cat, 0.9985)) * 1.18)

    def evaluate_mission(
        self,
        telemetry_32: np.ndarray,
        c_orb: Optional[np.ndarray],
        datasheet_limits: np.ndarray,
        normalizer: Optional[RobustBaselineNormalizer] = None,
    ) -> Dict[str, np.ndarray]:
        norm = normalizer or RobustBaselineNormalizer.from_datasheet_limits(datasheet_limits)
        scores = self._raw_score(telemetry_32, norm)
        state = np.zeros(len(scores), dtype=np.int32)
        run = 0
        for t in range(len(scores)):
            run = run + 1 if scores[t] >= self.threshold else 0
            if run >= self.persist_ticks:
                state[t] = 2
        return {"state_sys": state, "score": scores}


class PCAMahalanobisDetector:
    """Subsystem-wise PCA reconstruction + well-conditioned Shrinkage Mahalanobis baseline."""

    def __init__(self, n_components: int = 5, persist_ticks: int = 4):
        self.n_components = n_components
        self.persist_ticks = persist_ticks
        self.pcas: List[Optional[PCA]] = [None] * 4
        self.chol_L: List[np.ndarray] = [np.eye(8, dtype=np.float32) for _ in range(4)]
        self.thresholds: List[float] = [2.8] * 4

    def fit_calibration(self, clean_val_paths: Sequence[Any]) -> None:
        raw_by_sub: List[List[np.ndarray]] = [[] for _ in range(4)]
        for p in clean_val_paths:
            m = load_mission_npz(p) if not isinstance(p, dict) else p
            norm = RobustBaselineNormalizer.fit_from_telemetry(m["telemetry_32"])
            z_all = norm.transform_all(m["telemetry_32"])
            for s in range(4):
                raw_by_sub[s].append(z_all[:, s, :])

        for s in range(4):
            X = np.concatenate(raw_by_sub[s], axis=0)
            pca = PCA(n_components=self.n_components).fit(X)
            self.pcas[s] = pca
            rec = pca.inverse_transform(pca.transform(X))
            err = np.clip(X - rec, -5.0, 5.0)
            self.chol_L[s] = _fit_robust_chol_L(err)
            md = np.linalg.norm(err @ self.chol_L[s], axis=1) / np.sqrt(8.0)
            self.thresholds[s] = max(2.0, float(np.quantile(md, 0.999)) * 1.25)

    def evaluate_mission(
        self,
        telemetry_32: np.ndarray,
        c_orb: Optional[np.ndarray],
        datasheet_limits: np.ndarray,
        normalizer: Optional[RobustBaselineNormalizer] = None,
    ) -> Dict[str, np.ndarray]:
        norm = normalizer or RobustBaselineNormalizer.from_datasheet_limits(datasheet_limits)
        z_all = norm.transform_all(telemetry_32)
        T = z_all.shape[0]
        score_sub = np.zeros((T, 4), dtype=np.float32)
        for s in range(4):
            pca = self.pcas[s]
            X = z_all[:, s, :]
            rec = pca.inverse_transform(pca.transform(X)) if pca is not None else X
            err = np.clip(X - rec, -6.0, 6.0)
            score_sub[:, s] = (np.linalg.norm(err @ self.chol_L[s], axis=1) / np.sqrt(8.0)).astype(np.float32)

        score_ratio = np.max(score_sub / np.array(self.thresholds, dtype=np.float32)[None, :], axis=1)
        state = np.zeros(T, dtype=np.int32)
        run = 0
        for t in range(T):
            run = run + 1 if score_ratio[t] >= 1.0 else 0
            if run >= self.persist_ticks:
                state[t] = 2
        return {"state_sys": state, "score": score_ratio}


def build_max_only_ablation_engine(
    short_model: OrbitFiLMTCN,
    long_model: OrbitFiLMTCN,
    clean_val_paths: Sequence[Any],
    device: str = "cpu",
) -> FDIRPrognosticsEngine:
    """True single-tier reactive Max-Only ablation (no compound, no prognostics, no System Fusion)."""
    cfg = PrognosticsConfig(
        use_mahalanobis=False,
        enable_compound=False,
        enable_prognostics=False,
        enable_guard=True,
        enable_spectral_guard=False,
        quantize_ring_q11=True,
    )
    eng = FDIRPrognosticsEngine(short_model, long_model, cfg=cfg, device=device)
    eng.fit_calibration(clean_val_paths, use_mission_baseline=True)
    # Single-tier reactive detector: no early warning tier below CRITICAL threshold
    for cal in eng.sub_calibs:
        cal.tau_max_warn = cal.tau_max_crit
    return eng
