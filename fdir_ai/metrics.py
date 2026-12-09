"""Zero-Point-Adjustment TSB-AD / ESA-ADB evaluation metrics and Stress Tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .dataset import RobustBaselineNormalizer


def extract_events(binary: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive [start, end] index spans for contiguous positive events."""
    b = np.asarray(binary, dtype=bool)
    events: List[Tuple[int, int]] = []
    in_evt = False
    start = 0
    for i, val in enumerate(b):
        if val and not in_evt:
            in_evt = True
            start = i
        elif not val and in_evt:
            events.append((start, i - 1))
            in_evt = False
    if in_evt:
        events.append((start, len(b) - 1))
    return events


def compute_event_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray, merge_gap_s: int = 15) -> Dict[str, float]:
    """Strict unadjusted Event-wise Precision, Recall, F1 (NO Point Adjustment!)."""
    true_evts = extract_events(y_true_bin)
    # Merge brief flickering gaps <= merge_gap_s in predictions into single alarm episode (ESA-ADB protocol)
    pred_bin = np.asarray(y_pred_bin, dtype=bool).copy()
    raw_pred = extract_events(pred_bin)
    for i in range(len(raw_pred) - 1):
        if raw_pred[i + 1][0] - raw_pred[i][1] - 1 <= merge_gap_s:
            pred_bin[raw_pred[i][1] : raw_pred[i + 1][0] + 1] = True
    pred_evts = extract_events(pred_bin)

    tp_true = 0
    for ts, te in true_evts:
        if any(not (pe < ts or ps > te) for ps, pe in pred_evts):
            tp_true += 1

    tp_pred = 0
    for ps, pe in pred_evts:
        if any(not (te < ps or ts > pe) for ts, te in true_evts):
            tp_pred += 1

    recall = tp_true / max(1, len(true_evts))
    precision = tp_pred / max(1, len(pred_evts)) if len(pred_evts) > 0 else (1.0 if len(true_evts) == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

    # Also point-wise unadjusted IoU / F1 for completeness
    inter = int(np.sum(np.asarray(y_true_bin, dtype=bool) & np.asarray(y_pred_bin, dtype=bool)))
    union = int(np.sum(np.asarray(y_true_bin, dtype=bool) | np.asarray(y_pred_bin, dtype=bool)))
    return {
        "n_true_events": float(len(true_evts)),
        "n_pred_events": float(len(pred_evts)),
        "tp_events": float(tp_true),
        "fp_events": float(max(0, len(pred_evts) - tp_pred)),
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "point_iou": float(inter / max(1, union)),
    }


def compute_vus_pr(y_true_bin: np.ndarray, scores: np.ndarray, max_buffer: int = 20, n_thresh: int = 40) -> float:
    """Threshold-independent Volume Under Surface PR (TSB-AD style buffered range PR)."""
    y = np.asarray(y_true_bin, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float32)
    if np.sum(y) == 0:
        return 1.0
    s_min, s_max = float(np.percentile(s, 5)), float(np.percentile(s, 99.95))
    if s_max <= s_min:
        return 0.0
    thresholds = np.linspace(s_min, s_max, n_thresh)
    buffers = [0, max_buffer // 2, max_buffer]

    auc_prs = []
    for buf in buffers:
        if buf > 0:
            kernel = np.linspace(0.0, 1.0, 2 * buf + 1)
            kernel = 1.0 - np.abs(np.arange(-buf, buf + 1)) / float(buf + 1)
            y_soft = np.clip(np.convolve(y, kernel, mode="same"), 0.0, 1.0)
        else:
            y_soft = y
        precs, recs = [1.0], [0.0]
        denom_rec = float(np.sum(y_soft > 0.5))
        for th in thresholds[::-1]:
            pred = (s >= th).astype(np.float32)
            p_sum = float(np.sum(pred))
            if p_sum == 0.0:
                continue
            tp = float(np.sum(pred * y_soft))
            prec = tp / p_sum
            rec = float(np.sum((pred > 0.5) & (y_soft > 0.5))) / max(1.0, denom_rec)
            precs.append(prec)
            recs.append(rec)
        precs.append(float(np.mean(y_soft > 0.5)))
        recs.append(1.0)
        order = np.argsort(recs)
        auc_prs.append(float(np.trapezoid(np.array(precs)[order], np.array(recs)[order])))
    return float(np.mean(auc_prs))


def compute_clean_fpr(state_sys: np.ndarray) -> float:
    return float(100.0 * np.mean(np.asarray(state_sys) > 0))


def compute_prognostic_lead_time(
    fault_labels: np.ndarray,
    state_sys: np.ndarray,
    ramp_frac_cutoff: float = 0.65,
) -> Dict[str, Any]:
    """Measure honest seconds PRE_FAILURE_WARNING precedes critical zone (excludes pre-fault FAs)."""
    events = extract_events(fault_labels > 0)
    leads: List[float] = []
    warn_hits = 0
    for ts, te in events:
        # Cannot claim early warning if system was already falsely alarmed prior to fault onset
        if ts > 0 and state_sys[ts - 1] > 0:
            leads.append(0.0)
            continue
        dur = te - ts + 1
        crit_ref = ts + int(ramp_frac_cutoff * dur)
        seg = state_sys[ts : te + 1]
        warn_idx = np.where(seg >= 1)[0]
        crit_idx = np.where(seg == 2)[0]
        if len(warn_idx) > 0:
            warn_hits += 1
            first_warn = int(warn_idx[0])
            if len(crit_idx) > 0:
                leads.append(float(max(0, int(crit_idx[0]) - first_warn)))
            else:
                leads.append(float(max(0, (crit_ref - ts) - first_warn)))
        else:
            leads.append(0.0)
    return {
        "n_events": len(events),
        "warn_detected": warn_hits,
        "mean_lead_time_s": float(np.mean(leads)) if leads else 0.0,
        "median_lead_time_s": float(np.median(leads)) if leads else 0.0,
        "per_event_leads_s": leads,
    }


def compute_root_cause_accuracy(
    fault_labels: np.ndarray,
    fault_subsys: np.ndarray,
    state_sys: np.ndarray,
    root_cause_sub: np.ndarray,
) -> float:
    """Subsystem Top-1 Root-Cause Isolation accuracy on detected fault events."""
    events = extract_events(fault_labels > 0)
    correct = 0
    detected = 0
    for ts, te in events:
        true_sub = int(np.bincount(fault_subsys[ts : te + 1]).argmax())
        seg_state = state_sys[ts : te + 1]
        seg_rc = root_cause_sub[ts : te + 1]
        active = seg_rc[seg_state > 0]
        if len(active) > 0:
            detected += 1
            pred_sub = int(np.bincount(active).argmax())
            if pred_sub == true_sub:
                correct += 1
    return float(100.0 * correct / max(1, detected)) if detected > 0 else 0.0


def run_compound_stress_test(
    engine: Any,
    clean_mission: Dict[str, Any],
    normalizer: RobustBaselineNormalizer,
    n_trials: int = 16,
    drift_sigma: float = 1.5,
    n_channels: int = 4,
    duration_s: int = 120,
    seed: int = 2026,
) -> Dict[str, float]:
    """Sliced (24x faster) simultaneous sub-threshold drift stress test (1.5*sigma across 4 channels)."""
    rng = np.random.default_rng(seed)
    base_tel = clean_mission["telemetry_32"]
    c_orb = clean_mission["c_orb"]
    limits = clean_mission["datasheet_limits"]
    T = base_tel.shape[0]
    starts = np.linspace(400, T - duration_s - 60, n_trials, dtype=int)

    catches_full = 0
    for idx, st in enumerate(starts):
        w0 = max(0, int(st) - 320)
        w1 = min(T, int(st) + duration_s + 20)
        mod_tel = base_tel[w0:w1].copy()
        mod_c = c_orb[w0:w1]
        rel_st = int(st) - w0
        rel_en = rel_st + duration_s

        if idx % 2 == 0:
            sub = idx % 4
            eligible = [int(c) for c in np.where(normalizer.active_dynamic[sub])[0] if not (sub == 1 and c >= 6)]
            if len(eligible) < n_channels:
                eligible = list(range(6))
            chs = rng.choice(eligible, size=min(n_channels, len(eligible)), replace=False)
            for ch in chs:
                sign = float(rng.choice([-1.0, 1.0]))
                ramp = np.linspace(0.25, 1.0, duration_s, dtype=np.float32) * (sign * drift_sigma * normalizer.scale[sub, ch])
                mod_tel[rel_st:rel_en, sub * 8 + int(ch)] += ramp
        else:
            for sub in range(4):
                eligible = [int(c) for c in np.where(normalizer.active_dynamic[sub])[0] if not (sub == 1 and c >= 6)]
                ch = int(rng.choice(eligible)) if eligible else int(rng.integers(0, 6))
                sign = float(rng.choice([-1.0, 1.0]))
                ramp = np.linspace(0.25, 1.0, duration_s, dtype=np.float32) * (sign * drift_sigma * normalizer.scale[sub, ch])
                mod_tel[rel_st:rel_en, sub * 8 + ch] += ramp

        out = engine.evaluate_mission(mod_tel, mod_c, limits, normalizer=normalizer)
        clean_pre = (out["state_sys"][rel_st - 1] == 0) if rel_st > 0 else True
        if clean_pre and np.any(out["state_sys"][rel_st:rel_en] >= 1):
            catches_full += 1

    return {
        "n_trials": float(n_trials),
        "drift_sigma": float(drift_sigma),
        "catch_rate_pct": float(100.0 * catches_full / n_trials),
    }
