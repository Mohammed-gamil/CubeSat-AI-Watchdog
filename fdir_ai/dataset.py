"""Multi-orbit CubeSat dataset generation, Robust Baseline Normalization, and GPU window sampling."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from cubesat_sim.config import FaultEvent, MissionConfig
from cubesat_sim.presets import build_preset, get_preset_names, random_domain_mission
from cubesat_sim.simulator import CubeSatSimulator, SUBSYSTEM_CHANNELS

SUBSYSTEM_NAMES: Tuple[str, ...] = ("EPS", "ADCS", "THM", "OBC")

# True = continuous physical telemetry eligible for flatline Case-B stuck checks;
# False = discrete command/status flags or integer counters
DYNAMIC_CHANNEL_MASK = np.array(
    [
        # EPS: v_batt, i_batt, v_3v3, v_5v0, i_solar, v_solar, i_load, cmd_charge_en
        [True, True, True, True, True, True, True, False],
        # ADCS: gyro x/y/z, mag x/y/z, rw_rpm_norm, i_rw_mA
        [True, True, True, True, True, True, True, True],
        # THM: t_chassis, t_batt, t_obc, t_adcs, t_rw, t_comms, heater_on, sun_intensity
        [True, True, True, True, True, True, False, True],
        # OBC: cpu%, obc_i, hb_delta, link_ok, i_payload, comms_i, delta_i2c_err, cmd_mode
        [True, True, False, False, True, True, False, False],
    ],
    dtype=bool,
)

# Physical MAD floors prevent constant/binary channels from blowing up normalized scores
MAD_FLOORS = np.array(
    [
        [0.12, 60.0, 0.05, 0.06, 80.0, 0.35, 60.0, 0.50],   # EPS
        [0.25, 0.25, 0.25, 3.50, 3.50, 3.50, 0.08, 45.0],   # ADCS
        [1.20, 1.20, 1.20, 1.20, 1.20, 1.20, 0.50, 0.12],   # THM
        [4.00, 20.0, 0.25, 0.50, 35.0, 25.0, 0.50, 0.50],   # OBC
    ],
    dtype=np.float32,
)


@dataclass
class RobustBaselineNormalizer:
    """Frozen Robust Baseline Normalization (Median / MAD) rejecting RevIN window drift masking."""

    median: np.ndarray        # [4, 8] float32
    scale: np.ndarray         # [4, 8] float32
    active_dynamic: np.ndarray  # [4, 8] bool

    @classmethod
    def fit_from_telemetry(cls, telemetry_32: np.ndarray) -> "RobustBaselineNormalizer":
        x = telemetry_32.reshape(-1, 4, 8).astype(np.float32)
        med = np.median(x, axis=0)
        mad = np.median(np.abs(x - med[None, :, :]), axis=0)
        scale = np.maximum(1.4826 * mad, MAD_FLOORS).astype(np.float32)
        std_raw = np.std(x, axis=0)
        active = DYNAMIC_CHANNEL_MASK & (std_raw > 1e-3)
        return cls(median=med.astype(np.float32), scale=scale, active_dynamic=active)

    @classmethod
    def from_datasheet_limits(cls, limits_32: np.ndarray) -> "RobustBaselineNormalizer":
        """Pure zero-shot prior directly from BOM datasheet [min, max] when no orbit data exists."""
        lim = limits_32.reshape(4, 8, 2).astype(np.float32)
        mid = 0.5 * (lim[:, :, 0] + lim[:, :, 1])
        span = 0.25 * np.maximum(lim[:, :, 1] - lim[:, :, 0], 1e-3)
        scale = np.maximum(span, MAD_FLOORS).astype(np.float32)
        return cls(median=mid, scale=scale, active_dynamic=DYNAMIC_CHANNEL_MASK.copy())

    def transform_subsys(self, x_sub: np.ndarray, sub_idx: int) -> np.ndarray:
        """Normalize [T, 8] subsystem array with gentle clip [-15, 15]."""
        z = (x_sub.astype(np.float32) - self.median[sub_idx][None, :]) / self.scale[sub_idx][None, :]
        return np.clip(z, -15.0, 15.0)

    def transform_all(self, telemetry_32: np.ndarray) -> np.ndarray:
        x = telemetry_32.reshape(-1, 4, 8).astype(np.float32)
        z = (x - self.median[None, :, :]) / self.scale[None, :, :]
        return np.clip(z, -15.0, 15.0)


def _run_and_save_task(task: Tuple[str, Dict[str, Any], str]) -> str:
    tag, payload, out_path = task
    kind = payload["kind"]
    if kind == "preset":
        cfg = build_preset(
            payload["preset_name"],
            duration_hours=payload["duration_hours"],
            sampling_hz=1.0,
            inject_faults=payload.get("inject_faults", False),
            seed=payload["seed"],
        )
    elif kind == "random":
        cfg = random_domain_mission(
            seed=payload["seed"],
            duration_hours=payload["duration_hours"],
            sampling_hz=1.0,
            inject_faults=payload.get("inject_faults", False),
        )
    elif kind == "custom_yaml":
        cfg = MissionConfig.from_yaml(payload["yaml_path"])
        cfg.duration_hours = payload["duration_hours"]
        cfg.seed = payload["seed"]
    else:
        raise ValueError(f"Unknown mission task kind: {kind}")

    if "sim_seed" in payload:
        cfg.seed = int(payload["sim_seed"])
    if "faults_override" in payload:
        cfg.faults = [FaultEvent(**fe) for fe in payload["faults_override"]]

    cfg.validate()
    res = CubeSatSimulator(cfg).run()
    meta = {
        "mission_name": cfg.name,
        "environment_mode": cfg.environment_mode,
        "alt_km": cfg.orbit.alt_km,
        "inc_deg": cfg.orbit.inc_deg,
        "form_factor": cfg.structure.form_factor,
        "comm_end_s": int(payload.get("comm_end_s", 5940)),
        "faults": [fe.__dict__ for fe in cfg.faults],
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        mission_name=np.array(res.mission_name),
        sampling_hz=np.array(res.sampling_hz, dtype=np.float64),
        t_sec=res.t_sec,
        telemetry_32=res.telemetry_32.astype(np.float32),
        c_orb=res.c_orb.astype(np.float32),
        fault_labels=res.fault_labels.astype(np.int32),
        fault_subsys=res.fault_subsys.astype(np.int32),
        datasheet_limits=res.datasheet_limits.astype(np.float32),
        meta_json=np.array(json.dumps(meta)),
    )
    return tag


def generate_cubesat_corpus(
    out_dir: str | Path = "fdir_ai/data",
    n_train: int = 12,
    duration_h: float = 3.0,
    seed: int = 100,
    force: bool = False,
    max_workers: int = 4,
) -> Dict[str, List[Path]]:
    """Generate clean train, clean val, and diverse unseen faulted test CubeSat missions."""
    root = Path(out_dir)
    train_dir = root / "train_clean"
    val_dir = root / "val_clean"
    test_dir = root / "test"
    for d in (train_dir, val_dir, test_dir):
        d.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, Dict[str, Any], str]] = []
    presets = list(get_preset_names())

    # 1. Clean multi-orbit / multi-hardware training corpus
    train_paths: List[Path] = []
    for i in range(n_train):
        p = train_dir / f"train_{i:02d}.npz"
        train_paths.append(p)
        if p.exists() and not force:
            continue
        if i < len(presets):
            payload = {
                "kind": "preset",
                "preset_name": presets[i],
                "duration_hours": duration_h,
                "seed": seed + i * 13,
                "inject_faults": False,
            }
        else:
            payload = {
                "kind": "random",
                "duration_hours": duration_h,
                "seed": seed + 500 + i * 17,
                "inject_faults": False,
            }
        tasks.append((f"train_{i:02d}", payload, str(p)))

    # 2. Clean unseen validation missions (strictly for unsupervised calibration & val loss)
    val_specs = [
        ("val_00_random", {"kind": "random", "duration_hours": duration_h, "seed": seed + 2001, "inject_faults": False}),
        ("val_01_sso", {"kind": "preset", "preset_name": "egypt_3u_high_polar", "duration_hours": duration_h, "seed": seed + 2002, "inject_faults": False}),
        ("val_02_flatsat", {"kind": "preset", "preset_name": "egypt_2u_flatsat_cairo", "duration_hours": 1.5, "seed": seed + 2003, "inject_faults": False}),
    ]
    val_paths: List[Path] = []
    for name, payload in val_specs:
        p = val_dir / f"{name}.npz"
        val_paths.append(p)
        if not p.exists() or force:
            tasks.append((name, payload, str(p)))

    # 3. Five unseen single-spacecraft test missions: [0..comm_end_s] clean commissioning -> [comm_end_s:] operational eval
    test_specs: List[Tuple[str, Dict[str, Any]]] = [
        (
            "test_unseen_mixed_abrupt_ramp",
            {
                "kind": "random",
                "duration_hours": 4.65,
                "comm_end_s": 5940,
                "seed": seed + 9001,
                "faults_override": [
                    {"fault_type": "RAIL_3V3_BROWNOUT", "start_s": 7340.0, "duration_s": 220.0, "severity": 1.0, "onset": "abrupt"},
                    {"fault_type": "GYRO_BIAS_DRIFT", "start_s": 9140.0, "duration_s": 280.0, "severity": 1.1, "onset": "ramp"},
                    {"fault_type": "SENSOR_FLATLINE_I2C_LOCKUP", "start_s": 11340.0, "duration_s": 180.0, "severity": 1.0, "onset": "abrupt", "target_axis_or_bus": "I2C1"},
                    {"fault_type": "ADCS_MCU_FREEZE_DESYNC", "start_s": 13340.0, "duration_s": 160.0, "severity": 1.0, "onset": "abrupt"},
                    {"fault_type": "SUN_SENSOR_DARK_LEAK", "start_s": 15040.0, "duration_s": 240.0, "severity": 1.05, "onset": "ramp"},
                ],
            },
        ),
        (
            "test_slow_prognostic_ramps",
            {
                "kind": "preset",
                "preset_name": "egypt_3u_high_polar",
                "duration_hours": 4.65,
                "comm_end_s": 5940,
                "seed": seed + 9002,
                "faults_override": [
                    {"fault_type": "BATTERY_INTERNAL_RES_HIGH", "start_s": 7040.0, "duration_s": 600.0, "severity": 1.25, "onset": "ramp"},
                    {"fault_type": "RW_FRICTION_STALL", "start_s": 8840.0, "duration_s": 600.0, "severity": 1.10, "onset": "ramp", "target_axis_or_bus": "X"},
                    {"fault_type": "THERMAL_RUNAWAY_HEATER_STUCK", "start_s": 10740.0, "duration_s": 600.0, "severity": 1.0, "onset": "ramp", "target_axis_or_bus": "BATT"},
                    {"fault_type": "GYRO_BIAS_DRIFT", "start_s": 12740.0, "duration_s": 600.0, "severity": 1.20, "onset": "ramp"},
                    {"fault_type": "SOLAR_CELL_DEGRADATION", "start_s": 14540.0, "duration_s": 600.0, "severity": 1.20, "onset": "ramp"},
                ],
            },
        ),
        (
            "test_unseen_flatsat_cairo",
            {
                "kind": "preset",
                "preset_name": "egypt_2u_flatsat_cairo",
                "duration_hours": 2.5,
                "comm_end_s": 3600,
                "seed": seed + 9003,
                "faults_override": [
                    {"fault_type": "SENSOR_FLATLINE_I2C_LOCKUP", "start_s": 4600.0, "duration_s": 160.0, "severity": 1.0, "onset": "abrupt", "target_axis_or_bus": "I2C1"},
                    {"fault_type": "PAYLOAD_OVERCURRENT_LATCHUP", "start_s": 6000.0, "duration_s": 180.0, "severity": 1.0, "onset": "abrupt"},
                    {"fault_type": "RAIL_3V3_BROWNOUT", "start_s": 7500.0, "duration_s": 180.0, "severity": 1.0, "onset": "ramp"},
                ],
            },
        ),
        (
            "test_unseen_custom_yaml_bom",
            {
                "kind": "custom_yaml",
                "yaml_path": "cubesat_sim/custom_components_example.yaml",
                "duration_hours": 3.65,
                "comm_end_s": 5940,
                "seed": seed + 9004,
                "faults_override": [
                    {"fault_type": "PAYLOAD_OVERCURRENT_LATCHUP", "start_s": 7140.0, "duration_s": 180.0, "severity": 1.0, "onset": "abrupt"},
                    {"fault_type": "BATTERY_INTERNAL_RES_HIGH", "start_s": 9040.0, "duration_s": 420.0, "severity": 1.15, "onset": "ramp"},
                    {"fault_type": "RW_SPEED_RUNAWAY", "start_s": 11040.0, "duration_s": 200.0, "severity": 1.0, "onset": "abrupt", "target_axis_or_bus": "Y"},
                ],
            },
        ),
        (
            "test_clean_fpr_audit",
            {
                "kind": "random",
                "duration_hours": 4.65,
                "comm_end_s": 5940,
                "seed": seed + 9005,
                "inject_faults": False,
            },
        ),
    ]
    test_paths: List[Path] = []
    for name, payload in test_specs:
        p = test_dir / f"{name}.npz"
        test_paths.append(p)
        if not p.exists() or force:
            tasks.append((name, payload, str(p)))

    if tasks:
        print(f"[dataset] Generating {len(tasks)} CubeSat missions using up to {max_workers} workers...")
        if max_workers <= 1 or len(tasks) == 1:
            for t in tasks:
                done_tag = _run_and_save_task(t)
                print(f"  -> simulated {done_tag}")
        else:
            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                futs = {pool.submit(_run_and_save_task, t): t[0] for t in tasks}
                for fut in as_completed(futs):
                    done_tag = fut.result()
                    print(f"  -> simulated {done_tag}")

    return {"train": train_paths, "val": val_paths, "test": test_paths}


def load_mission_npz(path: str | Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=False)
    return {
        "path": str(path),
        "mission_name": str(d["mission_name"].item()),
        "t_sec": d["t_sec"],
        "telemetry_32": d["telemetry_32"].astype(np.float32),
        "c_orb": d["c_orb"].astype(np.float32),
        "fault_labels": d["fault_labels"].astype(np.int32),
        "fault_subsys": d["fault_subsys"].astype(np.int32),
        "datasheet_limits": d["datasheet_limits"].astype(np.float32),
        "meta": json.loads(str(d["meta_json"].item())) if "meta_json" in d.files else {},
    }


class OrbitWindowDataset(Dataset):
    """Windowed multi-horizon dataset with Context Dropout & Denoising Input-Perturbation."""

    def __init__(
        self,
        npz_paths: Sequence[Path],
        win_len: int = 32,
        h_short: int = 4,
        h_long: int = 16,
        h_trend: int = 64,
        stride: int = 1,
        augment: bool = True,
        context_dropout_p: float = 0.25,
        denoise_perturb_p: float = 0.20,
        seed: int = 42,
    ):
        self.win_len = win_len
        self.h_short = h_short
        self.h_long = h_long
        self.h_trend = h_trend
        self.augment = augment
        self.context_dropout_p = context_dropout_p
        self.denoise_perturb_p = denoise_perturb_p
        self.rng = np.random.default_rng(seed)

        self.z_sub: List[np.ndarray] = []    # [T, 4, 8]
        self.dy_sub: List[np.ndarray] = []   # [T, 4, 8]
        self.c_orb: List[np.ndarray] = []    # [T, 10]
        self.indices: List[Tuple[int, int, int]] = []  # (mission_idx, sub_idx, t_end)

        min_t = win_len - 1
        for m_idx, p in enumerate(npz_paths):
            m = load_mission_npz(p)
            norm = RobustBaselineNormalizer.fit_from_telemetry(m["telemetry_32"])
            z = norm.transform_all(m["telemetry_32"])  # [T, 4, 8]
            dy = np.zeros_like(z)
            dy[1:] = np.clip(z[1:] - z[:-1], -6.0, 6.0)
            self.z_sub.append(z)
            self.dy_sub.append(dy)
            self.c_orb.append(m["c_orb"])

            max_t = z.shape[0] - 1 - h_trend
            for t_end in range(min_t, max_t + 1, stride):
                for s_idx in range(4):
                    self.indices.append((m_idx, s_idx, t_end))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        m_idx, s_idx, t_end = self.indices[idx]
        z_arr = self.z_sub[m_idx]
        dy_arr = self.dy_sub[m_idx]
        c_arr = self.c_orb[m_idx]

        # [W, 8] -> [8, W]
        x_win = z_arr[t_end - self.win_len + 1 : t_end + 1, s_idx, :].T.copy()
        c_vec = c_arr[t_end].copy()

        # Denoising input perturbation (only in input window; target remains clean physics!)
        if self.augment and self.rng.random() < self.denoise_perturb_p:
            n_ch = int(self.rng.integers(1, 3))
            chs = self.rng.choice(8, size=n_ch, replace=False)
            sign = float(self.rng.choice([-1.0, 1.0]))
            mag = float(self.rng.uniform(0.5, 2.2))
            if self.rng.random() < 0.5:
                # Incipient trailing ramp in the last 10..20 steps of lookback
                k = int(self.rng.integers(8, 20))
                ramp = np.linspace(0.0, sign * mag, k, dtype=np.float32)
                x_win[chs, -k:] += ramp[None, :]
            else:
                # Localized single-sample spike inside window
                pos = int(self.rng.integers(0, self.win_len))
                x_win[chs, pos] += sign * mag

        if self.augment and self.rng.random() < self.context_dropout_p:
            c_vec[:] = 0.0

        y_h4 = z_arr[t_end + self.h_short, s_idx, :]
        dy_h4 = dy_arr[t_end + self.h_short, s_idx, :]
        y_h16 = z_arr[t_end + self.h_long, s_idx, :]
        dy_h16 = dy_arr[t_end + self.h_long, s_idx, :]
        y_h64 = z_arr[t_end + self.h_trend, s_idx, :]

        return {
            "x_win": torch.from_numpy(x_win),
            "c_orb": torch.from_numpy(c_vec),
            "y_h4": torch.from_numpy(y_h4.copy()),
            "dy_h4": torch.from_numpy(dy_h4.copy()),
            "y_h16": torch.from_numpy(y_h16.copy()),
            "dy_h16": torch.from_numpy(dy_h16.copy()),
            "y_h64": torch.from_numpy(y_h64.copy()),
        }


def load_nasa_smap_msl_if_available() -> Optional[Dict[str, Any]]:
    """Return local NASA SMAP/MSL workspace test bundle if present; otherwise skip cleanly."""
    candidate = Path("full_esa_test_set.npz")
    if candidate.exists():
        d = np.load(candidate, allow_pickle=True)
        return {file_key: d[file_key] for file_key in d.files}
    return None
