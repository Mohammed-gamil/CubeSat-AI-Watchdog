"""Non-ideal COTS sensor models parameterized directly from catalog datasheets."""

from __future__ import annotations

import math
from typing import Any, Dict
import numpy as np

from .dynamics import DynamicsState
from .environment import EnvState
from .faults import FaultEffects
from .power_thermal import PowerThermalState


def _quantize_3(v0: float, v1: float, v2: float, vmin: float, vmax: float, bits: int) -> np.ndarray:
    levels = float((1 << bits) - 1)
    step = (vmax - vmin) / max(levels, 1.0)
    inv_step = 1.0 / step
    c0 = vmin if v0 < vmin else (vmax if v0 > vmax else v0)
    c1 = vmin if v1 < vmin else (vmax if v1 > vmax else v1)
    c2 = vmin if v2 < vmin else (vmax if v2 > vmax else v2)
    return np.array(
        [
            round((c0 - vmin) * inv_step) * step + vmin,
            round((c1 - vmin) * inv_step) * step + vmin,
            round((c2 - vmin) * inv_step) * step + vmin,
        ],
        dtype=np.float64,
    )


def quantize_bits(val: np.ndarray | float, vmin: float, vmax: float, bits: int) -> np.ndarray | float:
    """Quantize a value or array to n-bit uniform ADC resolution inside [vmin, vmax]."""
    levels = float((1 << bits) - 1)
    step = (vmax - vmin) / max(levels, 1.0)
    if isinstance(val, (float, int, np.floating)):
        v = float(val)
        c = vmin if v < vmin else (vmax if v > vmax else v)
        return round((c - vmin) / step) * step + vmin
    clipped = np.clip(val, vmin, vmax)
    return np.round((clipped - vmin) / step) * step + vmin


class SensorSuite:
    """Encapsulates all non-ideal sensor transfer functions for a mission BOM."""

    def __init__(self, specs: Dict[str, Any], sampling_hz: float, rng: np.random.Generator, domain_randomize: bool = True):
        self.specs = specs
        self.dt = 1.0 / sampling_hz
        self.rng = rng

        imu = specs["imu"]
        mag = specs["magnetometer"]
        sun = specs["sun_sensor"]
        pwr = specs["power_sensor"]
        tmp = specs["temp_sensor"]

        tol = 1.0 if domain_randomize else 0.0

        # IMU unit tolerances
        self.gyro_bias_dps = rng.uniform(-imu.zro_init_dps, imu.zro_init_dps, 3) * tol
        self.gyro_sf = 1.0 + rng.uniform(-imu.sf_tol_frac, imu.sf_tol_frac, 3) * tol
        self.gyro_nonlin = rng.uniform(-imu.nonlin_quad_frac, imu.nonlin_quad_frac, 3) * tol

        # Magnetometer hard-iron / soft-iron
        self.mag_hard_iron = rng.uniform(-mag.hard_iron_typ_uT, mag.hard_iron_typ_uT, 3) * tol
        self.mag_soft_iron = np.eye(3) + rng.normal(0.0, mag.soft_iron_std * tol, (3, 3))
        self.mag_temp_coeff = rng.uniform(-mag.temp_drift_uT_per_C, mag.temp_drift_uT_per_C, 3) * tol

        # 6-face Sun sensor gain errors
        self.sun_gain = 1.0 + rng.uniform(-sun.gain_tol_frac, sun.gain_tol_frac, 6) * tol
        self.sun_dark_25c = sun.dark_25c_norm * rng.uniform(0.7, 1.3, 6) if domain_randomize else np.full(6, sun.dark_25c_norm)

        # Power monitor gain & offset tolerances
        self.pwr_gain = 1.0 + float(rng.uniform(-pwr.gain_err_frac, pwr.gain_err_frac)) * tol
        self.pwr_offset_mA = float(rng.uniform(-pwr.offset_mA, pwr.offset_mA)) * tol

        # 6 thermal nodes sensor offsets
        self.temp_offsets = rng.uniform(-tmp.accuracy_C, tmp.accuracy_C, 6) * 0.6 * tol

    def read_gyro_dps(self, omega_true_rad_s: np.ndarray, temp_adcs_C: float, fault: FaultEffects) -> np.ndarray:
        imu = self.specs["imu"]
        rad2deg = 57.29577951308232
        wx = float(omega_true_rad_s[0]) * rad2deg
        wy = float(omega_true_rad_s[1]) * rad2deg
        wz = float(omega_true_rad_s[2]) * rad2deg

        self.gyro_bias_dps += self.rng.normal(0.0, imu.bias_rw_dps_rtS * math.sqrt(self.dt), 3)
        thermal_drift = imu.zro_temp_drift_dps_per_C * (temp_adcs_C - 25.0)
        white_std = max(imu.rms_noise_dps, imu.noise_density_dps_rtHz * math.sqrt(1.0 / max(self.dt, 1e-3)))
        wn = self.rng.normal(0.0, white_std, 3)

        fb = fault.gyro_bias_offset_dps
        r0 = self.gyro_sf[0] * wx + self.gyro_nonlin[0] * (wx * abs(wx)) * 0.01 + self.gyro_bias_dps[0] + thermal_drift + wn[0] + fb[0]
        r1 = self.gyro_sf[1] * wy + self.gyro_nonlin[1] * (wy * abs(wy)) * 0.01 + self.gyro_bias_dps[1] + thermal_drift + wn[1] + fb[1]
        r2 = self.gyro_sf[2] * wz + self.gyro_nonlin[2] * (wz * abs(wz)) * 0.01 + self.gyro_bias_dps[2] + thermal_drift + wn[2] + fb[2]
        return _quantize_3(r0, r1, r2, -imu.gyro_fsr_dps, imu.gyro_fsr_dps, imu.adc_bits)

    def read_magnetometer_uT(
        self, env: EnvState, dyn: DynamicsState, temp_adcs_C: float, fault: FaultEffects
    ) -> np.ndarray:
        mag = self.specs["magnetometer"]
        mtq = self.specs["magnetorquers"]
        b_true_body = dyn.r_bi @ env.b_eci_uT
        mtq_c = mtq.mag_coupling_uT_per_Am2 if mtq.enabled else 0.0
        distorted = (self.mag_soft_iron @ b_true_body) + self.mag_hard_iron
        dT = temp_adcs_C - 25.0
        mn = self.rng.normal(0.0, mag.rms_noise_uT, 3)
        fsh = fault.mag_hard_iron_shift_uT
        r0 = float(distorted[0]) + fsh[0] + mtq_c * float(dyn.mtq_dipole_Am2[0]) + float(self.mag_temp_coeff[0]) * dT + float(mn[0])
        r1 = float(distorted[1]) + fsh[1] + mtq_c * float(dyn.mtq_dipole_Am2[1]) + float(self.mag_temp_coeff[1]) * dT + float(mn[1])
        r2 = float(distorted[2]) + fsh[2] + mtq_c * float(dyn.mtq_dipole_Am2[2]) + float(self.mag_temp_coeff[2]) * dT + float(mn[2])
        return _quantize_3(r0, r1, r2, -mag.range_uT, mag.range_uT, mag.adc_bits)

    def read_sun_vector_3d(self, env: EnvState, dyn: DynamicsState, temp_chassis_C: float, fault: FaultEffects) -> np.ndarray:
        sun = self.specs["sun_sensor"]
        r_bi = dyn.r_bi
        sun_b = r_bi @ env.sun_eci
        r_vec = env.r_eci_km
        inv_r = -1.0 / max(math.sqrt(float(r_vec[0]*r_vec[0] + r_vec[1]*r_vec[1] + r_vec[2]*r_vec[2])), 1e-9)
        nadir_b = r_bi @ (r_vec * inv_r)

        vis = 1.0 - env.eclipse
        alb = 0.22 * (env.q_albedo_W_m2 / 410.0)
        sx, sy, sz = float(sun_b[0]), float(sun_b[1]), float(sun_b[2])
        nx, ny, nz = float(nadir_b[0]), float(nadir_b[1]), float(nadir_b[2])
        proj_vals = (
            vis * (sx if sx > 0.0 else 0.0) + alb * (nx if nx > 0.0 else 0.0),
            vis * (-sx if sx < 0.0 else 0.0) + alb * (-nx if nx < 0.0 else 0.0),
            vis * (sy if sy > 0.0 else 0.0) + alb * (ny if ny > 0.0 else 0.0),
            vis * (-sy if sy < 0.0 else 0.0) + alb * (-ny if ny < 0.0 else 0.0),
            vis * (sz if sz > 0.0 else 0.0) + alb * (nz if nz > 0.0 else 0.0),
            vis * (-sz if sz < 0.0 else 0.0) + alb * (-nz if nz < 0.0 else 0.0),
        )

        temp_scale = 1.0 + sun.tk_isc_per_C * (temp_chassis_C - 25.0)
        dark_mult = 2.0 ** ((temp_chassis_C - 25.0) / max(sun.dark_double_dT_C, 1.0))
        noise = self.rng.normal(0.0, sun.rms_noise_norm, 6)
        use_gamma = abs(sun.gamma_nonlin - 1.0) > 1e-3
        levels = float((1 << sun.adc_bits) - 1)
        step = 1.25 / max(levels, 1.0)
        inv_step = 1.0 / step

        fq = [0.0] * 6
        for k in range(6):
            inc = proj_vals[k]
            if inc > 1.05:
                inc = 1.05
            resp = float(self.sun_gain[k]) * ((inc + 1e-6) ** sun.gamma_nonlin if use_gamma else (inc + sun.k3_nonlin * inc * inc * inc))
            val = resp * temp_scale + float(self.sun_dark_25c[k]) * dark_mult + fault.sun_dark_leak_norm + float(noise[k]) + fault.sun_bias_offset
            c = 0.0 if val < 0.0 else (1.25 if val > 1.25 else val)
            fq[k] = round(c * inv_step) * step
        return np.array([fq[0] - fq[1], fq[2] - fq[3], fq[4] - fq[5]], dtype=np.float64)

    def read_power_rails(self, pt: PowerThermalState) -> Dict[str, float]:
        pwr = self.specs["power_sensor"]
        t_eps = pt.temps_C[1]
        v_lsb = pwr.vbus_lsb_V
        def q_v(v: float) -> float:
            vn = v + float(self.rng.normal(0.0, max(v_lsb, 0.002)))
            return float(np.round(max(0.0, vn) / v_lsb) * v_lsb)

        def q_i(i_mA: float, vmin: float = -4000.0, vmax: float = 4000.0) -> float:
            drift = pwr.temp_drift_mA_per_C * (t_eps - 25.0)
            i_n = i_mA * self.pwr_gain + self.pwr_offset_mA + drift + float(self.rng.normal(0.0, pwr.rms_noise_mA))
            return float(quantize_bits(i_n, max(vmin, -pwr.i_max_mA), min(vmax, pwr.i_max_mA), pwr.adc_bits))

        return {
            "v_batt_V": q_v(pt.v_batt_V),
            "i_batt_mA": q_i(pt.i_batt_mA),
            "v_3v3_V": q_v(pt.v_3v3_V),
            "v_5v0_V": q_v(pt.v_5v0_V),
            "i_solar_mA": max(0.0, q_i(pt.i_solar_mA, 0.0, pwr.i_max_mA)),
            "v_solar_V": q_v(pt.v_solar_V),
            "i_load_total_mA": max(0.0, q_i(pt.i_load_total_mA, 0.0, pwr.i_max_mA)),
            "obc_i_mA": max(0.0, q_i(pt.i_obc_mA, 0.0, 500.0)),
            "comms_i_mA": max(0.0, q_i(pt.i_comms_mA, 0.0, 1000.0)),
            "i_rw_mA": max(0.0, q_i(pt.i_rw_mA, 0.0, 2000.0)),
            "i_payload_mA": max(0.0, q_i(pt.i_payload_mA, 0.0, 2000.0)),
        }

    def read_temps_C(self, temps_true_C: np.ndarray) -> np.ndarray:
        tmp = self.specs["temp_sensor"]
        raw = temps_true_C + self.temp_offsets + self.rng.normal(0.0, tmp.rms_noise_C, 6)
        raw = np.clip(raw, tmp.temp_min_C, tmp.temp_max_C)
        res = max(tmp.resolution_C, 1e-3)
        return np.round(raw / res) * res

    def read_rw_rpm_norm(self, rw_rpm_true: np.ndarray) -> float:
        rw = self.specs["reaction_wheels"]
        if not rw.enabled:
            return 0.0
        peak_rpm = float(np.max(np.abs(rw_rpm_true)))
        rpm_q = float(quantize_bits(peak_rpm + float(self.rng.normal(0.0, 3.0)), 0.0, rw.max_rpm * 1.2, rw.encoder_bits))
        return float(rpm_q / max(rw.max_rpm, 1.0))

    def read_gps_fix(self, env: EnvState, dyn: DynamicsState, fault: FaultEffects) -> float:
        gps = self.specs["gps"]
        if not gps.enabled or fault.gps_spoof:
            return 0.0
        ok = (env.rad_idx <= gps.max_rad_idx) and (float(np.linalg.norm(dyn.omega_b_rad_s)) <= gps.max_omega_rad_s)
        return 1.0 if ok else 0.0
