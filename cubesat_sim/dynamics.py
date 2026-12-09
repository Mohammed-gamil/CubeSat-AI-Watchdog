"""Rigid-body RK4 attitude dynamics, orbital disturbance torques, and ADCS control."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .catalog import MagnetorquerSpec, ReactionWheelSpec
from .config import StructureConfig
from .environment import MU_EARTH_KM3_S2, EnvState
from .faults import FaultEffects


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast exact 3D cross product avoiding np.cross axis-normalization overhead."""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=np.float64,
    )


def _norm3(a: np.ndarray) -> float:
    return math.sqrt(float(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]))


def _norm4(q: np.ndarray) -> float:
    return math.sqrt(float(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for scalar-last quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Direction Cosine Matrix R_bi (ECI -> Body) from scalar-last q_bi."""
    x, y, z, w = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w),       2.0 * (x * z - y * w)],
            [2.0 * (x * y - z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
            [2.0 * (x * z + y * w),       2.0 * (y * z - x * w),       1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _align_two_vectors_quat(target_eci: np.ndarray, body_axis: np.ndarray) -> np.ndarray:
    """Minimal rotation quaternion q_ib (Body -> ECI) such that R_bi(q) @ target_eci == body_axis."""
    v1 = target_eci / max(_norm3(target_eci), 1e-12)
    v2 = body_axis / max(_norm3(body_axis), 1e-12)
    c = float(v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2])
    if c > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if c < -0.999999:
        ortho = _cross3(v1, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        if _norm3(ortho) < 1e-4:
            ortho = _cross3(v1, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        ortho /= max(_norm3(ortho), 1e-12)
        return np.array([ortho[0], ortho[1], ortho[2], 0.0], dtype=np.float64)
    axis = _cross3(v2, v1)
    s = math.sqrt((1.0 + c) * 2.0)
    q = np.array([axis[0] / s, axis[1] / s, axis[2] / s, s * 0.5], dtype=np.float64)
    return q / max(_norm4(q), 1e-12)


@dataclass
class DynamicsState:
    mode: int  # 0=SAFE_DETUMBLE, 1=SUN_POINT, 2=NADIR_COMMS, 3=ECLIPSE_LOW_POWER
    q_bi: np.ndarray
    r_bi: np.ndarray
    omega_b_rad_s: np.ndarray
    rw_rpm: np.ndarray
    rw_torque_Nm: np.ndarray
    mtq_dipole_Am2: np.ndarray
    tau_dist_Nm: np.ndarray
    pointing_error_deg: float = 0.0


class AttitudeDynamics:
    """RK4 rigid-body spacecraft + reaction wheel + magnetorquer dynamics."""

    def __init__(
        self,
        structure_cfg: StructureConfig,
        rw_spec: ReactionWheelSpec,
        mtq_spec: MagnetorquerSpec,
        rng: np.random.Generator,
        domain_randomize: bool = True,
        initial_tipoff_dps: float = 0.5,
    ):
        st = structure_cfg.resolved()
        self.inertia_diag = np.array(st["inertia_diag_kgm2"], dtype=np.float64)
        self.I_sat = np.diag(self.inertia_diag)
        self.I_sat_inv = np.diag(1.0 / self.inertia_diag)
        self.cp_cm = np.array(st["cp_cm_offset_m"], dtype=np.float64)
        self.mean_area = float(np.mean(st["face_areas_m2"]))

        if domain_randomize:
            self.res_dipole = np.array(st["residual_dipole_Am2"], dtype=np.float64) * rng.uniform(0.7, 1.3, 3)
            self.rw_friction_base = rng.uniform(0.85, 1.15, 3)
        else:
            self.res_dipole = np.array(st["residual_dipole_Am2"], dtype=np.float64)
            self.rw_friction_base = np.ones(3, dtype=np.float64)

        self.rw_spec = rw_spec
        self.mtq_spec = mtq_spec

        # Initial attitude & launch tip-off rate
        q0 = rng.normal(0.0, 1.0, 4)
        self.q_bi = q0 / np.linalg.norm(q0)
        if abs(initial_tipoff_dps) > 1e-6:
            w_dir = rng.normal(0.0, 1.0, 3)
            w_dir /= max(_norm3(w_dir), 1e-12)
            self.omega_b = w_dir * math.radians(abs(initial_tipoff_dps)) * float(rng.uniform(0.75, 1.25))
        else:
            self.omega_b = np.zeros(3, dtype=np.float64)
        self.rw_omega = rng.uniform(-80.0, 80.0, 3) if rw_spec.enabled else np.zeros(3, dtype=np.float64)

        # Gains tuned cleanly to inertia
        wn = 0.25
        zeta = 0.85
        self.kp = self.inertia_diag * (wn ** 2)
        self.kd = self.inertia_diag * (2.0 * zeta * wn)

    def _select_mode(self, env: EnvState) -> int:
        omega_norm = _norm3(self.omega_b)
        if env.rad_idx > 0.90 or omega_norm > 0.12:
            return 0  # SAFE / DETUMBLE
        if env.gs_in_view and env.eclipse < 0.8:
            return 2  # NADIR_IMAGING / COMMS
        if env.eclipse > 0.5:
            return 3  # ECLIPSE_LOW_POWER
        return 1      # SUN_POINTING

    def _disturbance_torques(self, env: EnvState, r_bi: np.ndarray) -> np.ndarray:
        b_T = r_bi @ (env.b_eci_uT * 1e-6)
        tau_mag = _cross3(self.res_dipole, b_T)
        if env.alt_km < 5.0:
            return tau_mag

        r_vec = env.r_eci_km
        r_km = _norm3(r_vec)
        r_m = r_km * 1000.0
        mu_m3 = MU_EARTH_KM3_S2 * 1e9
        inv_r_km = -1.0 / max(r_km, 1e-9)
        nadir_b = r_bi @ (r_vec * inv_r_km)
        i_nadir = np.array(
            [
                self.inertia_diag[0] * nadir_b[0],
                self.inertia_diag[1] * nadir_b[1],
                self.inertia_diag[2] * nadir_b[2],
            ],
            dtype=np.float64,
        )
        tau_gg = (3.0 * mu_m3 / (r_m * r_m * r_m)) * _cross3(nadir_b, i_nadir)

        v_b = r_bi @ (env.v_eci_km_s * 1000.0)
        v_norm = _norm3(v_b)
        v_hat_b = v_b / max(v_norm, 1e-6)
        f_aero = -0.5 * env.rho_atm_kg_m3 * 2.2 * self.mean_area * (v_norm * v_norm) * v_hat_b
        tau_aero = _cross3(self.cp_cm, f_aero)
        return tau_gg + tau_mag + tau_aero

    def _compute_control(self, env: EnvState, mode: int, fault: FaultEffects) -> tuple[np.ndarray, np.ndarray]:
        r_bi = _quat_to_rotmat(self.q_bi)
        b_body_T = r_bi @ (env.b_eci_uT * 1e-6)
        b_norm_sq = max(float(b_body_T[0] * b_body_T[0] + b_body_T[1] * b_body_T[1] + b_body_T[2] * b_body_T[2]), 1e-12)

        rw_cmd = np.zeros(3, dtype=np.float64)
        mtq_cmd = np.zeros(3, dtype=np.float64)

        if mode == 0:
            # Lyapunov-stable B-dot detumble: tau = m x B with m = +k*(omega x B)/|B| => omega . tau <= 0
            if self.mtq_spec.enabled:
                m_req = 4.0e3 * _cross3(self.omega_b, b_body_T) / math.sqrt(b_norm_sq)
                mtq_cmd = np.clip(m_req, -self.mtq_spec.max_dipole_Am2, self.mtq_spec.max_dipole_Am2)
        else:
            if mode == 2:
                target_eci = -env.r_eci_km
                body_face = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                target_eci = env.sun_eci
                body_face = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            q_des = _align_two_vectors_quat(target_eci, body_face)
            q_err = _quat_mul(np.array([-self.q_bi[0], -self.q_bi[1], -self.q_bi[2], self.q_bi[3]]), q_des)
            if q_err[3] < 0.0:
                q_err = -q_err
            tau_req = 2.0 * self.kp * q_err[:3] - self.kd * self.omega_b

            if self.rw_spec.enabled:
                # Wheel torque on spacecraft is -tau_wheel; saturate near max RPM
                rw_rpm = self.rw_omega * (60.0 / (2.0 * math.pi))
                sat_scale = np.where(
                    (np.abs(rw_rpm) > 0.96 * self.rw_spec.max_rpm) & (np.sign(rw_rpm) == np.sign(-tau_req)),
                    0.0,
                    1.0,
                )
                rw_cmd = np.clip(tau_req * sat_scale, -self.rw_spec.max_torque_Nm, self.rw_spec.max_torque_Nm)

                # B-cross magnetorquer momentum dumping when wheel exceeds 60% max RPM
                if self.mtq_spec.enabled and float(np.max(np.abs(rw_rpm))) > 0.60 * self.rw_spec.max_rpm:
                    h_rw = self.rw_spec.inertia_kgm2 * self.rw_omega
                    m_dump = -1.5e2 * _cross3(b_body_T, h_rw) / b_norm_sq
                    mtq_cmd = np.clip(m_dump, -self.mtq_spec.max_dipole_Am2, self.mtq_spec.max_dipole_Am2)
            elif self.mtq_spec.enabled:
                # MTQ-only attitude damping if no RW fitted
                m_req = _cross3(b_body_T, tau_req) / b_norm_sq
                mtq_cmd = np.clip(m_req, -self.mtq_spec.max_dipole_Am2, self.mtq_spec.max_dipole_Am2)

        # Inject actuator faults
        if self.rw_spec.enabled:
            if fault.rw_stall_axis is not None:
                ax = fault.rw_stall_axis
                rw_cmd[ax] = 0.0
            if fault.rw_runaway_axis is not None:
                ax = fault.rw_runaway_axis
                rw_cmd[ax] = self.rw_spec.max_torque_Nm

        if self.mtq_spec.enabled:
            if fault.mtq_open_axis is not None:
                mtq_cmd[fault.mtq_open_axis] = 0.0
            if fault.mtq_short_axis is not None:
                mtq_cmd[fault.mtq_short_axis] = math.copysign(
                    self.mtq_spec.max_dipole_Am2 * 1.4,
                    mtq_cmd[fault.mtq_short_axis] if abs(mtq_cmd[fault.mtq_short_axis]) > 1e-4 else 1.0,
                )

        return rw_cmd, mtq_cmd

    def _rhs(
        self,
        q: np.ndarray,
        w: np.ndarray,
        rw_w: np.ndarray,
        b_eci_T: np.ndarray,
        tau_dist: np.ndarray,
        rw_cmd: np.ndarray,
        mtq_cmd: np.ndarray,
        fault: FaultEffects,
        max_rw_lim: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy + qz * qw)
        r02 = 2.0 * (qx * qz - qy * qw)
        r10 = 2.0 * (qx * qy - qz * qw)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz + qx * qw)
        r20 = 2.0 * (qx * qz + qy * qw)
        r21 = 2.0 * (qy * qz - qx * qw)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

        bx_i, by_i, bz_i = float(b_eci_T[0]), float(b_eci_T[1]), float(b_eci_T[2])
        btx = r00 * bx_i + r01 * by_i + r02 * bz_i
        bty = r10 * bx_i + r11 * by_i + r12 * bz_i
        btz = r20 * bx_i + r21 * by_i + r22 * bz_i

        mx, my, mz = float(mtq_cmd[0]), float(mtq_cmd[1]), float(mtq_cmd[2])
        tmx = my * btz - mz * bty
        tmy = mz * btx - mx * btz
        tmz = mx * bty - my * btx

        wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
        rw0, rw1, rw2 = float(rw_w[0]), float(rw_w[1]), float(rw_w[2])
        rc0, rc1, rc2 = float(rw_cmd[0]), float(rw_cmd[1]), float(rw_cmd[2])

        if self.rw_spec.enabled:
            fb = self.rw_friction_base
            f0 = 1.5e-6 * float(fb[0]) * rw0
            f1 = 1.5e-6 * float(fb[1]) * rw1
            f2 = 1.5e-6 * float(fb[2]) * rw2
            if fault.rw_stall_axis == 0:
                f0 *= fault.rw_friction_mult
            elif fault.rw_stall_axis == 1:
                f1 *= fault.rw_friction_mult
            elif fault.rw_stall_axis == 2:
                f2 *= fault.rw_friction_mult
            rw_I = self.rw_spec.inertia_kgm2
            inv_rwi = 1.0 / max(rw_I, 1e-9)
            rw_d0 = (-rc0 - f0) * inv_rwi
            rw_d1 = (-rc1 - f1) * inv_rwi
            rw_d2 = (-rc2 - f2) * inv_rwi

            if (rw0 >= max_rw_lim and rw_d0 > 0.0) or (rw0 <= -max_rw_lim and rw_d0 < 0.0):
                rw_d0 = 0.0
            if (rw1 >= max_rw_lim and rw_d1 > 0.0) or (rw1 <= -max_rw_lim and rw_d1 < 0.0):
                rw_d1 = 0.0
            if (rw2 >= max_rw_lim and rw_d2 > 0.0) or (rw2 <= -max_rw_lim and rw_d2 < 0.0):
                rw_d2 = 0.0

            # Newton's 3rd Law: body receives exact negative of net wheel momentum rate (-I_rw * rw_dot)
            t_rw0 = -rw_I * rw_d0
            t_rw1 = -rw_I * rw_d1
            t_rw2 = -rw_I * rw_d2
        else:
            rw_I = 0.0
            rw_d0 = rw_d1 = rw_d2 = 0.0
            t_rw0 = t_rw1 = t_rw2 = 0.0

        ix, iy, iz = float(self.inertia_diag[0]), float(self.inertia_diag[1]), float(self.inertia_diag[2])
        hx = ix * wx + rw_I * rw0
        hy = iy * wy + rw_I * rw1
        hz = iz * wz + rw_I * rw2
        cwx = wy * hz - wz * hy
        cwy = wz * hx - wx * hz
        cwz = wx * hy - wy * hx

        wd0 = (t_rw0 + tmx + float(tau_dist[0]) - cwx) / ix
        wd1 = (t_rw1 + tmy + float(tau_dist[1]) - cwy) / iy
        wd2 = (t_rw2 + tmz + float(tau_dist[2]) - cwz) / iz

        # Right-multiplication q_dot = 0.5 * q * [wx, wy, wz, 0] matches R_bi(q) passive transform
        qd0 = 0.5 * ( qw * wx + qy * wz - qz * wy)
        qd1 = 0.5 * (-qx * wz + qw * wy + qz * wx)
        qd2 = 0.5 * ( qx * wy - qy * wx + qw * wz)
        qd3 = 0.5 * (-qx * wx - qy * wy - qz * wz)

        return (
            np.array([qd0, qd1, qd2, qd3], dtype=np.float64),
            np.array([wd0, wd1, wd2], dtype=np.float64),
            np.array([rw_d0, rw_d1, rw_d2], dtype=np.float64),
        )

    def step(self, dt: float, env: EnvState, fault: FaultEffects) -> DynamicsState:
        mode = self._select_mode(env)
        rw_cmd, mtq_cmd = self._compute_control(env, mode, fault)
        r_bi_init = _quat_to_rotmat(self.q_bi)
        tau_dist = self._disturbance_torques(env, r_bi_init)
        b_eci_T = env.b_eci_uT * 1e-6

        w_mag = _norm3(self.omega_b)
        n_sub = min(32, max(1, int(math.ceil(dt * max(1.0, w_mag * 6.0)))))
        h = dt / n_sub
        max_rw_lim = self.rw_spec.max_rpm * (2.0 * math.pi / 60.0) * 1.15

        for _ in range(n_sub):
            q1, w1, r1 = self._rhs(self.q_bi, self.omega_b, self.rw_omega, b_eci_T, tau_dist, rw_cmd, mtq_cmd, fault, max_rw_lim)
            q2, w2, r2 = self._rhs(self.q_bi + 0.5 * h * q1, self.omega_b + 0.5 * h * w1, self.rw_omega + 0.5 * h * r1, b_eci_T, tau_dist, rw_cmd, mtq_cmd, fault, max_rw_lim)
            q3, w3, r3 = self._rhs(self.q_bi + 0.5 * h * q2, self.omega_b + 0.5 * h * w2, self.rw_omega + 0.5 * h * r2, b_eci_T, tau_dist, rw_cmd, mtq_cmd, fault, max_rw_lim)
            q4, w4, r4 = self._rhs(self.q_bi + h * q3, self.omega_b + h * w3, self.rw_omega + h * r3, b_eci_T, tau_dist, rw_cmd, mtq_cmd, fault, max_rw_lim)

            self.q_bi = self.q_bi + (h / 6.0) * (q1 + 2.0 * q2 + 2.0 * q3 + q4)
            self.q_bi /= max(_norm4(self.q_bi), 1e-12)
            self.omega_b = self.omega_b + (h / 6.0) * (w1 + 2.0 * w2 + 2.0 * w3 + w4)
            if self.rw_spec.enabled:
                self.rw_omega = np.clip(
                    self.rw_omega + (h / 6.0) * (r1 + 2.0 * r2 + 2.0 * r3 + r4),
                    -max_rw_lim,
                    max_rw_lim,
                )

        r_bi = _quat_to_rotmat(self.q_bi)
        if mode == 2:
            r_km = max(_norm3(env.r_eci_km), 1e-9)
            tgt_b = r_bi @ (-env.r_eci_km / r_km)
            cos_err = float(tgt_b[2])
        else:
            tgt_b = r_bi @ env.sun_eci
            cos_err = float(tgt_b[0])
        cos_err = -1.0 if cos_err < -1.0 else (1.0 if cos_err > 1.0 else cos_err)
        pointing_err_deg = math.degrees(math.acos(cos_err))

        return DynamicsState(
            mode=mode,
            q_bi=self.q_bi.copy(),
            r_bi=r_bi,
            omega_b_rad_s=self.omega_b.copy(),
            rw_rpm=self.rw_omega * (60.0 / (2.0 * math.pi)),
            rw_torque_Nm=rw_cmd.copy(),
            mtq_dipole_Am2=mtq_cmd.copy(),
            tau_dist_Nm=tau_dist,
            pointing_error_deg=pointing_err_deg,
        )
