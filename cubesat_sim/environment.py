"""Exact orbital mechanics, IGRF-NED-ECI frame transforms, eclipse, and space environment."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import numpy as np
import ppigrf
from sgp4.api import Satrec, WGS72, jday

from .config import OrbitConfig

RE_KM = 6378.137
MU_EARTH_KM3_S2 = 398600.4418
MU_SGP4_KM3_S2 = 398600.8
SOLAR_CONST_W_M2 = 1361.0
SOLAR_ANG_RAD = math.radians(0.266)

# US76 piecewise-exponential reference altitudes (km) & densities (kg/m^3)
_ATM_ALT_KM = np.array([150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0, 500.0, 600.0, 700.0, 800.0, 1000.0])
_ATM_RHO = np.array(
    [2.07e-9, 2.79e-10, 7.25e-11, 2.42e-11, 9.52e-12, 3.72e-12, 1.58e-12, 6.97e-13, 1.45e-13, 3.61e-14, 1.17e-14, 3.02e-15]
)


@dataclass
class EnvState:
    t_sec: float
    r_eci_km: np.ndarray
    v_eci_km_s: np.ndarray
    lat_deg: float
    lon_deg: float
    alt_km: float
    sun_eci: np.ndarray
    b_eci_uT: np.ndarray
    b_ned_uT: np.ndarray
    eclipse: float
    eclipse_exit_timer_s: float
    beta_deg: float
    arg_lat_rad: float
    q_albedo_W_m2: float
    q_ir_W_m2: float
    rho_atm_kg_m3: float
    rad_idx: float
    gs_in_view: bool


def atmospheric_density(alt_km: float) -> float:
    """Log-linear interpolation of US76 thermospheric density (kg/m^3)."""
    h = float(np.clip(alt_km, _ATM_ALT_KM[0], _ATM_ALT_KM[-1]))
    log_rho = float(np.interp(h, _ATM_ALT_KM, np.log(_ATM_RHO)))
    return math.exp(log_rho)


def compute_sun_eci(jd_ut1: float) -> np.ndarray:
    """Low-precision (~0.01 deg) solar unit vector in ECI J2000."""
    n = jd_ut1 - 2451545.0
    l_deg = (280.460 + 0.9856474 * n) % 360.0
    g_deg = (357.528 + 0.9856003 * n) % 360.0
    lam = math.radians(l_deg + 1.915 * math.sin(math.radians(g_deg)) + 0.020 * math.sin(2.0 * math.radians(g_deg)))
    eps = math.radians(23.439 - 0.0000004 * n)
    s = np.array([math.cos(lam), math.cos(eps) * math.sin(lam), math.sin(eps) * math.sin(lam)], dtype=np.float64)
    return s / np.linalg.norm(s)


def compute_eclipse_fraction(r_eci_km: np.ndarray, sun_u: np.ndarray) -> float:
    """Smooth umbra + penumbra eclipse factor in [0.0 (sunlit), 1.0 (umbra)]."""
    proj = float(np.dot(r_eci_km, sun_u))
    if proj >= 0.0:
        return 0.0
    r_norm = float(np.linalg.norm(r_eci_km))
    perp = float(np.linalg.norm(r_eci_km - proj * sun_u))
    s_perp = -proj
    # Apparent angular separation and radii
    rho_e = math.asin(min(1.0, RE_KM / max(r_norm, RE_KM)))
    theta = math.atan2(perp, max(s_perp, 1e-6))
    if theta >= (rho_e + SOLAR_ANG_RAD):
        return 0.0
    if theta <= max(0.0, rho_e - SOLAR_ANG_RAD):
        return 1.0
    # Smooth linear penumbra transition across the solar disk angular diameter
    frac = (rho_e + SOLAR_ANG_RAD - theta) / (2.0 * SOLAR_ANG_RAD)
    return float(np.clip(frac, 0.0, 1.0))


def compute_radiation_index(lat_deg: float, lon_deg: float, alt_km: float) -> float:
    """Orbital radiation index combining South Atlantic Anomaly, polar ovals, and altitude."""
    saa_dist = math.hypot((lat_deg + 25.0) / 18.0, (lon_deg + 45.0) / 28.0)
    saa_flux = math.exp(-0.5 * (saa_dist ** 2))
    polar_flux = max(0.0, min(1.0, (abs(lat_deg) - 55.0) / 35.0)) ** 1.5
    alt_scale = (max(alt_km, 250.0) / 550.0) ** 1.2
    raw = (0.15 + 0.85 * max(saa_flux, polar_flux)) * alt_scale
    return float(np.clip(raw, 0.0, 1.0))


def _ned_to_eci_matrix(lat_rad: float, lon_rad: float, gmst_rad: float) -> np.ndarray:
    """Orthonormal 3x3 matrix mapping NED vectors into ECI via ECEF."""
    slat, clat = math.sin(lat_rad), math.cos(lat_rad)
    slon, clon = math.sin(lon_rad), math.cos(lon_rad)
    # Columns in ECEF: North, East, Down (right-handed, det = +1)
    r_ecef_from_ned = np.array(
        [
            [-slat * clon, -slon, -clat * clon],
            [-slat * slon,  clon, -clat * slon],
            [ clat,         0.0,  -slat],
        ],
        dtype=np.float64,
    )
    sg, cg = math.sin(gmst_rad), math.cos(gmst_rad)
    r_eci_from_ecef = np.array(
        [
            [ cg, -sg, 0.0],
            [ sg,  cg, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return r_eci_from_ecef @ r_ecef_from_ned


class OrbitalEnvironment:
    """SGP4 + IGRF + thermal-radiation space environment propagator."""

    def __init__(
        self,
        orbit_cfg: OrbitConfig,
        gs_lat_deg: float = 30.0444,
        gs_lon_deg: float = 31.2357,
        gs_min_elev_deg: float = 10.0,
        environment_mode: str = "ORBIT",
    ):
        self.cfg = orbit_cfg
        self.environment_mode = environment_mode.strip().upper()
        self.gs_lat_deg = float(gs_lat_deg)
        self.gs_lon_deg = float(gs_lon_deg)
        self.gs_lat_rad = math.radians(gs_lat_deg)
        self.gs_lon_rad = math.radians(gs_lon_deg)
        self.gs_min_elev_rad = math.radians(gs_min_elev_deg)

        self.t0 = datetime.fromisoformat(orbit_cfg.epoch_iso)
        self.sat = self._build_satrec(orbit_cfg, self.t0)

        self._prev_eclipse = 0.0
        self._eclipse_exit_timer_s = 0.0
        self._last_t_sec: float = 0.0

        # IGRF 5s interpolation cache (populated in bulk via precompute_igrf_grid)
        self._igrf_cache_interval = 5.0
        self._igrf_grid_dt: float = 5.0
        self._igrf_grid_t_max: float = -1.0
        self._igrf_grid_b_ned: np.ndarray | None = None
        self._igrf_t_a: float = -1e9
        self._igrf_t_b: float = -1e9
        self._igrf_b_a: np.ndarray = np.zeros(3, dtype=np.float64)
        self._igrf_b_b: np.ndarray = np.zeros(3, dtype=np.float64)

        # Precomputed full-trajectory buffers for ultra-fast simulation loops
        self._traj_states: list[EnvState] | None = None

        # Ground station ECEF unit normal for horizon elevation check
        cl, sl = math.cos(self.gs_lat_rad), math.sin(self.gs_lat_rad)
        cg, sg = math.cos(self.gs_lon_rad), math.sin(self.gs_lon_rad)
        self._gs_ecef_pos = RE_KM * np.array([cl * cg, cl * sg, sl], dtype=np.float64)
        self._gs_ecef_up = np.array([cl * cg, cl * sg, sl], dtype=np.float64)

    @staticmethod
    def _build_satrec(cfg: OrbitConfig, epoch_dt: datetime) -> Satrec:
        if cfg.tle_line1 and cfg.tle_line2:
            sat = Satrec.twoline2rv(cfg.tle_line1.strip(), cfg.tle_line2.strip())
            return sat

        jd, fr = jday(
            epoch_dt.year,
            epoch_dt.month,
            epoch_dt.day,
            epoch_dt.hour,
            epoch_dt.minute,
            epoch_dt.second + epoch_dt.microsecond * 1e-6,
        )
        epoch_sgp4 = (jd + fr) - 2433281.5
        a_km = RE_KM + float(cfg.alt_km)
        no_kozai = math.sqrt(MU_SGP4_KM3_S2 / (a_km ** 3)) * 60.0  # rad/min

        sat = Satrec()
        sat.sgp4init(
            WGS72,
            "i",
            99999,
            epoch_sgp4,
            5e-5,  # bstar
            0.0,
            0.0,
            float(cfg.ecc),
            math.radians(float(cfg.argp_deg)),
            math.radians(float(cfg.inc_deg)),
            math.radians(float(cfg.mean_anom_deg)),
            no_kozai,
            math.radians(float(cfg.raan_deg)),
        )
        return sat

    def precompute_igrf_grid(self, duration_s: float, grid_dt: float = 5.0) -> None:
        """Vectorized SGP4 + ppigrf precomputation on a 5-second grid (>100x faster)."""
        n_pts = max(2, int(math.ceil(duration_s / grid_dt)) + 2)
        t_arr = np.arange(n_pts, dtype=np.float64) * grid_dt
        jd0, fr0 = jday(
            self.t0.year,
            self.t0.month,
            self.t0.day,
            self.t0.hour,
            self.t0.minute,
            self.t0.second + self.t0.microsecond * 1e-6,
        )
        jd_arr = np.full(n_pts, jd0, dtype=np.float64)
        fr_arr = fr0 + (t_arr / 86400.0)
        errs, r_arr, _ = self.sat.sgp4_array(jd_arr, fr_arr)
        if np.any(errs != 0):
            bad = int(np.nonzero(errs)[0][0])
            raise RuntimeError(f"SGP4 vectorized propagation failed at grid idx {bad}, code={errs[bad]}.")

        gmst_rad = np.radians((280.46061837 + 360.98564736629 * ((jd_arr + fr_arr) - 2451545.0)) % 360.0)
        lon_rad = (np.arctan2(r_arr[:, 1], r_arr[:, 0]) - gmst_rad + np.pi) % (2.0 * np.pi) - np.pi
        lat_rad = np.arctan2(r_arr[:, 2], np.hypot(r_arr[:, 0], r_arr[:, 1]))
        alt_km = np.maximum(np.linalg.norm(r_arr, axis=1) - RE_KM, 0.0)

        year_clamped = min(max(self.t0.year, 1950), 2029)
        safe_dt = self.t0.replace(year=year_clamped)
        be, bn, bu = ppigrf.igrf(np.degrees(lon_rad), np.degrees(lat_rad), alt_km, safe_dt)
        be = np.asarray(be, dtype=np.float64).reshape(-1)
        bn = np.asarray(bn, dtype=np.float64).reshape(-1)
        bu = np.asarray(bu, dtype=np.float64).reshape(-1)
        self._igrf_grid_dt = grid_dt
        self._igrf_grid_t_max = float(t_arr[-1])
        self._igrf_grid_b_ned = np.column_stack([bn, be, -bu]) * 1e-3

    def _make_flatsat_state(self, t_sec: float, b_ned: np.ndarray, lat_d: float, lon_d: float) -> EnvState:
        return EnvState(
            t_sec=t_sec,
            r_eci_km=np.array([RE_KM + 0.05, 0.0, 0.0], dtype=np.float64),
            v_eci_km_s=np.zeros(3, dtype=np.float64),
            lat_deg=lat_d,
            lon_deg=lon_d,
            alt_km=0.05,
            sun_eci=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            b_eci_uT=b_ned.copy(),
            b_ned_uT=b_ned.copy(),
            eclipse=0.0,
            eclipse_exit_timer_s=0.0,
            beta_deg=0.0,
            arg_lat_rad=0.0,
            q_albedo_W_m2=0.0,
            q_ir_W_m2=0.0,
            rho_atm_kg_m3=0.0,
            rad_idx=0.0,
            gs_in_view=True,
        )

    def precompute_trajectory(self, n_steps: int, dt: float) -> None:
        """Vectorize SGP4 + IGRF + solar/eclipse/radiation/GS geometry for all n_steps."""
        t_arr = np.arange(n_steps, dtype=np.float64) * float(dt)
        if self.environment_mode.startswith("FLATSAT"):
            lat_d = 30.0444 if self.environment_mode == "FLATSAT_CAIRO" else self.gs_lat_deg
            lon_d = 31.2357 if self.environment_mode == "FLATSAT_CAIRO" else self.gs_lon_deg
            b_ned = self._eval_igrf_ned_uT(lon_d, lat_d, 0.05, self.t0)
            self._traj_states = [self._make_flatsat_state(float(t_arr[i]), b_ned, lat_d, lon_d) for i in range(n_steps)]
            return

        self.precompute_igrf_grid(max(t_arr[-1], 10.0), grid_dt=5.0)

        jd0, fr0 = jday(
            self.t0.year,
            self.t0.month,
            self.t0.day,
            self.t0.hour,
            self.t0.minute,
            self.t0.second + self.t0.microsecond * 1e-6,
        )
        jd_arr = np.full(n_steps, jd0, dtype=np.float64)
        fr_arr = fr0 + (t_arr / 86400.0)
        errs, r_arr, v_arr = self.sat.sgp4_array(jd_arr, fr_arr)
        if np.any(errs != 0):
            bad = int(np.nonzero(errs)[0][0])
            raise RuntimeError(f"SGP4 vectorized propagation failed at step {bad}, code={errs[bad]}.")

        r_norm = np.linalg.norm(r_arr, axis=1)
        gmst_rad = np.radians((280.46061837 + 360.98564736629 * ((jd_arr + fr_arr) - 2451545.0)) % 360.0)
        lon_rad = (np.arctan2(r_arr[:, 1], r_arr[:, 0]) - gmst_rad + np.pi) % (2.0 * np.pi) - np.pi
        lat_rad = np.arctan2(r_arr[:, 2], np.hypot(r_arr[:, 0], r_arr[:, 1]))
        alt_km = r_norm - RE_KM
        lat_deg = np.degrees(lat_rad)
        lon_deg = np.degrees(lon_rad)

        # Vectorized solar ECI
        n_j = (jd_arr + fr_arr) - 2451545.0
        l_rad = np.radians((280.460 + 0.9856474 * n_j) % 360.0)
        g_rad = np.radians((357.528 + 0.9856003 * n_j) % 360.0)
        lam = l_rad + math.radians(1.915) * np.sin(g_rad) + math.radians(0.020) * np.sin(2.0 * g_rad)
        eps = np.radians(23.439 - 0.0000004 * n_j)
        sun_arr = np.column_stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])
        sun_arr /= np.linalg.norm(sun_arr, axis=1, keepdims=True)

        # Vectorized smooth umbra/penumbra eclipse
        proj = np.sum(r_arr * sun_arr, axis=1)
        perp = np.linalg.norm(r_arr - proj[:, None] * sun_arr, axis=1)
        s_perp = np.maximum(-proj, 1e-6)
        rho_e = np.arcsin(np.minimum(1.0, RE_KM / np.maximum(r_norm, RE_KM)))
        theta = np.arctan2(perp, s_perp)
        eclipse_arr = np.where(
            proj >= 0.0,
            0.0,
            np.clip((rho_e + SOLAR_ANG_RAD - theta) / (2.0 * SOLAR_ANG_RAD), 0.0, 1.0),
        )

        # Sequential eclipse exit timer (fast 1D pass)
        exit_timers = np.zeros(n_steps, dtype=np.float64)
        prev_e = 0.0
        tmr = 0.0
        for i in range(n_steps):
            ec = float(eclipse_arr[i])
            if prev_e > 0.5 and ec <= 0.5:
                tmr = 180.0
            elif tmr > 0.0:
                tmr = max(0.0, tmr - dt)
            exit_timers[i] = tmr
            prev_e = ec

        # Beta angle & argument of latitude
        h_vec = np.cross(r_arr, v_arr)
        h_hat = h_vec / np.maximum(np.linalg.norm(h_vec, axis=1, keepdims=True), 1e-12)
        beta_deg = np.degrees(np.arcsin(np.clip(np.sum(h_hat * sun_arr, axis=1), -1.0, 1.0)))

        node_vec = np.column_stack([-h_hat[:, 1], h_hat[:, 0], np.zeros(n_steps)])
        node_norm = np.linalg.norm(node_vec, axis=1, keepdims=True)
        node_hat = np.where(node_norm > 1e-8, node_vec / np.maximum(node_norm, 1e-12), np.array([1.0, 0.0, 0.0]))
        r_hat = r_arr / np.maximum(r_norm[:, None], 1e-12)
        sin_u = np.sum(h_hat * np.cross(node_hat, r_hat), axis=1)
        cos_u = np.sum(node_hat * r_hat, axis=1)
        arg_lat = np.arctan2(sin_u, cos_u) % (2.0 * math.pi)

        # Albedo, IR, density, radiation
        re_ratio2 = (RE_KM / np.maximum(r_norm, RE_KM)) ** 2
        q_albedo = 0.30 * SOLAR_CONST_W_M2 * re_ratio2 * np.maximum(0.0, np.sum(r_hat * sun_arr, axis=1))
        q_ir = 237.0 * re_ratio2
        rho_arr = np.exp(np.interp(np.clip(alt_km, _ATM_ALT_KM[0], _ATM_ALT_KM[-1]), _ATM_ALT_KM, np.log(_ATM_RHO)))

        saa_dist = np.hypot((lat_deg + 25.0) / 18.0, (lon_deg + 45.0) / 28.0)
        saa_flux = np.exp(-0.5 * (saa_dist ** 2))
        polar_flux = np.clip((np.abs(lat_deg) - 55.0) / 35.0, 0.0, 1.0) ** 1.5
        alt_scale = (np.maximum(alt_km, 250.0) / 550.0) ** 1.2
        rad_arr = np.clip((0.15 + 0.85 * np.maximum(saa_flux, polar_flux)) * alt_scale, 0.0, 1.0)

        # Interpolate 5s IGRF grid to n_steps and transform NED -> ECI
        grid_t = np.arange(len(self._igrf_grid_b_ned), dtype=np.float64) * self._igrf_grid_dt
        b_ned_all = np.column_stack(
            [
                np.interp(t_arr, grid_t, self._igrf_grid_b_ned[:, 0]),
                np.interp(t_arr, grid_t, self._igrf_grid_b_ned[:, 1]),
                np.interp(t_arr, grid_t, self._igrf_grid_b_ned[:, 2]),
            ]
        )
        slat, clat = np.sin(lat_rad), np.cos(lat_rad)
        slon, clon = np.sin(lon_rad), np.cos(lon_rad)
        bn, be, bd = b_ned_all[:, 0], b_ned_all[:, 1], b_ned_all[:, 2]
        # ECEF = [-slat*clon*bn - slon*be - clat*clon*bd, -slat*slon*bn + clon*be - clat*slon*bd, clat*bn - slat*bd]
        bx_e = -slat * clon * bn - slon * be - clat * clon * bd
        by_e = -slat * slon * bn + clon * be - clat * slon * bd
        bz_e = clat * bn - slat * bd
        cg, sg = np.cos(gmst_rad), np.sin(gmst_rad)
        b_eci_all = np.column_stack([cg * bx_e - sg * by_e, sg * bx_e + cg * by_e, bz_e])

        # Ground station line of sight
        r_ecef_x = cg * r_arr[:, 0] + sg * r_arr[:, 1]
        r_ecef_y = -sg * r_arr[:, 0] + cg * r_arr[:, 1]
        r_ecef_z = r_arr[:, 2]
        los = np.column_stack([r_ecef_x, r_ecef_y, r_ecef_z]) - self._gs_ecef_pos[None, :]
        elev_sin = (los @ self._gs_ecef_up) / np.maximum(np.linalg.norm(los, axis=1), 1e-9)
        gs_arr = elev_sin >= math.sin(self.gs_min_elev_rad)

        self._traj_states = [
            EnvState(
                t_sec=float(t_arr[i]),
                r_eci_km=r_arr[i],
                v_eci_km_s=v_arr[i],
                lat_deg=float(lat_deg[i]),
                lon_deg=float(lon_deg[i]),
                alt_km=float(alt_km[i]),
                sun_eci=sun_arr[i],
                b_eci_uT=b_eci_all[i],
                b_ned_uT=b_ned_all[i],
                eclipse=float(eclipse_arr[i]),
                eclipse_exit_timer_s=float(exit_timers[i]),
                beta_deg=float(beta_deg[i]),
                arg_lat_rad=float(arg_lat[i]),
                q_albedo_W_m2=float(q_albedo[i]),
                q_ir_W_m2=float(q_ir[i]),
                rho_atm_kg_m3=float(rho_arr[i]),
                rad_idx=float(rad_arr[i]),
                gs_in_view=bool(gs_arr[i]),
            )
            for i in range(n_steps)
        ]

    def get_precomputed(self, step_idx: int) -> EnvState:
        assert self._traj_states is not None, "Call precompute_trajectory first."
        return self._traj_states[step_idx]

    def _eval_igrf_ned_uT(self, lon_deg: float, lat_deg: float, alt_km: float, dt_obj: datetime) -> np.ndarray:
        # Clamp date inside ppigrf supported span (1900..2030) to stay safe
        year_clamped = min(max(dt_obj.year, 1950), 2029)
        safe_dt = dt_obj.replace(year=year_clamped)
        be, bn, bu = ppigrf.igrf(lon_deg, lat_deg, max(alt_km, 0.0), safe_dt)
        return np.array([float(bn.item()), float(be.item()), -float(bu.item())], dtype=np.float64) * 1e-3

    def _get_b_ned_uT(self, t_sec: float, lon_deg: float, lat_deg: float, alt_km: float, dt_obj: datetime) -> np.ndarray:
        if self._igrf_grid_b_ned is not None and 0.0 <= t_sec <= self._igrf_grid_t_max:
            f_idx = t_sec / self._igrf_grid_dt
            k = min(int(f_idx), len(self._igrf_grid_b_ned) - 2)
            frac = min(max(f_idx - k, 0.0), 1.0)
            return (1.0 - frac) * self._igrf_grid_b_ned[k] + frac * self._igrf_grid_b_ned[k + 1]

        step = self._igrf_cache_interval
        if t_sec < self._igrf_t_a or t_sec > self._igrf_t_b:
            if t_sec > self._igrf_t_b and (t_sec - self._igrf_t_b) <= step * 2.0 and self._igrf_t_b > -1e8:
                self._igrf_t_a = self._igrf_t_b
                self._igrf_b_a = self._igrf_b_b
            else:
                self._igrf_t_a = t_sec
                self._igrf_b_a = self._eval_igrf_ned_uT(lon_deg, lat_deg, alt_km, dt_obj)
            # Sample ahead by 5s using SGP4 position at t_sec + step for smooth interpolation
            t_next = self.t0 + timedelta(seconds=t_sec + step)
            jd2, fr2 = jday(t_next.year, t_next.month, t_next.day, t_next.hour, t_next.minute, t_next.second + t_next.microsecond * 1e-6)
            e2, r2, _ = self.sat.sgp4(jd2, fr2)
            if e2 == 0:
                gmst2 = math.radians((280.46061837 + 360.98564736629 * ((jd2 + fr2) - 2451545.0)) % 360.0)
                r2a = np.array(r2, dtype=np.float64)
                lon2 = math.degrees((math.atan2(r2a[1], r2a[0]) - gmst2 + math.pi) % (2.0 * math.pi) - math.pi)
                lat2 = math.degrees(math.atan2(r2a[2], math.hypot(r2a[0], r2a[1])))
                alt2 = float(np.linalg.norm(r2a)) - RE_KM
                self._igrf_t_b = t_sec + step
                self._igrf_b_b = self._eval_igrf_ned_uT(lon2, lat2, alt2, t_next)
            else:
                self._igrf_t_b = t_sec + step
                self._igrf_b_b = self._igrf_b_a.copy()

        alpha = (t_sec - self._igrf_t_a) / max(self._igrf_t_b - self._igrf_t_a, 1e-9)
        alpha = min(max(alpha, 0.0), 1.0)
        return (1.0 - alpha) * self._igrf_b_a + alpha * self._igrf_b_b

    def step(self, t_sec: float) -> EnvState:
        if self.environment_mode.startswith("FLATSAT"):
            lat_d = 30.0444 if self.environment_mode == "FLATSAT_CAIRO" else self.gs_lat_deg
            lon_d = 31.2357 if self.environment_mode == "FLATSAT_CAIRO" else self.gs_lon_deg
            b_ned = self._eval_igrf_ned_uT(lon_d, lat_d, 0.05, self.t0)
            return self._make_flatsat_state(float(t_sec), b_ned, lat_d, lon_d)
        t_curr = self.t0 + timedelta(seconds=float(t_sec))
        jd, fr = jday(
            t_curr.year,
            t_curr.month,
            t_curr.day,
            t_curr.hour,
            t_curr.minute,
            t_curr.second + t_curr.microsecond * 1e-6,
        )
        err, r_eci, v_eci = self.sat.sgp4(jd, fr)
        if err != 0:
            raise RuntimeError(f"SGP4 propagation failed at t={t_sec}s with error code {err}.")

        r_vec = np.array(r_eci, dtype=np.float64)
        v_vec = np.array(v_eci, dtype=np.float64)
        r_norm = float(np.linalg.norm(r_vec))

        gmst_rad = math.radians((280.46061837 + 360.98564736629 * ((jd + fr) - 2451545.0)) % 360.0)
        lon_rad = (math.atan2(r_vec[1], r_vec[0]) - gmst_rad + math.pi) % (2.0 * math.pi) - math.pi
        lat_rad = math.atan2(r_vec[2], math.hypot(r_vec[0], r_vec[1]))
        alt_km = r_norm - RE_KM
        lat_deg = math.degrees(lat_rad)
        lon_deg = math.degrees(lon_rad)

        sun_eci = compute_sun_eci(jd + fr)
        eclipse = compute_eclipse_fraction(r_vec, sun_eci)

        dt_elapsed = max(0.0, t_sec - self._last_t_sec)
        self._last_t_sec = t_sec
        if self._prev_eclipse > 0.5 and eclipse <= 0.5:
            self._eclipse_exit_timer_s = 180.0
        elif self._eclipse_exit_timer_s > 0.0:
            self._eclipse_exit_timer_s = max(0.0, self._eclipse_exit_timer_s - dt_elapsed)
        self._prev_eclipse = eclipse

        # Exact beta angle & argument of latitude
        hx = r_vec[1] * v_vec[2] - r_vec[2] * v_vec[1]
        hy = r_vec[2] * v_vec[0] - r_vec[0] * v_vec[2]
        hz = r_vec[0] * v_vec[1] - r_vec[1] * v_vec[0]
        h_norm = max(math.sqrt(hx * hx + hy * hy + hz * hz), 1e-12)
        h_hat = np.array([hx / h_norm, hy / h_norm, hz / h_norm], dtype=np.float64)
        beta_rad = math.asin(float(np.clip(h_hat[0] * sun_eci[0] + h_hat[1] * sun_eci[1] + h_hat[2] * sun_eci[2], -1.0, 1.0)))
        beta_deg = math.degrees(beta_rad)

        # node_vec = [0, 0, 1] x h_hat = [-h_hat[1], h_hat[0], 0]
        node_norm = math.hypot(-h_hat[1], h_hat[0])
        if node_norm > 1e-8:
            nx, ny, nz = -h_hat[1] / node_norm, h_hat[0] / node_norm, 0.0
        else:
            nx, ny, nz = 1.0, 0.0, 0.0
        inv_r = 1.0 / max(r_norm, 1e-12)
        rx, ry, rz = r_vec[0] * inv_r, r_vec[1] * inv_r, r_vec[2] * inv_r
        cx, cy, cz = ny * rz - nz * ry, nz * rx - nx * rz, nx * ry - ny * rx
        sin_u = h_hat[0] * cx + h_hat[1] * cy + h_hat[2] * cz
        cos_u = nx * rx + ny * ry + nz * rz
        arg_lat_rad = math.atan2(sin_u, cos_u) % (2.0 * math.pi)
        r_hat = np.array([rx, ry, rz], dtype=np.float64)

        # Earth Albedo & IR flux
        re_ratio2 = (RE_KM / max(r_norm, RE_KM)) ** 2
        solar_phase = max(0.0, float(np.dot(r_hat, sun_eci)))
        q_albedo = 0.30 * SOLAR_CONST_W_M2 * re_ratio2 * solar_phase
        q_ir = 237.0 * re_ratio2

        rho_atm = atmospheric_density(alt_km)
        rad_idx = compute_radiation_index(lat_deg, lon_deg, alt_km)

        # Exact NED -> ECI geomagnetic vector
        b_ned = self._get_b_ned_uT(t_sec, lon_deg, lat_deg, alt_km, t_curr)
        r_eci_from_ned = _ned_to_eci_matrix(lat_rad, lon_rad, gmst_rad)
        b_eci = r_eci_from_ned @ b_ned

        # Ground station line-of-sight check
        cg, sg = math.cos(gmst_rad), math.sin(gmst_rad)
        r_ecef = np.array(
            [cg * r_vec[0] + sg * r_vec[1], -sg * r_vec[0] + cg * r_vec[1], r_vec[2]],
            dtype=np.float64,
        )
        los_ecef = r_ecef - self._gs_ecef_pos
        los_norm = float(np.linalg.norm(los_ecef))
        elev_sin = float(np.dot(los_ecef, self._gs_ecef_up)) / max(los_norm, 1e-9)
        gs_in_view = elev_sin >= math.sin(self.gs_min_elev_rad)

        return EnvState(
            t_sec=t_sec,
            r_eci_km=r_vec,
            v_eci_km_s=v_vec,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            alt_km=alt_km,
            sun_eci=sun_eci,
            b_eci_uT=b_eci,
            b_ned_uT=b_ned,
            eclipse=eclipse,
            eclipse_exit_timer_s=self._eclipse_exit_timer_s,
            beta_deg=beta_deg,
            arg_lat_rad=arg_lat_rad,
            q_albedo_W_m2=q_albedo,
            q_ir_W_m2=q_ir,
            rho_atm_kg_m3=rho_atm,
            rad_idx=rad_idx,
            gs_in_view=gs_in_view,
        )
