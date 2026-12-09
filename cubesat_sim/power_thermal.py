"""Coupled 6-face solar array, Li-Ion battery, power rails, and 6-node thermal network."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict
import numpy as np

from .config import BusTopologyConfig, StructureConfig
from .dynamics import DynamicsState
from .environment import SOLAR_CONST_W_M2, EnvState
from .faults import FaultEffects

SIGMA_SB = 5.670374419e-8
_FACE_NAMES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
_FACE_NORMALS = np.array(
    [
        [ 1.0,  0.0,  0.0],
        [-1.0,  0.0,  0.0],
        [ 0.0,  1.0,  0.0],
        [ 0.0, -1.0,  0.0],
        [ 0.0,  0.0,  1.0],
        [ 0.0,  0.0, -1.0],
    ],
    dtype=np.float64,
)


def _liion_cell_ocv(soc: float) -> float:
    """Smooth single-cell NMC/NCR18650 OCV curve (3.00V .. 4.20V)."""
    s = min(max(soc, 0.0), 1.0)
    return 3.00 + 0.72 * (s ** 0.55) + 0.48 * s - 0.12 * s * (1.0 - s)


@dataclass
class PowerThermalState:
    v_batt_V: float
    i_batt_mA: float  # positive = charging, negative = discharging
    i_solar_mA: float
    v_solar_V: float
    p_solar_W: float
    i_load_total_mA: float
    v_3v3_V: float
    v_5v0_V: float
    soc: float
    cmd_charge_en: float
    r_int_ohm: float
    i_obc_mA: float
    i_adcs_mA: float
    i_rw_mA: float
    i_mtq_mA: float
    i_comms_mA: float
    i_gps_mA: float
    i_payload_mA: float
    i_burnwire_mA: float
    heater_on: float
    temps_C: np.ndarray  # [chassis, eps_batt, obc, adcs, actuators, comms]


class PowerThermalSystem:
    """Physically coupled EPS + 6-node spacecraft thermal network."""

    def __init__(
        self,
        structure_cfg: StructureConfig,
        specs: Dict[str, Any],
        topology: BusTopologyConfig,
        rng: np.random.Generator,
        domain_randomize: bool = True,
        deploy_burnwire_s: float | None = None,
    ):
        self.st = structure_cfg.resolved()
        self.specs = specs
        self.topology = topology
        self.deploy_burnwire_s = deploy_burnwire_s
        self.heater_on: bool = False

        self.face_areas = np.array(self.st["face_areas_m2"], dtype=np.float64)
        self.solar_mask = np.array([1.0 if fn in self.st["solar_panel_faces"] else 0.0 for fn in _FACE_NAMES], dtype=np.float64)
        self.total_area = float(np.sum(self.face_areas))

        # Initial thermal state [chassis, batt, obc, adcs, actuators, comms]
        self.temps_C = rng.uniform(16.0, 24.0, 6).astype(np.float64)
        self.soc = float(rng.uniform(0.76, 0.88))

        mass_scale = max(self.st["mass_kg"] / 2.66, 0.4)
        # Heat capacities (J/K) per node
        self.capacitance_J_K = np.array([420.0, 360.0, 140.0, 140.0, 180.0, 120.0], dtype=np.float64) * mass_scale
        # Pairwise thermal conductance (W/K)
        g_base = 0.28 * (mass_scale ** 0.5)
        self.G = np.array(
            [
                [0.0,    g_base, 0.7*g_base, 0.7*g_base, 0.9*g_base, 0.6*g_base],
                [g_base, 0.0,    0.3*g_base, 0.2*g_base, 0.2*g_base, 0.2*g_base],
                [0.7*g_base, 0.3*g_base, 0.0, 0.5*g_base, 0.2*g_base, 0.4*g_base],
                [0.7*g_base, 0.2*g_base, 0.5*g_base, 0.0, 0.4*g_base, 0.2*g_base],
                [0.9*g_base, 0.2*g_base, 0.2*g_base, 0.4*g_base, 0.0, 0.2*g_base],
                [0.6*g_base, 0.2*g_base, 0.4*g_base, 0.2*g_base, 0.2*g_base, 0.0],
            ],
            dtype=np.float64,
        )
        self.L = self.G - np.diag(np.sum(self.G, axis=1))

        if domain_randomize:
            self.solar_eff_25c = self.st["solar_cell_eff_25c"] * float(rng.uniform(0.95, 1.03))
            self.r_int_scale = float(rng.uniform(0.90, 1.15))
            self.emissivity = float(rng.uniform(0.50, 0.58))
            self.absorptivity = float(rng.uniform(0.68, 0.80))
        else:
            self.solar_eff_25c = self.st["solar_cell_eff_25c"]
            self.r_int_scale = 1.0
            self.emissivity = 0.54
            self.absorptivity = 0.74

    def step(
        self,
        dt: float,
        env: EnvState,
        dyn: DynamicsState,
        fault: FaultEffects,
        cpu_load_frac: float,
        t_sec: float = 0.0,
    ) -> PowerThermalState:
        r_vec = env.r_eci_km
        inv_r = -1.0 / max(math.sqrt(float(r_vec[0]*r_vec[0] + r_vec[1]*r_vec[1] + r_vec[2]*r_vec[2])), 1e-9)
        sun_b = dyn.r_bi @ env.sun_eci
        nadir_b = dyn.r_bi @ (r_vec * inv_r)

        # 1. 6-face solar + albedo irradiance & temperature-coupled efficiency (Cold Panel Surge!)
        s0 = SOLAR_CONST_W_M2 * (1.0 - env.eclipse)
        qa = env.q_albedo_W_m2
        sx, sy, sz = float(sun_b[0]), float(sun_b[1]), float(sun_b[2])
        nx, ny, nz = float(nadir_b[0]), float(nadir_b[1]), float(nadir_b[2])
        f0 = s0 * (sx if sx > 0.0 else 0.0) + qa * (nx if nx > 0.0 else 0.0)
        f1 = s0 * (-sx if sx < 0.0 else 0.0) + qa * (-nx if nx < 0.0 else 0.0)
        f2 = s0 * (sy if sy > 0.0 else 0.0) + qa * (ny if ny > 0.0 else 0.0)
        f3 = s0 * (-sy if sy < 0.0 else 0.0) + qa * (-ny if ny < 0.0 else 0.0)
        f4 = s0 * (sz if sz > 0.0 else 0.0) + qa * (nz if nz > 0.0 else 0.0)
        f5 = s0 * (-sz if sz < 0.0 else 0.0) + qa * (-nz if nz < 0.0 else 0.0)

        # Silicon / GaAs temperature coefficient: cold panels exiting eclipse produce higher output
        temp_factor = min(max(1.0 - 0.0045 * (float(self.temps_C[0]) - 25.0), 0.70), 1.32)
        eta_eff = self.solar_eff_25c * temp_factor * self.st["solar_packing_factor"] * fault.solar_degrad_factor
        fa = self.face_areas
        sm = self.solar_mask
        a_f_sum = (
            f0 * float(fa[0]) + f1 * float(fa[1]) + f2 * float(fa[2])
            + f3 * float(fa[3]) + f4 * float(fa[4]) + f5 * float(fa[5])
        )
        p_solar_raw_W = (
            f0 * float(fa[0]) * float(sm[0]) + f1 * float(fa[1]) * float(sm[1])
            + f2 * float(fa[2]) * float(sm[2]) + f3 * float(fa[3]) * float(sm[3])
            + f4 * float(fa[4]) * float(sm[4]) + f5 * float(fa[5]) * float(sm[5])
        ) * eta_eff
        charger_spec = self.specs["charger"]
        p_solar_W = p_solar_raw_W * charger_spec.efficiency * charger_spec.mppt_track_eff
        p_charger_loss_W = max(0.0, p_solar_raw_W - p_solar_W)

        # 2. Subsystem currents from official datasheet specs
        obc_spec = self.specs["obc_mcu"]
        adcs_spec = self.specs["adcs_mcu"]
        imu_spec = self.specs["imu"]
        mag_spec = self.specs["magnetometer"]
        sun_spec = self.specs["sun_sensor"]
        pwr_spec = self.specs["power_sensor"]
        tmp_spec = self.specs["temp_sensor"]
        rw_spec = self.specs["reaction_wheels"]
        mtq_spec = self.specs["magnetorquers"]
        gps_spec = self.specs["gps"]
        comms_spec = self.specs["comms"]
        batt_spec = self.specs["battery"]
        reg3_spec = self.specs["reg_3v3"]
        reg5_spec = self.specs["reg_5v0"]
        payload_spec = self.specs["payload"]
        adc_spec = self.specs["adc_interface"]
        heater_spec = self.specs["heater"]

        # OBC current: MCU run/sleep blend + 1-wire/I2C sensors
        i_obc_mA = (
            obc_spec.sleep_current_mA + cpu_load_frac * (obc_spec.run_current_mA - obc_spec.sleep_current_mA)
            + pwr_spec.current_mA * 2.0 + tmp_spec.current_mA * 4.0
        )
        # ADCS current: ADCS MCU + IMU + Magnetometer + Sun Sensors
        adcs_act = 0.35 if dyn.mode == 3 else (0.90 if dyn.mode == 2 else 0.65)
        i_adcs_mA = (
            adcs_spec.sleep_current_mA + adcs_act * (adcs_spec.run_current_mA - adcs_spec.sleep_current_mA)
            + imu_spec.current_mA + mag_spec.current_mA + sun_spec.current_mA_total
        )
        if fault.adcs_mcu_freeze:
            i_adcs_mA = adcs_spec.sleep_current_mA * 0.6

        # GPS current
        if gps_spec.enabled:
            gps_locked = (not fault.gps_spoof) and (env.rad_idx <= gps_spec.max_rad_idx) and (float(np.linalg.norm(dyn.omega_b_rad_s)) <= gps_spec.max_omega_rad_s)
            i_gps_mA = gps_spec.track_current_mA if gps_locked else gps_spec.acq_current_mA
        else:
            i_gps_mA = 0.0

        # Comms current: TX burst over ground station, RX otherwise, sleep in eclipse low power
        if comms_spec.enabled:
            if env.gs_in_view and dyn.mode != 0:
                i_comms_mA = comms_spec.tx_current_mA
            elif dyn.mode == 3:
                i_comms_mA = comms_spec.sleep_current_mA + 2.0
            else:
                i_comms_mA = comms_spec.rx_current_mA
            i_comms_mA += fault.comms_pa_extra_mA
        else:
            i_comms_mA = 0.0

        # Reaction wheel current (Coulomb + viscous + torque constant + stall load)
        if rw_spec.enabled:
            abs_rpm = np.abs(dyn.rw_rpm)
            abs_mNm = np.abs(dyn.rw_torque_Nm) * 1e3
            i_rw_axes = (
                rw_spec.coulomb_mA * np.tanh(abs_rpm / 60.0 + 0.15)
                + rw_spec.viscous_mA_per_rpm * abs_rpm
                + rw_spec.torque_const_mA_per_mNm * abs_mNm
            )
            if fault.rw_stall_axis is not None:
                i_rw_axes[fault.rw_stall_axis] += 420.0 * max(0.3, fault.severity)
            i_rw_mA = float(np.sum(i_rw_axes))
        else:
            i_rw_mA = 0.0

        # Magnetorquer coil current (copper resistance rises with temperature, short multiplies current)
        if mtq_spec.enabled:
            r_cu = mtq_spec.resistance_25c_ohm * (1.0 + mtq_spec.alpha_cu_per_C * (self.temps_C[4] - 25.0))
            frac_drive = np.abs(dyn.mtq_dipole_Am2) / max(mtq_spec.max_dipole_Am2, 1e-6)
            v_mtq = mtq_spec.supply_v_V
            i_coil_max_mA = (v_mtq / max(r_cu, 1.0)) * 1000.0
            i_mtq_axes = frac_drive * i_coil_max_mA
            if fault.mtq_open_axis is not None:
                i_mtq_axes[fault.mtq_open_axis] = 0.0
            if fault.mtq_short_axis is not None:
                i_mtq_axes[fault.mtq_short_axis] = i_coil_max_mA * 2.8
            i_mtq_mA = mtq_spec.driver_quiescent_mA + float(np.sum(i_mtq_axes))
        else:
            i_mtq_mA = 0.0

        # Payload current & heat
        if payload_spec.enabled:
            i_payload_mA = (payload_spec.active_current_mA if dyn.mode == 2 else payload_spec.idle_current_mA) + fault.payload_extra_mA
        else:
            i_payload_mA = 0.0

        # Hysteresis Battery Survival Heater
        if heater_spec.enabled:
            if fault.heater_stuck_on or self.temps_C[1] < heater_spec.on_temp_C:
                self.heater_on = True
            elif self.temps_C[1] > heater_spec.off_temp_C:
                self.heater_on = False
            heater_W = heater_spec.power_W if self.heater_on else 0.0
            i_heater_mA = (heater_W / max(heater_spec.supply_v_V, 3.3)) * 1000.0
        else:
            self.heater_on = False
            heater_W = 0.0
            i_heater_mA = 0.0

        # Deployment Burn-Wire 3-second pulse
        i_burnwire_mA = 1400.0 if (self.deploy_burnwire_s is not None and self.deploy_burnwire_s <= t_sec < (self.deploy_burnwire_s + 3.0)) else 0.0

        # Group rail loads
        mux_mA = 0.4 if self.topology.i2c_mux.upper() == "TCA9548A" else 0.0
        i_3v3_load_mA = (
            i_obc_mA + i_adcs_mA + i_gps_mA + i_comms_mA
            + adc_spec.current_mA + charger_spec.quiescent_mA + mux_mA
            + (i_payload_mA if (payload_spec.enabled and payload_spec.supply_v_V < 4.5) else 0.0)
        )
        i_5v0_load_mA = (
            (pwr_spec.current_mA if pwr_spec.supply_v_V >= 4.5 else 0.0)
            + (rw_spec.supply_v_V >= 4.5 and rw_spec.supply_v_V < 6.0) * i_rw_mA
            + (mtq_spec.supply_v_V >= 4.5 and mtq_spec.supply_v_V < 6.0) * i_mtq_mA
            + (i_payload_mA if (payload_spec.enabled and payload_spec.supply_v_V >= 4.5) else 0.0)
            + (i_heater_mA if (heater_spec.enabled and heater_spec.supply_v_V < 6.0) else 0.0)
        )
        i_vbat_act_mA = (
            (rw_spec.supply_v_V >= 6.0) * i_rw_mA
            + (mtq_spec.supply_v_V >= 6.0) * i_mtq_mA
            + (i_heater_mA if (heater_spec.enabled and heater_spec.supply_v_V >= 6.0) else 0.0)
            + i_burnwire_mA
        )

        # 3. Battery & Regulator coupling
        ocv_V = batt_spec.cells_series * _liion_cell_ocv(self.soc)
        r_int_ohm = (
            batt_spec.r_int_25c_ohm
            * self.r_int_scale
            * math.exp(0.035 * max(0.0, 25.0 - self.temps_C[1]))
            * fault.batt_r_int_mult
        )

        p_3v3_W = 3.3 * (i_3v3_load_mA * 1e-3) / max(reg3_spec.efficiency, 0.3)
        p_5v0_W = 5.0 * (i_5v0_load_mA * 1e-3) / max(reg5_spec.efficiency, 0.3)
        p_act_W = ocv_V * (i_vbat_act_mA * 1e-3)
        p_load_tot_W = p_3v3_W + p_5v0_W + p_act_W + 0.025

        # Cold battery charging protection cutoff + MPPT charge current limit
        cold_charge_block = (self.temps_C[1] < batt_spec.charge_temp_min_C) or fault.force_charge_cutoff
        cmd_charge_en = 0.0 if (cold_charge_block or self.soc >= 0.995) else 1.0
        max_chg_W = ocv_V * (charger_spec.max_charge_mA * 1e-3)
        p_solar_used_W = min(p_solar_W, p_load_tot_W + max_chg_W) if cmd_charge_en > 0.5 else min(p_solar_W, p_load_tot_W)

        p_net_batt_W = p_solar_used_W - p_load_tot_W
        i_batt_A = p_net_batt_W / max(ocv_V, 4.5)
        v_raw = ocv_V + i_batt_A * r_int_ohm
        v_max_hi = batt_spec.v_max_V + 0.3
        v_batt_V = 3.5 if v_raw < 3.5 else (v_max_hi if v_raw > v_max_hi else float(v_raw))

        # Update Battery SoC via Coulomb counting
        s_raw = self.soc + (i_batt_A * dt) / (batt_spec.capacity_Ah * 3600.0)
        self.soc = 0.02 if s_raw < 0.02 else (1.0 if s_raw > 1.0 else float(s_raw))

        # Regulated rails with load sag, LDO dropout, ground bounce, and brownout faults
        i_act_A = (i_rw_mA + i_mtq_mA) * 1e-3
        ground_bounce_V = self.topology.ground_bounce_ohm * i_act_A
        v_5v0_V = 5.0 - reg5_spec.load_reg_V_per_A * (i_5v0_load_mA * 1e-3) - 0.5 * ground_bounce_V - fault.rail_5v0_droop_V
        if reg5_spec.is_linear_ldo or v_batt_V < (5.0 + reg5_spec.dropout_V):
            v_5v0_V = min(v_5v0_V, max(0.0, v_batt_V - reg5_spec.dropout_V))
        v_3v3_V = 3.3 - reg3_spec.load_reg_V_per_A * (i_3v3_load_mA * 1e-3) - ground_bounce_V - fault.rail_3v3_droop_V
        if reg3_spec.is_linear_ldo or v_batt_V < (3.3 + reg3_spec.dropout_V):
            v_3v3_V = min(v_3v3_V, max(0.0, v_batt_V - reg3_spec.dropout_V))
        v_5v0_V = 0.0 if v_5v0_V < 0.0 else (5.5 if v_5v0_V > 5.5 else float(v_5v0_V))
        v_3v3_V = 0.0 if v_3v3_V < 0.0 else (3.6 if v_3v3_V > 3.6 else float(v_3v3_V))

        if p_solar_raw_W > 0.02:
            v_temp = 1.0 - 0.0033 * (float(self.temps_C[0]) - 25.0)
            v_sol_raw = 8.8 * v_temp * (0.4 + 0.6 * min(1.0, p_solar_raw_W / 3.0)) * (0.5 + 0.5 * fault.solar_degrad_factor)
            v_solar_V = 0.2 if v_sol_raw < 0.2 else (12.5 if v_sol_raw > 12.5 else float(v_sol_raw))
        else:
            v_solar_V = 0.05

        i_solar_mA = (p_solar_W / max(v_solar_V, 3.0)) * 1000.0 if p_solar_raw_W > 0.02 else 0.0
        i_load_total_mA = (p_load_tot_W / max(v_batt_V, 5.0)) * 1000.0

        # 4. 6-Node Coupled Radiative + Conductive Thermal Integration
        q_abs_sun_W = a_f_sum * self.absorptivity - p_solar_used_W
        q_abs_ir_W = env.q_ir_W_m2 * self.emissivity * (0.35 * self.total_area)

        p_payload_heat_W = (payload_spec.supply_v_V * (i_payload_mA * 1e-3) * payload_spec.heat_fraction) if payload_spec.enabled else 0.0
        p_act_only_W = ocv_V * (max(0.0, i_vbat_act_mA - i_burnwire_mA - (i_heater_mA if heater_spec.supply_v_V >= 6.0 else 0.0)) * 1e-3)

        reg_loss_W = max(0.0, (p_3v3_W - 3.3 * i_3v3_load_mA * 1e-3) + (p_5v0_W - 5.0 * i_5v0_load_mA * 1e-3))
        p_int = np.array(
            [
                0.05 + ocv_V * (i_burnwire_mA * 1e-3) * 0.4,
                (i_batt_A ** 2) * r_int_ohm + reg_loss_W + p_charger_loss_W + heater_W,
                3.3 * (i_obc_mA * 1e-3) + 0.05,
                3.3 * (i_adcs_mA * 1e-3) + 0.03,
                max(0.0, p_act_only_W),
                3.3 * (i_comms_mA * 1e-3) + p_payload_heat_W,
            ],
            dtype=np.float64,
        )
        if fault.thermal_extra_heat_W > 0.0:
            p_int[fault.thermal_target_node] += fault.thermal_extra_heat_W

        n_sub = max(1, int(math.ceil(dt / 2.0)))
        h = dt / n_sub
        inv_c = 1.0 / self.capacitance_J_K
        is_flatsat = env.alt_km < 5.0
        if is_flatsat:
            # Lab convective cooling at ~24 C ambient bench temperature
            h_lab = 0.22
            for _ in range(n_sub):
                k1 = p_int + (self.L @ self.temps_C)
                k1[0] += -h_lab * (float(self.temps_C[0]) - 24.0)
                t_mid = self.temps_C + 0.5 * h * (k1 * inv_c)
                k2 = p_int + (self.L @ t_mid)
                k2[0] += -h_lab * (float(t_mid[0]) - 24.0)
                self.temps_C = np.clip(self.temps_C + h * (k2 * inv_c), -40.0, 150.0)
        else:
            rad_k = self.emissivity * SIGMA_SB * self.total_area
            q_in_0 = max(0.0, q_abs_sun_W) + q_abs_ir_W
            for _ in range(n_sub):
                t0_k = max(float(self.temps_C[0]) + 273.15, 50.0)
                q_ext0 = q_in_0 - rad_k * (t0_k * t0_k * t0_k * t0_k)
                k1 = p_int + (self.L @ self.temps_C)
                k1[0] += q_ext0
                k1 = k1 * inv_c
                t_mid = self.temps_C + 0.5 * h * k1
                t0_mid = max(float(t_mid[0]) + 273.15, 50.0)
                k2 = p_int + (self.L @ t_mid)
                k2[0] += q_in_0 - rad_k * (t0_mid * t0_mid * t0_mid * t0_mid)
                self.temps_C = np.clip(self.temps_C + h * (k2 * inv_c), -80.0, 180.0)

        return PowerThermalState(
            v_batt_V=v_batt_V,
            i_batt_mA=float(i_batt_A * 1000.0),
            i_solar_mA=float(i_solar_mA),
            v_solar_V=float(v_solar_V),
            p_solar_W=float(p_solar_W),
            i_load_total_mA=float(i_load_total_mA),
            v_3v3_V=v_3v3_V,
            v_5v0_V=v_5v0_V,
            soc=self.soc,
            cmd_charge_en=cmd_charge_en,
            r_int_ohm=float(r_int_ohm),
            i_obc_mA=float(i_obc_mA),
            i_adcs_mA=float(i_adcs_mA),
            i_rw_mA=float(i_rw_mA),
            i_mtq_mA=float(i_mtq_mA),
            i_comms_mA=float(i_comms_mA),
            i_gps_mA=float(i_gps_mA),
            i_payload_mA=float(i_payload_mA),
            i_burnwire_mA=float(i_burnwire_mA),
            heater_on=1.0 if self.heater_on else 0.0,
            temps_C=self.temps_C.copy(),
        )
