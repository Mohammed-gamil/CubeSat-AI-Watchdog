"""End-to-end CubeSat Orbital Digital Twin orchestrator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple
import numpy as np

from .buses import BusController
from .config import MissionConfig
from .dynamics import AttitudeDynamics
from .environment import OrbitalEnvironment
from .faults import FaultManager
from .power_thermal import PowerThermalSystem
from .sensors import SensorSuite

SUBSYSTEM_CHANNELS: Dict[str, Tuple[str, ...]] = {
    "EPS": ("v_batt_V", "i_batt_mA", "v_3v3_V", "v_5v0_V", "i_solar_mA", "v_solar_V", "i_load_total_mA", "cmd_charge_en"),
    "ADCS": ("gyro_x_dps", "gyro_y_dps", "gyro_z_dps", "mag_x_uT", "mag_y_uT", "mag_z_uT", "rw_rpm_norm", "i_rw_mA"),
    "THM": ("t_chassis_C", "t_batt_C", "t_obc_C", "t_adcs_C", "t_rw_C", "t_comms_C", "heater_on", "sun_intensity_norm"),
    "OBC": ("obc_loop_util_pct", "obc_i_mA", "adcs_hb_delta", "adcs_link_ok", "i_payload_mA", "comms_i_mA", "delta_i2c_err", "cmd_mode"),
}


@dataclass
class SimulationResult:
    mission_name: str
    sampling_hz: float
    t_sec: np.ndarray            # [T]
    telemetry_32: np.ndarray     # [T, 32] = EPS(8) | ADCS(8) | THM(8) | OBC(8)
    c_orb: np.ndarray            # [T, 10] continuous orbital context
    fault_labels: np.ndarray     # [T] int32 FaultType ID
    fault_subsys: np.ndarray     # [T] int32 FaultSubsystem ID
    datasheet_limits: np.ndarray # [32, 2] physical [min, max] from BOM datasheets
    ground_truth: Dict[str, np.ndarray]

    def subsystem_views(self) -> Dict[str, np.ndarray]:
        """Return sliced 8-channel arrays keyed by EPS, ADCS, THM, OBC."""
        return {
            "EPS": self.telemetry_32[:, 0:8],
            "ADCS": self.telemetry_32[:, 8:16],
            "THM": self.telemetry_32[:, 16:24],
            "OBC": self.telemetry_32[:, 24:32],
        }

    def save_npz(self, path: str) -> None:
        flat_gt = {f"gt_{k}": v for k, v in self.ground_truth.items()}
        np.savez_compressed(
            path,
            mission_name=np.array(self.mission_name),
            sampling_hz=np.array(self.sampling_hz, dtype=np.float64),
            t_sec=self.t_sec,
            telemetry_32=self.telemetry_32,
            c_orb=self.c_orb,
            fault_labels=self.fault_labels,
            fault_subsys=self.fault_subsys,
            datasheet_limits=self.datasheet_limits,
            **flat_gt,
        )

    @classmethod
    def load_npz(cls, path: str) -> "SimulationResult":
        d = np.load(path, allow_pickle=False)
        gt = {k[3:]: d[k] for k in d.files if k.startswith("gt_")}
        return cls(
            mission_name=str(d["mission_name"].item()),
            sampling_hz=float(d["sampling_hz"].item()),
            t_sec=d["t_sec"],
            telemetry_32=d["telemetry_32"],
            c_orb=d["c_orb"],
            fault_labels=d["fault_labels"],
            fault_subsys=d["fault_subsys"],
            datasheet_limits=d["datasheet_limits"],
            ground_truth=gt,
        )


def derive_datasheet_limits(specs: Dict[str, Any]) -> np.ndarray:
    """Derive exact physical [min, max] telemetry guard limits from BOM datasheets."""
    batt = specs["battery"]
    imu = specs["imu"]
    mag = specs["magnetometer"]
    pwr = specs["power_sensor"]
    tmp = specs["temp_sensor"]

    limits = np.array(
        [
            # EPS (0..7)
            [batt.v_min_V - 0.3, batt.v_max_V + 0.3],
            [-pwr.i_max_mA, pwr.i_max_mA],
            [2.95, 3.60],
            [4.50, 5.45],
            [0.0, 2500.0],
            [0.0, 14.0],
            [10.0, pwr.i_max_mA],
            [-0.1, 1.1],
            # ADCS (8..15)
            [-imu.gyro_fsr_dps, imu.gyro_fsr_dps],
            [-imu.gyro_fsr_dps, imu.gyro_fsr_dps],
            [-imu.gyro_fsr_dps, imu.gyro_fsr_dps],
            [-mag.range_uT, mag.range_uT],
            [-mag.range_uT, mag.range_uT],
            [-mag.range_uT, mag.range_uT],
            [0.0, 1.05],
            [0.0, 2000.0],
            # THM (16..23)
            [tmp.temp_min_C, tmp.temp_max_C],
            [batt.discharge_temp_min_C, batt.discharge_temp_max_C],
            [specs["obc_mcu"].temp_min_C, specs["obc_mcu"].temp_max_C],
            [specs["adcs_mcu"].temp_min_C, specs["adcs_mcu"].temp_max_C],
            [-40.0, 95.0],
            [-40.0, 95.0],
            [-0.1, 1.1],
            [0.0, 1.8],
            # OBC (24..31)
            [0.0, 100.0],
            [0.0, 400.0],
            [0.0, 10.0],
            [-0.1, 1.1],
            [0.0, 1500.0],
            [0.0, 400.0],
            [0.0, 10.0],
            [-0.1, 4.0],
        ],
        dtype=np.float32,
    )
    return limits


class CubeSatSimulator:
    """Runs time-stepped coupled orbital, attitude, thermal, power, and bus simulation."""

    def __init__(self, cfg: MissionConfig):
        cfg.validate()
        self.cfg = cfg
        self.specs = cfg.bom.resolve_specs()
        self.rng = np.random.default_rng(cfg.seed)

        self.env = OrbitalEnvironment(
            cfg.orbit,
            gs_lat_deg=cfg.ground_station_lat_deg,
            gs_lon_deg=cfg.ground_station_lon_deg,
            environment_mode=cfg.environment_mode,
        )
        self.dyn = AttitudeDynamics(
            cfg.structure,
            self.specs["reaction_wheels"],
            self.specs["magnetorquers"],
            self.rng,
            domain_randomize=cfg.domain_randomize,
            initial_tipoff_dps=cfg.initial_tipoff_dps,
        )
        self.pt = PowerThermalSystem(
            cfg.structure,
            self.specs,
            cfg.topology,
            self.rng,
            domain_randomize=cfg.domain_randomize,
            deploy_burnwire_s=cfg.deploy_burnwire_s,
        )
        self.sensors = SensorSuite(
            self.specs,
            cfg.sampling_hz,
            self.rng,
            domain_randomize=cfg.domain_randomize,
        )
        self.buses = BusController(
            cfg.topology,
            self.specs["obc_mcu"],
            self.specs["adcs_mcu"],
            self.rng,
            adc_interface=self.specs["adc_interface"],
        )
        self.fault_mgr = FaultManager(cfg.faults)
        self.datasheet_limits = derive_datasheet_limits(self.specs)

    def run(self) -> SimulationResult:
        dt = 1.0 / self.cfg.sampling_hz
        n_steps = int(round(self.cfg.duration_hours * 3600.0 * self.cfg.sampling_hz))
        self.env.precompute_trajectory(n_steps, dt)
        inc_norm = (self.cfg.orbit.inc_deg / 98.0)

        t_sec = np.arange(n_steps, dtype=np.float32) * float(dt)
        telem = np.zeros((n_steps, 32), dtype=np.float32)
        c_orb = np.zeros((n_steps, 10), dtype=np.float32)
        fault_labels = np.zeros(n_steps, dtype=np.int32)
        fault_subsys = np.zeros(n_steps, dtype=np.int32)

        # Ground truth telemetry buffers for physics verification
        gt_b_body = np.zeros((n_steps, 3), dtype=np.float64)
        gt_b_ned = np.zeros((n_steps, 3), dtype=np.float64)
        gt_q_bi = np.zeros((n_steps, 4), dtype=np.float64)
        gt_omega_dps = np.zeros((n_steps, 3), dtype=np.float64)
        gt_temps_C = np.zeros((n_steps, 6), dtype=np.float64)
        gt_p_solar = np.zeros(n_steps, dtype=np.float64)
        gt_r_int = np.zeros(n_steps, dtype=np.float64)
        gt_beta_deg = np.zeros(n_steps, dtype=np.float64)
        gt_alt_km = np.zeros(n_steps, dtype=np.float64)
        gt_eclipse = np.zeros(n_steps, dtype=np.float64)
        gt_lat_deg = np.zeros(n_steps, dtype=np.float64)
        gt_lon_deg = np.zeros(n_steps, dtype=np.float64)
        gt_pointing_err_deg = np.zeros(n_steps, dtype=np.float64)
        gt_heater_on = np.zeros(n_steps, dtype=np.float64)
        gt_i_payload_mA = np.zeros(n_steps, dtype=np.float64)
        gt_i_burnwire_mA = np.zeros(n_steps, dtype=np.float64)
        gt_gps_fix = np.zeros(n_steps, dtype=np.float64)
        gt_soc_true = np.zeros(n_steps, dtype=np.float64)

        topo = self.cfg.topology

        for i in range(n_steps):
            ti = float(i * dt)
            f_eff = self.fault_mgr.evaluate(ti)
            env_st = self.env.get_precomputed(i)
            dyn_st = self.dyn.step(dt, env_st, f_eff)

            cpu_load_frac = min(0.95, 0.25 + 0.35 * (dyn_st.mode == 2) + 0.12 * env_st.rad_idx + float(self.rng.normal(0.0, 0.02)))
            cpu_load_frac = max(0.08, cpu_load_frac)
            pt_st = self.pt.step(dt, env_st, dyn_st, f_eff, cpu_load_frac, t_sec=ti)

            # Raw sensor measurements + bus controller artifacts (shared lockups, ADC Vref, ADCS->OBC link)
            gyro_raw = self.sensors.read_gyro_dps(dyn_st.omega_b_rad_s, pt_st.temps_C[3], f_eff)
            gyro_bus = self.buses.apply_bus_effects(topo.imu_bus, "imu", gyro_raw, pt_st.v_3v3_V, f_eff)

            mag_raw = self.sensors.read_magnetometer_uT(env_st, dyn_st, pt_st.temps_C[3], f_eff)
            mag_bus = self.buses.apply_bus_effects(topo.mag_bus, "mag", mag_raw, pt_st.v_3v3_V, f_eff)

            sun_raw = self.sensors.read_sun_vector_3d(env_st, dyn_st, pt_st.temps_C[0], f_eff)
            sun_bus = self.buses.apply_bus_effects(topo.sun_bus, "sun", sun_raw, pt_st.v_3v3_V, f_eff)

            pwr_raw = self.sensors.read_power_rails(pt_st)
            pwr_vec = np.array(
                [
                    pwr_raw["v_batt_V"],
                    pwr_raw["i_batt_mA"],
                    pwr_raw["v_3v3_V"],
                    pwr_raw["v_5v0_V"],
                    pwr_raw["i_solar_mA"],
                    pwr_raw["v_solar_V"],
                    pwr_raw["i_load_total_mA"],
                    pwr_raw["obc_i_mA"],
                    pwr_raw["comms_i_mA"],
                    pwr_raw["i_rw_mA"],
                    pwr_raw["i_payload_mA"],
                ],
                dtype=np.float64,
            )
            pwr_bus = self.buses.apply_bus_effects(topo.power_bus, "power", pwr_vec, pt_st.v_3v3_V, f_eff)

            temps_raw = self.sensors.read_temps_C(pt_st.temps_C)
            temps_bus = self.buses.apply_bus_effects(topo.temp_bus, "temps", temps_raw, pt_st.v_3v3_V, f_eff)

            rw_norm = self.sensors.read_rw_rpm_norm(dyn_st.rw_rpm)
            adcs_payload = np.concatenate([gyro_bus, mag_bus, [rw_norm, float(pwr_bus[9])]])
            adcs_rx, hb_delta, link_ok, delta_i2c_err = self.buses.transfer_adcs_to_obc(adcs_payload, f_eff, pt_st.v_3v3_V)

            gps_fix = self.sensors.read_gps_fix(env_st, dyn_st, f_eff)
            sun_intensity_norm = float(np.linalg.norm(sun_bus))

            # Assemble 32-channel telemetry: EPS(8) | ADCS(8) | THM(8) | OBC(8)
            row = np.array(
                [
                    # EPS
                    pwr_bus[0], pwr_bus[1], pwr_bus[2], pwr_bus[3],
                    pwr_bus[4], pwr_bus[5], pwr_bus[6], pt_st.cmd_charge_en,
                    # ADCS (as received by OBC)
                    adcs_rx[0], adcs_rx[1], adcs_rx[2], adcs_rx[3],
                    adcs_rx[4], adcs_rx[5], adcs_rx[6], adcs_rx[7],
                    # THM
                    temps_bus[0], temps_bus[1], temps_bus[2], temps_bus[3],
                    temps_bus[4], temps_bus[5], pt_st.heater_on, sun_intensity_norm,
                    # OBC
                    cpu_load_frac * 100.0, pwr_bus[7], hb_delta, link_ok,
                    pwr_bus[10], pwr_bus[8], delta_i2c_err, float(dyn_st.mode),
                ],
                dtype=np.float32,
            )

            # Natural non-fault 1-step SEU glitch in high-radiation regions (SAA / poles)
            if f_eff.active_fault_id == 0 and self.rng.random() < (0.002 * env_st.rad_idx):
                ch_gl = int(self.rng.choice([1, 4, 8, 11, 25]))
                row[ch_gl] += float(self.rng.choice([-1.0, 1.0])) * (0.20 * abs(row[ch_gl]) + 0.5)

            telem[i] = row
            b_igrf_norm_uT = float(np.linalg.norm(env_st.b_ned_uT))
            c_orb[i] = np.array(
                [
                    np.sin(env_st.arg_lat_rad),
                    np.cos(env_st.arg_lat_rad),
                    env_st.eclipse,
                    env_st.eclipse_exit_timer_s / 180.0,
                    env_st.beta_deg / 90.0,
                    (env_st.alt_km - 500.0) / 300.0,
                    inc_norm,
                    env_st.rad_idx,
                    dyn_st.mode / 3.0,
                    b_igrf_norm_uT / 50.0,
                ],
                dtype=np.float32,
            )
            fault_labels[i] = f_eff.active_fault_id
            fault_subsys[i] = f_eff.active_subsystem

            gt_b_body[i] = dyn_st.r_bi @ env_st.b_eci_uT
            gt_b_ned[i] = env_st.b_ned_uT
            gt_q_bi[i] = dyn_st.q_bi
            gt_omega_dps[i] = np.degrees(dyn_st.omega_b_rad_s)
            gt_temps_C[i] = pt_st.temps_C
            gt_p_solar[i] = pt_st.p_solar_W
            gt_r_int[i] = pt_st.r_int_ohm
            gt_beta_deg[i] = env_st.beta_deg
            gt_alt_km[i] = env_st.alt_km
            gt_eclipse[i] = env_st.eclipse
            gt_lat_deg[i] = env_st.lat_deg
            gt_lon_deg[i] = env_st.lon_deg
            gt_pointing_err_deg[i] = dyn_st.pointing_error_deg
            gt_heater_on[i] = pt_st.heater_on
            gt_i_payload_mA[i] = pt_st.i_payload_mA
            gt_i_burnwire_mA[i] = pt_st.i_burnwire_mA
            gt_gps_fix[i] = gps_fix
            gt_soc_true[i] = pt_st.soc

        return SimulationResult(
            mission_name=self.cfg.name,
            sampling_hz=self.cfg.sampling_hz,
            t_sec=t_sec,
            telemetry_32=telem,
            c_orb=c_orb,
            fault_labels=fault_labels,
            fault_subsys=fault_subsys,
            datasheet_limits=self.datasheet_limits,
            ground_truth={
                "b_true_body_uT": gt_b_body,
                "b_ned_uT": gt_b_ned,
                "q_bi": gt_q_bi,
                "omega_true_dps": gt_omega_dps,
                "temps_true_C": gt_temps_C,
                "p_solar_W": gt_p_solar,
                "r_int_ohm": gt_r_int,
                "beta_deg": gt_beta_deg,
                "alt_km": gt_alt_km,
                "eclipse": gt_eclipse,
                "lat_deg": gt_lat_deg,
                "lon_deg": gt_lon_deg,
                "pointing_error_deg": gt_pointing_err_deg,
                "heater_on": gt_heater_on,
                "i_payload_mA": gt_i_payload_mA,
                "i_burnwire_mA": gt_i_burnwire_mA,
                "gps_fix": gt_gps_fix,
                "soc_true": gt_soc_true,
            },
        )
