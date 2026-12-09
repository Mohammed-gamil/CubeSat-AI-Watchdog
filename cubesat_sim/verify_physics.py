"""Automated 9-invariant physics, hardware-coupling, and 16-fault verification."""

from __future__ import annotations

import math
import os
import tempfile
import time
import numpy as np

from .cli import save_dashboard_plot
from .config import FaultEvent, MissionConfig, OrbitConfig
from .environment import MU_SGP4_KM3_S2, RE_KM
from .faults import FaultType
from .presets import build_preset, get_preset_names, random_domain_mission
from .simulator import CubeSatSimulator, SimulationResult


def _verify_all() -> None:
    t_start = time.time()

    # 1, 2, 3, 4a, 5: Simulate Egypt 1U Noon-Midnight SSO for 3.2 hours (~2 full orbits)
    cfg_noon = build_preset("egypt_1u_sso_noon", duration_hours=3.2, sampling_hz=1.0, inject_faults=False, seed=42)
    t0 = time.time()
    res_noon = CubeSatSimulator(cfg_noon).run()
    dt_sim = time.time() - t0
    print(f"[TIMING] 3.2h 1Hz simulation completed in {dt_sim:.2f}s ({res_noon.telemetry_32.shape[0]} steps)")
    assert dt_sim < 30.0, f"Simulation took too long: {dt_sim:.2f}s >= 30s"

    # Invariant 1: Exact IGRF NED -> ECEF -> ECI -> Body orthogonality
    b_body_norm = np.linalg.norm(res_noon.ground_truth["b_true_body_uT"], axis=1)
    b_ned_norm = np.linalg.norm(res_noon.ground_truth["b_ned_uT"], axis=1)
    max_b_err = float(np.max(np.abs(b_body_norm - b_ned_norm)))
    print(f"[CHECK 1] Max | ||B_body|| - ||B_ned|| | = {max_b_err:.3e} uT")
    assert max_b_err < 1e-4, f"IGRF frame transform norm mismatch: {max_b_err}"

    # Invariant 2: Keplerian orbital period from ascending node crossings (lat crosses 0 upward)
    lat = res_noon.ground_truth["lat_deg"]
    asc = np.where((lat[:-1] < 0.0) & (lat[1:] >= 0.0))[0]
    assert len(asc) >= 2, f"Expected >= 2 ascending crossings in 3.2h, got {len(asc)}"
    t_orb_meas = float(res_noon.t_sec[asc[1]] - res_noon.t_sec[asc[0]])
    a_km = RE_KM + cfg_noon.orbit.alt_km
    t_orb_theo = 2.0 * math.pi * math.sqrt((a_km ** 3) / MU_SGP4_KM3_S2)
    per_err = abs(t_orb_meas - t_orb_theo) / t_orb_theo
    print(f"[CHECK 2] Orbital period meas={t_orb_meas:.1f}s vs theo={t_orb_theo:.1f}s (err={per_err*100:.3f}%)")
    assert per_err < 0.005, f"Orbital period error {per_err*100:.3f}% >= 0.5%"

    # Invariant 3: Quaternion unit norm
    q_norm_err = float(np.max(np.abs(np.linalg.norm(res_noon.ground_truth["q_bi"], axis=1) - 1.0)))
    print(f"[CHECK 3] Max | ||q_bi|| - 1.0 | = {q_norm_err:.3e}")
    assert q_norm_err < 1e-6, f"Quaternion drift: {q_norm_err}"

    # Invariant 4: Eclipse physics (Noon vs Dawn-Dusk Beta) + Organic Cold-Panel Surge
    cfg_dawn = build_preset("egypt_3u_imaging_sso_dawn", duration_hours=3.2, sampling_hz=1.0, inject_faults=False, seed=42)
    res_dawn = CubeSatSimulator(cfg_dawn).run()
    ecl_noon_frac = float(np.mean(res_noon.ground_truth["eclipse"] > 0.5))
    ecl_dawn_frac = float(np.mean(res_dawn.ground_truth["eclipse"] > 0.5))
    beta_noon = float(np.mean(np.abs(res_noon.ground_truth["beta_deg"])))
    beta_dawn = float(np.mean(np.abs(res_dawn.ground_truth["beta_deg"])))
    print(f"[CHECK 4a] Noon SSO: beta={beta_noon:.1f} deg, eclipse={ecl_noon_frac*100:.1f}% | Dawn SSO: beta={beta_dawn:.1f} deg, eclipse={ecl_dawn_frac*100:.1f}%")
    assert ecl_noon_frac > 0.25 and ecl_dawn_frac < ecl_noon_frac * 0.5, "Dawn-Dusk should have much less eclipse than Noon SSO"

    # Check Cold-Panel Surge right after first eclipse exit vs mid-sunlit steady temperature
    ecl = res_noon.ground_truth["eclipse"]
    exits = np.where((ecl[:-1] > 0.5) & (ecl[1:] <= 0.5))[0]
    assert len(exits) >= 1, "Expected at least 1 eclipse exit"
    idx_ex = min(len(ecl) - 1, exits[0] + 30)
    idx_warm = min(len(ecl) - 1, idx_ex + 1800)
    t_cold = res_noon.ground_truth["temps_true_C"][idx_ex, 0]
    t_warm = res_noon.ground_truth["temps_true_C"][idx_warm, 0]
    print(f"[CHECK 4b] T_chassis right after eclipse exit = {t_cold:.2f} C vs warm sunlit = {t_warm:.2f} C")
    assert t_cold < t_warm, "Chassis should be colder at eclipse exit, naturally boosting solar efficiency"

    # Invariant 5: Thermal & Battery coupling (eclipse cooling, R_int rises when cold, V_batt drops under discharge)
    in_ecl = ecl > 0.8
    in_sun = ecl < 0.1
    entries = np.where((ecl[:-1] <= 0.5) & (ecl[1:] > 0.5))[0]
    assert len(entries) >= 1 and len(exits) >= 1
    e0_in = entries[0]
    e0_out = exits[exits > e0_in][0]
    t_bat_series = res_noon.ground_truth["temps_true_C"][:, 1]
    r_series = res_noon.ground_truth["r_int_ohm"]
    t_bat_in, t_bat_out = float(t_bat_series[e0_in]), float(t_bat_series[e0_out])
    p25, p75 = float(np.percentile(t_bat_series, 25)), float(np.percentile(t_bat_series, 75))
    r_cold = float(np.mean(r_series[t_bat_series <= p25]))
    r_warm = float(np.mean(r_series[t_bat_series >= p75]))
    v_ecl = float(np.mean(res_noon.telemetry_32[in_ecl, 0]))
    v_sun = float(np.mean(res_noon.telemetry_32[in_sun, 0]))
    print(
        f"[CHECK 5] Eclipse cooling: {t_bat_in:.2f}C -> {t_bat_out:.2f}C | "
        f"R_int(cold q25)={r_cold*1e3:.1f}mOhm > R_int(warm q75)={r_warm*1e3:.1f}mOhm | "
        f"V_ecl={v_ecl:.3f}V < V_sun={v_sun:.3f}V"
    )
    assert t_bat_out < t_bat_in and r_cold > r_warm and v_ecl < v_sun

    # Invariant 6 & 7: Shared I2C1 lockup + Dual-STM32 freeze from example_mission.yaml
    yaml_path = os.path.join(os.path.dirname(__file__), "example_mission.yaml")
    cfg_yaml = MissionConfig.from_yaml(yaml_path)
    res_yaml = CubeSatSimulator(cfg_yaml).run()

    # Check I2C1 lockup [3620..3760] freezes IMU+Mag (on I2C1) while Sun ADC1 (ch 23) still varies, and delta_i2c_err stays bounded
    sl_i2c = slice(3620, 3760)
    gyro_ptp_i2c = float(np.max(np.ptp(res_yaml.telemetry_32[sl_i2c, 8:11], axis=0)))
    mag_ptp_i2c = float(np.max(np.ptp(res_yaml.telemetry_32[sl_i2c, 11:14], axis=0)))
    sun_std_adc = float(np.std(res_yaml.telemetry_32[sl_i2c, 23], dtype=np.float64))
    err_during_lock = float(np.mean(res_yaml.telemetry_32[sl_i2c, 30]))
    err_after_lock = float(np.max(res_yaml.telemetry_32[3800:3900, 30]))
    print(
        f"[CHECK 6] I2C1 lockup ptp: gyro={gyro_ptp_i2c:.5f}, mag={mag_ptp_i2c:.5f} (frozen) | "
        f"ADC1 sun std={sun_std_adc:.5f} | delta_i2c_err: lock={err_during_lock:.1f}, post={err_after_lock:.1f}"
    )
    assert gyro_ptp_i2c < 1e-6 and mag_ptp_i2c < 1e-6 and sun_std_adc > 1e-4
    assert 1.0 <= err_during_lock <= 10.0 and err_after_lock == 0.0

    # Check Dual-STM32 freeze [7220..7330] zeroes adcs_hb_delta (ch 26) & adcs_link_ok (ch 27)
    sl_mcu = slice(7220, 7330)
    hb_max = float(np.max(res_yaml.telemetry_32[sl_mcu, 26]))
    link_max = float(np.max(res_yaml.telemetry_32[sl_mcu, 27]))
    print(f"[CHECK 7] ADCS MCU Freeze: max(hb_delta)={hb_max}, max(link_ok)={link_max}")
    assert hb_max == 0.0 and link_max == 0.0

    # Invariant 8: Verify ALL 16 Fault Modes produce finite telemetry and distinct signatures vs nominal
    cfg_nom_short = build_preset("egypt_2u_dual_stm32_iss", duration_hours=0.15, sampling_hz=1.0, inject_faults=False, seed=99)
    cfg_nom_short.domain_randomize = False
    cfg_nom_short.topology.adcs_obc_drop_rate = 0.0
    res_base = CubeSatSimulator(cfg_nom_short).run()

    for ft in FaultType:
        if ft == FaultType.NOMINAL:
            continue
        cfg_f = build_preset("egypt_2u_dual_stm32_iss", duration_hours=0.15, sampling_hz=1.0, inject_faults=False, seed=99)
        cfg_f.domain_randomize = False
        cfg_f.topology.adcs_obc_drop_rate = 0.0
        tgt = "I2C1" if ft == FaultType.SENSOR_FLATLINE_I2C_LOCKUP else None
        if ft == FaultType.I2C_MUX_CHANNEL_FREEZE:
            cfg_f.topology.i2c_mux = "TCA9548A"
        cfg_f.faults = [FaultEvent(fault_type=ft.name, start_s=200.0, duration_s=200.0, severity=1.0, onset="abrupt", target_axis_or_bus=tgt)]
        res_f = CubeSatSimulator(cfg_f).run()
        assert np.all(np.isfinite(res_f.telemetry_32)), f"Non-finite values in fault {ft.name}"
        diff = np.max(np.abs(res_f.telemetry_32[220:390] - res_base.telemetry_32[220:390]))
        assert diff > 1e-3, f"Fault {ft.name} had no detectable impact (max_diff={diff})"
        if ft == FaultType.SOLAR_CELL_DEGRADATION:
            assert np.allclose(res_f.c_orb, res_base.c_orb, atol=0.0), "c_orb must have zero fault leakage!"
    print(f"[CHECK 8 / 13] All {len(FaultType) - 1} fault modes + zero-leakage c_orb check passed!")

    # Invariant 9: YAML + NPZ round-trip + all presets + random_domain_mission + Dashboard plot
    for pname in get_preset_names():
        c = build_preset(pname, duration_hours=0.1, sampling_hz=1.0, inject_faults=False, seed=7)
        r = CubeSatSimulator(c).run()
        assert np.all(np.isfinite(r.telemetry_32)) and np.all(np.isfinite(r.c_orb))

    c_rand = random_domain_mission(seed=123, duration_hours=0.1, sampling_hz=1.0, inject_faults=True)
    r_rand = CubeSatSimulator(c_rand).run()
    assert np.all(np.isfinite(r_rand.telemetry_32))

    with tempfile.TemporaryDirectory() as tmpd:
        y2 = os.path.join(tmpd, "rt.yaml")
        n2 = os.path.join(tmpd, "rt.npz")
        cfg_yaml.to_yaml(y2)
        cfg_rt = MissionConfig.from_yaml(y2)
        assert cfg_rt.bom.imu == cfg_yaml.bom.imu and len(cfg_rt.faults) == len(cfg_yaml.faults)
        res_yaml.save_npz(n2)
        res_loaded = SimulationResult.load_npz(n2)
        assert np.allclose(res_loaded.telemetry_32, res_yaml.telemetry_32)

    plot_path = os.path.join(os.path.dirname(__file__), "verification_dashboard.png")
    save_dashboard_plot(res_yaml, plot_path)
    assert os.path.exists(plot_path)
    print(f"[CHECK 9] All {len(get_preset_names())} presets, random domain sampler, YAML/NPZ round-trip, and dashboard plot verified!")

    # Invariant 10: Zero-Code Custom Component YAML Plugin Loading
    custom_yaml = os.path.join(os.path.dirname(__file__), "custom_components_example.yaml")
    cfg_custom = MissionConfig.from_yaml(custom_yaml)
    res_custom = CubeSatSimulator(cfg_custom).run()
    assert cfg_custom.bom.imu == "LSM6DS3_CUSTOM" and cfg_custom.bom.payload == "CAM_THERMAL_IR_MINI"
    assert np.all(np.isfinite(res_custom.telemetry_32))
    print("[CHECK 10] Custom component YAML plugin (LSM6DS3_CUSTOM + CAM_THERMAL_IR_MINI) loaded & simulated cleanly!")

    # Invariant 11: Burn-Wire pulse + Payload + Hysteresis Survival Heater
    assert np.allclose(res_custom.ground_truth["i_burnwire_mA"][30:33], 1400.0)
    assert np.allclose(res_custom.ground_truth["i_burnwire_mA"][40:60], 0.0)
    # Check payload overcurrent jump during [300..420]
    p_before = float(np.mean(res_custom.ground_truth["i_payload_mA"][200:250]))
    p_fault = float(np.mean(res_custom.ground_truth["i_payload_mA"][320:380]))
    assert p_fault > p_before + 400.0
    # Cold start battery (< 5C) forces heater ON cleanly
    cfg_heater = build_preset("egypt_1u_sso_noon", duration_hours=0.1, sampling_hz=1.0, seed=11)
    sim_h = CubeSatSimulator(cfg_heater)
    sim_h.pt.temps_C[1] = 2.0
    res_h = sim_h.run()
    assert float(res_h.ground_truth["heater_on"][0]) == 1.0
    print(f"[CHECK 11] Burn-wire 1.4A pulse, Payload current ({p_before:.1f} -> {p_fault:.1f}mA), & Survival Heater ON at 2C verified!")

    # Invariant 12: FLATSAT_CAIRO bench mode
    cfg_fs = build_preset("egypt_2u_flatsat_cairo", duration_hours=0.2, sampling_hz=1.0, seed=42)
    res_fs = CubeSatSimulator(cfg_fs).run()
    b_fs_norm = np.linalg.norm(res_fs.ground_truth["b_ned_uT"], axis=1)
    b_fs_mean, b_fs_std = float(np.mean(b_fs_norm)), float(np.std(b_fs_norm))
    assert 38.0 <= b_fs_mean <= 48.0 and b_fs_std < 1e-4
    assert float(np.max(res_fs.c_orb[:, 7])) == 0.0  # rad_idx == 0 in lab
    t_fs_min, t_fs_max = float(np.min(res_fs.ground_truth["temps_true_C"])), float(np.max(res_fs.ground_truth["temps_true_C"]))
    assert 16.0 <= t_fs_min and t_fs_max <= 50.0
    assert np.all(np.isfinite(res_fs.ground_truth["pointing_error_deg"]))
    print(f"[CHECK 12] FLATSAT_CAIRO: |B|={b_fs_mean:.2f}uT (std={b_fs_std:.2e}), lab temps=[{t_fs_min:.1f}, {t_fs_max:.1f}]C, total runtime={time.time()-t_start:.2f}s!")


if __name__ == "__main__":
    _verify_all()
