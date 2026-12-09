# `cubesat_sim` — Modular CubeSat Orbital Digital Twin

Open, datasheet-grounded CubeSat flight telemetry generator built for LEO missions, Dual-STM32 (`OBC <-> ADCS`) avionics, Egyptian-market COTS hardware, and Zero-Shot FDIR benchmarking.

## 1. Key Capabilities
- **Exact Orbital Mechanics (`environment.py`):** SGP4 (`sgp4_array`), IGRF-13/14 geomagnetic field (`ppigrf`) with exact `NED -> ECEF -> ECI -> Body` orthogonal transforms, smooth Umbra + Penumbra eclipse, Beta angle, Earth Albedo/IR fluxes, US76 atmospheric density, SAA/polar radiation index, plus **`FLATSAT_CAIRO` / `FLATSAT_CUSTOM` lab bench mode**.
- **RK4 Rigid-Body Attitude (`dynamics.py`):** Gravity-gradient, residual magnetic dipole, and aerodynamic drag torques, configurable launch tip-off rate (`initial_tipoff_dps`), `B-dot` detumbling, `PD + Reaction Wheels + Magnetorquer Momentum Dumping`, and continuous `pointing_error_deg`.
- **Coupled EPS & 6-Node Thermal (`power_thermal.py`):** 6-face solar cells with organic cold-panel efficiency surge, MPPT/Boost chargers (`CN3791`, `SPV1040`, `TP4056+XL6009`), hysteresis Battery Survival Heater, Payload draw (`ESP32-CAM`, `RPi Zero 2W`, `Radiation Dosimeter`), 3-second `1.4A` antenna burn-wire pulse, Li-Ion `OCV(SoC)` + $R_{\text{int}}(T)$ + cold charge cutoff, Buck/LDO droop & ground bounce.
- **Non-Ideal COTS Sensors & Shared Buses (`sensors.py`, `buses.py`):** 12/16-bit quantization, random-walk gyro bias, thermal ZRO drift, hard/soft-iron + real-time MTQ interference, photodiode dark current, shared-bus `I2C` / `TCA9548A` lockups, `ADS1115` vs Vref-coupled MCU ADC, and `OBC <-> ADCS` heartbeat/packet drops.
- **18 Physical & Embedded Fault Modes (`faults.py`):** Covering RW stall/runaway, gyro drift, mag shift, dark leak, solar degradation, high $R_{\text{int}}$, cold cutoff, 3.3V/5V brownouts, I2C lockup, ADCS MCU freeze, MTQ open/short, heater runaway, GPS spoof/loss, Comms PA overcurrent, Payload SEL latch-up, and TCA9548A I2C mux freeze.

## 2. Quick CLI Usage

Simulate a mission from YAML and generate `.npz` telemetry + dark-mode verification dashboard:
```bash
python -m cubesat_sim.cli --config cubesat_sim/example_mission.yaml --out mission.npz --plot mission.png
```

Run a built-in preset (`egypt_1u_sso_noon`, `egypt_2u_dual_stm32_iss`, `egypt_3u_imaging_sso_dawn`, `egypt_3u_high_polar`, `egypt_2u_elliptical_leo`, `egypt_2u_flatsat_cairo`):
```bash
python -m cubesat_sim.cli --preset egypt_2u_flatsat_cairo --hours 0.5 --out flatsat.npz --plot flatsat.png
```

Generate a randomized multi-orbit, multi-hardware corpus for FDIR pre-training:
```bash
python -m cubesat_sim.cli --generate-corpus --corpus-dir cubesat_corpus --corpus-episodes 12 --hours 4.0
```

## 3. Adding Your Own COTS Component (Zero-Code YAML Plugin or Python)

Contributors can add any new MCU, IMU, Magnetometer, Solar Charger, Payload, Heater, etc., directly inside their mission YAML under `custom_components` (see [custom_components_example.yaml](custom_components_example.yaml)):
```yaml
custom_components:
  imu:
    MY_NEW_IMU:
      name: MY_NEW_IMU
      default_bus: SPI1
      supported_buses: [I2C1, SPI1]
      supply_v_V: 3.3
      current_mA: 1.5
      adc_bits: 16
      gyro_fsr_dps: 250.0
      noise_density_dps_rtHz: 0.005
      rms_noise_dps: 0.05
      sf_tol_frac: 0.02
      nonlin_quad_frac: 0.001
      zro_init_dps: 0.3
      zro_temp_drift_dps_per_C: 0.02
      bias_rw_dps_rtS: 0.0008
      temp_min_C: -40.0
      temp_max_C: 85.0
```
Or register programmatically in Python via `cubesat_sim.register_component("imu", {...})` or `cubesat_sim.load_custom_catalog_yaml("my_parts.yaml")`.

## 4. Standardized Output Schema
- `telemetry_32`: `float32 [T, 32]` structured as 4×8 channels matching STM32F103 `FDIR_MAX_CHANNELS = 8`:
  - `0..7` **EPS:** `v_batt_V, i_batt_mA, v_3v3_V, v_5v0_V, i_solar_mA, v_solar_V, i_load_total_mA, cmd_charge_en`
  - `8..15` **ADCS:** `gyro_x_dps, gyro_y_dps, gyro_z_dps, mag_x_uT, mag_y_uT, mag_z_uT, rw_rpm_norm, i_rw_mA`
  - `16..23` **THM:** `t_chassis_C, t_batt_C, t_obc_C, t_adcs_C, t_rw_C, t_comms_C, heater_on, sun_intensity_norm`
  - `24..31` **OBC:** `obc_loop_util_pct, obc_i_mA, adcs_hb_delta, adcs_link_ok, i_payload_mA, comms_i_mA, delta_i2c_err, cmd_mode`
- `c_orb`: `float32 [T, 10]` leak-free orbital context computable deterministically onboard from TLE + IGRF (`sin u, cos u, eclipse, eclipse_exit_timer, beta/90, alt_norm, inc_norm, rad_idx, mode/3, B_igrf_norm_uT/50`).
- `datasheet_limits`: `float32 [32, 2]` automatic min/max hardware envelopes from BOM datasheets.
