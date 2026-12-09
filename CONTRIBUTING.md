# Contributing to CubeSat-AI-Watchdog (`OrbitFiLM-TCN v2.1`)

Contributions are welcome! Whether you are adding new COTS CubeSat hardware, new fault modes, or optimizing bare-metal Cortex-M3 inference, please follow the guidelines below.

## 1. Adding New COTS Hardware Components (Zero-Code YAML)
You can add custom IMUs, magnetometers, solar panels, batteries, or payloads without editing Python source code by defining a `custom_components:` block in your mission YAML (see `cubesat_sim/custom_components_example.yaml`):

```yaml
custom_components:
  imu:
    LSM6DS3_CUSTOM:
      name: LSM6DS3_CUSTOM
      default_bus: SPI1
      supported_buses: [I2C1, I2C2, SPI1]
      supply_v_V: 3.3
      current_mA: 1.25
      adc_bits: 16
      gyro_fsr_dps: 250.0
      noise_density_dps_rtHz: 0.007
      rms_noise_dps: 0.055
      temp_min_C: -40.0
      temp_max_C: 85.0
  payload:
    CAM_THERMAL_IR_MINI:
      name: CAM_THERMAL_IR_MINI
      enabled: true
      default_bus: I2C2
      supply_v_V: 3.3
      idle_current_mA: 25.0
      active_current_mA: 190.0
      heat_fraction: 0.96
      temp_max_C: 85.0
```

To register a component permanently in the built-in catalog, add its datasheet parameters to `cubesat_sim/catalog.py` and verify with `python -m cubesat_sim.verify_physics`.

## 2. Adding New Fault Modes or Prognostic Guards
- **Simulator Faults:** Add new fault envelopes (`abrupt`, `ramp`, `intermittent`) in `cubesat_sim/faults.py`.
- **Prognostics & Guard Layer:** Update `fdir_ai/prognostics.py` and mirror any onboard logic in `Core/Src/fdir_engine.c` + `Core/Inc/fdir_engine.h`, then verify Flash/SRAM budgets stay within `64 KB / 20 KB` on `STM32F103C8T6`.

## 3. Pull Request Checklist
1. Run unit tests: `python -m unittest discover -s tests`
2. Verify zero regression on clean FPR and Event F1: `python -u -m fdir_ai.eval_benchmark`
3. Keep `LICENSE` (Apache-2.0) and `NOTICE` (`Copyright 2026 Mohammed-gamil`) intact.
