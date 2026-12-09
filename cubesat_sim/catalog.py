"""Datasheet-grounded Egyptian-market COTS hardware catalog for CubeSats.

Every numerical parameter reflects official manufacturer datasheets with
explicit engineering units in field names so telemetry noise, bias, thermal
drift, quantization, saturation, and power draw match real COTS hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, Tuple, Type
import yaml


@dataclass(frozen=True)
class MCUSpec:
    name: str
    clock_mhz: float
    vdd_nom_V: float
    run_current_mA: float
    sleep_current_mA: float
    adc_bits: int
    adc_inl_lsb: float
    temp_min_C: float
    temp_max_C: float
    flash_kb: float
    sram_kb: float


@dataclass(frozen=True)
class IMUSpec:
    name: str
    default_bus: str
    supported_buses: Tuple[str, ...]
    supply_v_V: float
    current_mA: float
    adc_bits: int
    gyro_fsr_dps: float
    noise_density_dps_rtHz: float
    rms_noise_dps: float
    sf_tol_frac: float
    nonlin_quad_frac: float
    zro_init_dps: float
    zro_temp_drift_dps_per_C: float
    bias_rw_dps_rtS: float
    temp_min_C: float
    temp_max_C: float


@dataclass(frozen=True)
class MagSpec:
    name: str
    default_bus: str
    supported_buses: Tuple[str, ...]
    supply_v_V: float
    current_mA: float
    adc_bits: int
    range_uT: float
    rms_noise_uT: float
    gain_tol_frac: float
    temp_drift_uT_per_C: float
    hard_iron_typ_uT: float
    soft_iron_std: float


@dataclass(frozen=True)
class SunSensorSpec:
    name: str
    default_bus: str
    supported_buses: Tuple[str, ...]
    supply_v_V: float
    current_mA_total: float
    adc_bits: int
    dark_25c_norm: float
    dark_double_dT_C: float
    tk_isc_per_C: float
    k3_nonlin: float
    gain_tol_frac: float
    rms_noise_norm: float
    gamma_nonlin: float = 1.0


@dataclass(frozen=True)
class PowerSensorSpec:
    name: str
    default_bus: str
    supported_buses: Tuple[str, ...]
    supply_v_V: float
    current_mA: float
    adc_bits: int
    gain_err_frac: float
    offset_mA: float
    rms_noise_mA: float
    temp_drift_mA_per_C: float
    vbus_lsb_V: float
    i_max_mA: float


@dataclass(frozen=True)
class TempSensorSpec:
    name: str
    default_bus: str
    supported_buses: Tuple[str, ...]
    supply_v_V: float
    current_mA: float
    resolution_C: float
    accuracy_C: float
    rms_noise_C: float
    temp_min_C: float
    temp_max_C: float


@dataclass(frozen=True)
class BatterySpec:
    name: str
    cells_series: int
    cells_parallel: int
    capacity_Ah: float
    v_min_V: float
    v_nom_V: float
    v_max_V: float
    r_int_25c_ohm: float
    charge_temp_min_C: float
    charge_temp_max_C: float
    discharge_temp_min_C: float
    discharge_temp_max_C: float


@dataclass(frozen=True)
class RegulatorSpec:
    name: str
    v_out_V: float
    is_linear_ldo: bool
    efficiency: float
    quiescent_mA: float
    load_reg_V_per_A: float
    dropout_V: float
    ripple_rms_V: float


@dataclass(frozen=True)
class ReactionWheelSpec:
    name: str
    enabled: bool
    supply_v_V: float
    inertia_kgm2: float
    max_rpm: float
    max_torque_Nm: float
    coulomb_mA: float
    viscous_mA_per_rpm: float
    torque_const_mA_per_mNm: float
    encoder_bits: int
    torque_ripple_frac: float


@dataclass(frozen=True)
class MagnetorquerSpec:
    name: str
    enabled: bool
    supply_v_V: float
    max_dipole_Am2: float
    resistance_25c_ohm: float
    alpha_cu_per_C: float
    mag_coupling_uT_per_Am2: float
    driver_quiescent_mA: float


@dataclass(frozen=True)
class GPSSpec:
    name: str
    enabled: bool
    default_bus: str
    supply_v_V: float
    track_current_mA: float
    acq_current_mA: float
    pos_sigma_deg: float
    alt_sigma_km: float
    max_omega_rad_s: float
    max_rad_idx: float


@dataclass(frozen=True)
class CommsSpec:
    name: str
    enabled: bool
    default_bus: str
    supply_v_V: float
    rx_current_mA: float
    tx_current_mA: float
    sleep_current_mA: float
    tx_power_dbm: float


@dataclass(frozen=True)
class PayloadSpec:
    name: str
    enabled: bool
    default_bus: str
    supply_v_V: float
    idle_current_mA: float
    active_current_mA: float
    heat_fraction: float
    temp_max_C: float


@dataclass(frozen=True)
class ChargerSpec:
    name: str
    efficiency: float
    mppt_track_eff: float
    max_charge_mA: float
    quiescent_mA: float


@dataclass(frozen=True)
class ADCInterfaceSpec:
    name: str
    bits: int
    bus: str
    inl_lsb: float
    vref_coupled: bool
    current_mA: float


@dataclass(frozen=True)
class HeaterSpec:
    name: str
    enabled: bool
    power_W: float
    on_temp_C: float
    off_temp_C: float
    supply_v_V: float


MCU_CATALOG: Dict[str, MCUSpec] = {
    "STM32F103C8T6": MCUSpec(
        name="STM32F103C8T6",
        clock_mhz=72.0,
        vdd_nom_V=3.3,
        run_current_mA=27.0,
        sleep_current_mA=6.5,
        adc_bits=12,
        adc_inl_lsb=2.0,
        temp_min_C=-40.0,
        temp_max_C=85.0,
        flash_kb=64.0,
        sram_kb=20.0,
    ),
    "STM32F411CEU6": MCUSpec(
        name="STM32F411CEU6",
        clock_mhz=100.0,
        vdd_nom_V=3.3,
        run_current_mA=15.0,
        sleep_current_mA=4.0,
        adc_bits=12,
        adc_inl_lsb=2.0,
        temp_min_C=-40.0,
        temp_max_C=85.0,
        flash_kb=512.0,
        sram_kb=128.0,
    ),
    "ESP32_WROOM": MCUSpec(
        name="ESP32_WROOM",
        clock_mhz=240.0,
        vdd_nom_V=3.3,
        run_current_mA=80.0,
        sleep_current_mA=20.0,
        adc_bits=12,
        adc_inl_lsb=6.0,
        temp_min_C=-40.0,
        temp_max_C=85.0,
        flash_kb=4096.0,
        sram_kb=520.0,
    ),
    "STM32F407VGT6": MCUSpec(
        name="STM32F407VGT6",
        clock_mhz=168.0,
        vdd_nom_V=3.3,
        run_current_mA=42.0,
        sleep_current_mA=12.0,
        adc_bits=12,
        adc_inl_lsb=2.0,
        temp_min_C=-40.0,
        temp_max_C=85.0,
        flash_kb=1024.0,
        sram_kb=192.0,
    ),
    "ARDUINO_NANO_ATMEGA328P": MCUSpec(
        name="ARDUINO_NANO_ATMEGA328P",
        clock_mhz=16.0,
        vdd_nom_V=5.0,
        run_current_mA=19.0,
        sleep_current_mA=5.0,
        adc_bits=10,
        adc_inl_lsb=2.0,
        temp_min_C=-40.0,
        temp_max_C=85.0,
        flash_kb=32.0,
        sram_kb=2.0,
    ),
}

IMU_CATALOG: Dict[str, IMUSpec] = {
    "MPU6050": IMUSpec(
        name="MPU6050",
        default_bus="I2C1",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=3.9,
        adc_bits=16,
        gyro_fsr_dps=250.0,
        noise_density_dps_rtHz=0.005,
        rms_noise_dps=0.05,
        sf_tol_frac=0.03,
        nonlin_quad_frac=0.002,
        zro_init_dps=0.5,
        zro_temp_drift_dps_per_C=0.04,
        bias_rw_dps_rtS=0.001,
        temp_min_C=-40.0,
        temp_max_C=85.0,
    ),
    "MPU9250": IMUSpec(
        name="MPU9250",
        default_bus="SPI1",
        supported_buses=("I2C1", "I2C2", "SPI1"),
        supply_v_V=3.3,
        current_mA=3.7,
        adc_bits=16,
        gyro_fsr_dps=250.0,
        noise_density_dps_rtHz=0.01,
        rms_noise_dps=0.10,
        sf_tol_frac=0.03,
        nonlin_quad_frac=0.002,
        zro_init_dps=0.35,
        zro_temp_drift_dps_per_C=0.06,
        bias_rw_dps_rtS=0.0012,
        temp_min_C=-40.0,
        temp_max_C=85.0,
    ),
    "ICM20948": IMUSpec(
        name="ICM20948",
        default_bus="SPI1",
        supported_buses=("I2C1", "I2C2", "SPI1"),
        supply_v_V=3.3,
        current_mA=3.1,
        adc_bits=16,
        gyro_fsr_dps=250.0,
        noise_density_dps_rtHz=0.006,
        rms_noise_dps=0.06,
        sf_tol_frac=0.015,
        nonlin_quad_frac=0.001,
        zro_init_dps=0.25,
        zro_temp_drift_dps_per_C=0.02,
        bias_rw_dps_rtS=0.0007,
        temp_min_C=-40.0,
        temp_max_C=85.0,
    ),
    "BMI160": IMUSpec(
        name="BMI160",
        default_bus="I2C1",
        supported_buses=("I2C1", "I2C2", "SPI1"),
        supply_v_V=3.3,
        current_mA=0.95,
        adc_bits=16,
        gyro_fsr_dps=250.0,
        noise_density_dps_rtHz=0.007,
        rms_noise_dps=0.07,
        sf_tol_frac=0.02,
        nonlin_quad_frac=0.0015,
        zro_init_dps=0.4,
        zro_temp_drift_dps_per_C=0.03,
        bias_rw_dps_rtS=0.0008,
        temp_min_C=-40.0,
        temp_max_C=85.0,
    ),
    "BNO055": IMUSpec(
        name="BNO055",
        default_bus="I2C1",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=12.5,
        adc_bits=16,
        gyro_fsr_dps=250.0,
        noise_density_dps_rtHz=0.008,
        rms_noise_dps=0.08,
        sf_tol_frac=0.015,
        nonlin_quad_frac=0.001,
        zro_init_dps=0.2,
        zro_temp_drift_dps_per_C=0.015,
        bias_rw_dps_rtS=0.0005,
        temp_min_C=-40.0,
        temp_max_C=85.0,
    ),
}

MAG_CATALOG: Dict[str, MagSpec] = {
    "QMC5883L": MagSpec(
        name="QMC5883L",
        default_bus="I2C1",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=0.5,
        adc_bits=16,
        range_uT=800.0,
        rms_noise_uT=0.30,
        gain_tol_frac=0.03,
        temp_drift_uT_per_C=0.04,
        hard_iron_typ_uT=3.5,
        soft_iron_std=0.03,
    ),
    "HMC5883L": MagSpec(
        name="HMC5883L",
        default_bus="I2C1",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=0.1,
        adc_bits=12,
        range_uT=800.0,
        rms_noise_uT=0.20,
        gain_tol_frac=0.025,
        temp_drift_uT_per_C=0.02,
        hard_iron_typ_uT=2.5,
        soft_iron_std=0.025,
    ),
    "LIS3MDL": MagSpec(
        name="LIS3MDL",
        default_bus="SPI1",
        supported_buses=("I2C1", "I2C2", "SPI1"),
        supply_v_V=3.3,
        current_mA=0.27,
        adc_bits=16,
        range_uT=400.0,
        rms_noise_uT=0.35,
        gain_tol_frac=0.02,
        temp_drift_uT_per_C=0.015,
        hard_iron_typ_uT=2.0,
        soft_iron_std=0.02,
    ),
    "AK8963": MagSpec(
        name="AK8963",
        default_bus="I2C1",
        supported_buses=("I2C1", "I2C2", "SPI1"),
        supply_v_V=3.3,
        current_mA=0.28,
        adc_bits=16,
        range_uT=4900.0,
        rms_noise_uT=0.18,
        gain_tol_frac=0.025,
        temp_drift_uT_per_C=0.05,
        hard_iron_typ_uT=3.0,
        soft_iron_std=0.025,
    ),
}

SUN_CATALOG: Dict[str, SunSensorSpec] = {
    "BPW34_6FACE": SunSensorSpec(
        name="BPW34_6FACE",
        default_bus="ADC1",
        supported_buses=("ADC1",),
        supply_v_V=3.3,
        current_mA_total=1.2,
        adc_bits=12,
        dark_25c_norm=0.004,
        dark_double_dT_C=8.5,
        tk_isc_per_C=0.001,
        k3_nonlin=-0.035,
        gain_tol_frac=0.04,
        rms_noise_norm=0.005,
        gamma_nonlin=1.0,
    ),
    "BH1750_6FACE": SunSensorSpec(
        name="BH1750_6FACE",
        default_bus="I2C2",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA_total=0.72,
        adc_bits=16,
        dark_25c_norm=0.001,
        dark_double_dT_C=12.0,
        tk_isc_per_C=0.0005,
        k3_nonlin=-0.05,
        gain_tol_frac=0.12,
        rms_noise_norm=0.003,
        gamma_nonlin=1.0,
    ),
    "LDR_6FACE": SunSensorSpec(
        name="LDR_6FACE",
        default_bus="ADC1",
        supported_buses=("ADC1",),
        supply_v_V=3.3,
        current_mA_total=3.0,
        adc_bits=12,
        dark_25c_norm=0.015,
        dark_double_dT_C=10.0,
        tk_isc_per_C=0.0025,
        k3_nonlin=-0.06,
        gain_tol_frac=0.15,
        rms_noise_norm=0.010,
        gamma_nonlin=0.75,
    ),
}

POWER_SENSOR_CATALOG: Dict[str, PowerSensorSpec] = {
    "INA219": PowerSensorSpec(
        name="INA219",
        default_bus="I2C2",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=1.0,
        adc_bits=12,
        gain_err_frac=0.005,
        offset_mA=1.0,
        rms_noise_mA=0.8,
        temp_drift_mA_per_C=0.04,
        vbus_lsb_V=0.004,
        i_max_mA=3200.0,
    ),
    "INA226": PowerSensorSpec(
        name="INA226",
        default_bus="I2C2",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=0.33,
        adc_bits=16,
        gain_err_frac=0.001,
        offset_mA=0.1,
        rms_noise_mA=0.2,
        temp_drift_mA_per_C=0.01,
        vbus_lsb_V=0.00125,
        i_max_mA=4000.0,
    ),
    "ACS712_5A": PowerSensorSpec(
        name="ACS712_5A",
        default_bus="ADC1",
        supported_buses=("ADC1",),
        supply_v_V=5.0,
        current_mA=11.0,
        adc_bits=12,
        gain_err_frac=0.015,
        offset_mA=15.0,
        rms_noise_mA=25.0,
        temp_drift_mA_per_C=1.2,
        vbus_lsb_V=0.003,
        i_max_mA=5000.0,
    ),
}

TEMP_CATALOG: Dict[str, TempSensorSpec] = {
    "DS18B20": TempSensorSpec(
        name="DS18B20",
        default_bus="1WIRE",
        supported_buses=("1WIRE",),
        supply_v_V=3.3,
        current_mA=1.5,
        resolution_C=0.0625,
        accuracy_C=0.5,
        rms_noise_C=0.04,
        temp_min_C=-55.0,
        temp_max_C=125.0,
    ),
    "TMP102": TempSensorSpec(
        name="TMP102",
        default_bus="I2C2",
        supported_buses=("I2C1", "I2C2"),
        supply_v_V=3.3,
        current_mA=0.01,
        resolution_C=0.0625,
        accuracy_C=0.5,
        rms_noise_C=0.05,
        temp_min_C=-40.0,
        temp_max_C=125.0,
    ),
    "LM35": TempSensorSpec(
        name="LM35",
        default_bus="ADC1",
        supported_buses=("ADC1",),
        supply_v_V=5.0,
        current_mA=0.06,
        resolution_C=0.08,
        accuracy_C=0.5,
        rms_noise_C=0.18,
        temp_min_C=-55.0,
        temp_max_C=150.0,
    ),
    "BMP280": TempSensorSpec(
        name="BMP280",
        default_bus="I2C2",
        supported_buses=("I2C1", "I2C2", "SPI1"),
        supply_v_V=3.3,
        current_mA=0.003,
        resolution_C=0.01,
        accuracy_C=1.0,
        rms_noise_C=0.03,
        temp_min_C=-40.0,
        temp_max_C=85.0,
    ),
    "NTC_10K_3950": TempSensorSpec(
        name="NTC_10K_3950",
        default_bus="ADC1",
        supported_buses=("ADC1",),
        supply_v_V=3.3,
        current_mA=0.15,
        resolution_C=0.10,
        accuracy_C=1.0,
        rms_noise_C=0.12,
        temp_min_C=-40.0,
        temp_max_C=125.0,
    ),
}

BATTERY_CATALOG: Dict[str, BatterySpec] = {
    "NCR18650B_2S1P": BatterySpec(
        name="NCR18650B_2S1P",
        cells_series=2,
        cells_parallel=1,
        capacity_Ah=3.35,
        v_min_V=6.0,
        v_nom_V=7.2,
        v_max_V=8.4,
        r_int_25c_ohm=0.090,
        charge_temp_min_C=0.0,
        charge_temp_max_C=45.0,
        discharge_temp_min_C=-20.0,
        discharge_temp_max_C=60.0,
    ),
    "NCR18650B_2S2P": BatterySpec(
        name="NCR18650B_2S2P",
        cells_series=2,
        cells_parallel=2,
        capacity_Ah=6.70,
        v_min_V=6.0,
        v_nom_V=7.2,
        v_max_V=8.4,
        r_int_25c_ohm=0.045,
        charge_temp_min_C=0.0,
        charge_temp_max_C=45.0,
        discharge_temp_min_C=-20.0,
        discharge_temp_max_C=60.0,
    ),
    "INR18650_25R_2S1P": BatterySpec(
        name="INR18650_25R_2S1P",
        cells_series=2,
        cells_parallel=1,
        capacity_Ah=2.50,
        v_min_V=6.0,
        v_nom_V=7.2,
        v_max_V=8.4,
        r_int_25c_ohm=0.040,
        charge_temp_min_C=0.0,
        charge_temp_max_C=50.0,
        discharge_temp_min_C=-20.0,
        discharge_temp_max_C=75.0,
    ),
}

REGULATOR_CATALOG: Dict[str, RegulatorSpec] = {
    "MP1584_BUCK": RegulatorSpec(
        name="MP1584_BUCK",
        v_out_V=3.3,
        is_linear_ldo=False,
        efficiency=0.90,
        quiescent_mA=1.2,
        load_reg_V_per_A=0.020,
        dropout_V=0.5,
        ripple_rms_V=0.008,
    ),
    "LM2596_BUCK": RegulatorSpec(
        name="LM2596_BUCK",
        v_out_V=5.0,
        is_linear_ldo=False,
        efficiency=0.82,
        quiescent_mA=5.0,
        load_reg_V_per_A=0.030,
        dropout_V=1.2,
        ripple_rms_V=0.015,
    ),
    "AMS1117_LDO": RegulatorSpec(
        name="AMS1117_LDO",
        v_out_V=3.3,
        is_linear_ldo=True,
        efficiency=0.66,
        quiescent_mA=5.0,
        load_reg_V_per_A=0.015,
        dropout_V=1.1,
        ripple_rms_V=0.002,
    ),
}

RW_CATALOG: Dict[str, ReactionWheelSpec] = {
    "RW_BLDC_2204_AS5600": ReactionWheelSpec(
        name="RW_BLDC_2204_AS5600",
        enabled=True,
        supply_v_V=7.4,
        inertia_kgm2=3.5e-5,
        max_rpm=6000.0,
        max_torque_Nm=2.0e-3,
        coulomb_mA=18.0,
        viscous_mA_per_rpm=0.018,
        torque_const_mA_per_mNm=85.0,
        encoder_bits=12,
        torque_ripple_frac=0.02,
    ),
    "RW_DC_N20_HALL": ReactionWheelSpec(
        name="RW_DC_N20_HALL",
        enabled=True,
        supply_v_V=5.0,
        inertia_kgm2=1.2e-5,
        max_rpm=4000.0,
        max_torque_Nm=8.0e-4,
        coulomb_mA=35.0,
        viscous_mA_per_rpm=0.025,
        torque_const_mA_per_mNm=130.0,
        encoder_bits=10,
        torque_ripple_frac=0.06,
    ),
    "NONE": ReactionWheelSpec(
        name="NONE",
        enabled=False,
        supply_v_V=0.0,
        inertia_kgm2=1.0e-6,
        max_rpm=1.0,
        max_torque_Nm=0.0,
        coulomb_mA=0.0,
        viscous_mA_per_rpm=0.0,
        torque_const_mA_per_mNm=0.0,
        encoder_bits=12,
        torque_ripple_frac=0.0,
    ),
}

MTQ_CATALOG: Dict[str, MagnetorquerSpec] = {
    "MTQ_AIRCORE_DRV8833": MagnetorquerSpec(
        name="MTQ_AIRCORE_DRV8833",
        enabled=True,
        supply_v_V=5.0,
        max_dipole_Am2=0.15,
        resistance_25c_ohm=32.0,
        alpha_cu_per_C=0.00393,
        mag_coupling_uT_per_Am2=8.0,
        driver_quiescent_mA=2.0,
    ),
    "MTQ_TORQUEROD_L298N": MagnetorquerSpec(
        name="MTQ_TORQUEROD_L298N",
        enabled=True,
        supply_v_V=7.4,
        max_dipole_Am2=0.35,
        resistance_25c_ohm=24.0,
        alpha_cu_per_C=0.00393,
        mag_coupling_uT_per_Am2=14.0,
        driver_quiescent_mA=16.0,
    ),
    "NONE": MagnetorquerSpec(
        name="NONE",
        enabled=False,
        supply_v_V=0.0,
        max_dipole_Am2=0.0,
        resistance_25c_ohm=1e6,
        alpha_cu_per_C=0.0,
        mag_coupling_uT_per_Am2=0.0,
        driver_quiescent_mA=0.0,
    ),
}

GPS_CATALOG: Dict[str, GPSSpec] = {
    "NEO6M": GPSSpec(
        name="NEO6M",
        enabled=True,
        default_bus="UART1",
        supply_v_V=3.3,
        track_current_mA=45.0,
        acq_current_mA=67.0,
        pos_sigma_deg=2.2e-5,
        alt_sigma_km=0.005,
        max_omega_rad_s=0.10,
        max_rad_idx=0.92,
    ),
    "NEOM8N": GPSSpec(
        name="NEOM8N",
        enabled=True,
        default_bus="UART1",
        supply_v_V=3.3,
        track_current_mA=32.0,
        acq_current_mA=55.0,
        pos_sigma_deg=1.4e-5,
        alt_sigma_km=0.003,
        max_omega_rad_s=0.15,
        max_rad_idx=0.95,
    ),
    "NONE": GPSSpec(
        name="NONE",
        enabled=False,
        default_bus="UART1",
        supply_v_V=0.0,
        track_current_mA=0.0,
        acq_current_mA=0.0,
        pos_sigma_deg=0.0,
        alt_sigma_km=0.0,
        max_omega_rad_s=0.0,
        max_rad_idx=0.0,
    ),
}

COMMS_CATALOG: Dict[str, CommsSpec] = {
    "SX1278_LORA": CommsSpec(
        name="SX1278_LORA",
        enabled=True,
        default_bus="SPI1",
        supply_v_V=3.3,
        rx_current_mA=11.5,
        tx_current_mA=115.0,
        sleep_current_mA=0.001,
        tx_power_dbm=20.0,
    ),
    "NRF24L01_PA": CommsSpec(
        name="NRF24L01_PA",
        enabled=True,
        default_bus="SPI1",
        supply_v_V=3.3,
        rx_current_mA=13.5,
        tx_current_mA=115.0,
        sleep_current_mA=0.025,
        tx_power_dbm=20.0,
    ),
    "NRF24L01_STD": CommsSpec(
        name="NRF24L01_STD",
        enabled=True,
        default_bus="SPI1",
        supply_v_V=3.3,
        rx_current_mA=13.0,
        tx_current_mA=11.3,
        sleep_current_mA=0.022,
        tx_power_dbm=0.0,
    ),
    "SX1262_LORA": CommsSpec(
        name="SX1262_LORA",
        enabled=True,
        default_bus="SPI1",
        supply_v_V=3.3,
        rx_current_mA=4.6,
        tx_current_mA=118.0,
        sleep_current_mA=0.0006,
        tx_power_dbm=22.0,
    ),
    "HC12_SI4432": CommsSpec(
        name="HC12_SI4432",
        enabled=True,
        default_bus="UART1",
        supply_v_V=3.3,
        rx_current_mA=16.0,
        tx_current_mA=100.0,
        sleep_current_mA=0.022,
        tx_power_dbm=20.0,
    ),
    "NONE": CommsSpec(
        name="NONE",
        enabled=False,
        default_bus="SPI1",
        supply_v_V=0.0,
        rx_current_mA=0.0,
        tx_current_mA=0.0,
        sleep_current_mA=0.0,
        tx_power_dbm=-100.0,
    ),
}

PAYLOAD_CATALOG: Dict[str, PayloadSpec] = {
    "ESP32_CAM_OV2640": PayloadSpec(
        name="ESP32_CAM_OV2640",
        enabled=True,
        default_bus="UART1",
        supply_v_V=5.0,
        idle_current_mA=45.0,
        active_current_mA=260.0,
        heat_fraction=0.95,
        temp_max_C=70.0,
    ),
    "RPI_ZERO_2W_CAM": PayloadSpec(
        name="RPI_ZERO_2W_CAM",
        enabled=True,
        default_bus="UART1",
        supply_v_V=5.0,
        idle_current_mA=120.0,
        active_current_mA=580.0,
        heat_fraction=0.98,
        temp_max_C=80.0,
    ),
    "RAD_DOSIMETER_BGM": PayloadSpec(
        name="RAD_DOSIMETER_BGM",
        enabled=True,
        default_bus="I2C2",
        supply_v_V=3.3,
        idle_current_mA=18.0,
        active_current_mA=35.0,
        heat_fraction=0.95,
        temp_max_C=85.0,
    ),
    "NONE": PayloadSpec(
        name="NONE",
        enabled=False,
        default_bus="NONE",
        supply_v_V=0.0,
        idle_current_mA=0.0,
        active_current_mA=0.0,
        heat_fraction=0.0,
        temp_max_C=85.0,
    ),
}

CHARGER_CATALOG: Dict[str, ChargerSpec] = {
    "CN3791_MPPT": ChargerSpec(
        name="CN3791_MPPT",
        efficiency=0.91,
        mppt_track_eff=0.96,
        max_charge_mA=2000.0,
        quiescent_mA=1.5,
    ),
    "SPV1040_MPPT": ChargerSpec(
        name="SPV1040_MPPT",
        efficiency=0.93,
        mppt_track_eff=0.98,
        max_charge_mA=1800.0,
        quiescent_mA=0.8,
    ),
    "TP4056_XL6009_BOOST": ChargerSpec(
        name="TP4056_XL6009_BOOST",
        efficiency=0.78,
        mppt_track_eff=0.84,
        max_charge_mA=1000.0,
        quiescent_mA=4.0,
    ),
    "DIRECT_PASS_DIODE": ChargerSpec(
        name="DIRECT_PASS_DIODE",
        efficiency=0.86,
        mppt_track_eff=0.80,
        max_charge_mA=2500.0,
        quiescent_mA=0.2,
    ),
}

ADC_INTERFACE_CATALOG: Dict[str, ADCInterfaceSpec] = {
    "INTERNAL_MCU_ADC": ADCInterfaceSpec(
        name="INTERNAL_MCU_ADC",
        bits=12,
        bus="ADC1",
        inl_lsb=2.0,
        vref_coupled=True,
        current_mA=0.0,
    ),
    "ADS1115_16BIT": ADCInterfaceSpec(
        name="ADS1115_16BIT",
        bits=16,
        bus="I2C2",
        inl_lsb=1.0,
        vref_coupled=False,
        current_mA=0.15,
    ),
}

HEATER_CATALOG: Dict[str, HeaterSpec] = {
    "BATT_HEATER_2W_MOSFET": HeaterSpec(
        name="BATT_HEATER_2W_MOSFET",
        enabled=True,
        power_W=2.0,
        on_temp_C=5.0,
        off_temp_C=12.0,
        supply_v_V=7.4,
    ),
    "BATT_HEATER_1W_POLYIMIDE": HeaterSpec(
        name="BATT_HEATER_1W_POLYIMIDE",
        enabled=True,
        power_W=1.0,
        on_temp_C=4.0,
        off_temp_C=10.0,
        supply_v_V=5.0,
    ),
    "NONE": HeaterSpec(
        name="NONE",
        enabled=False,
        power_W=0.0,
        on_temp_C=-99.0,
        off_temp_C=-99.0,
        supply_v_V=0.0,
    ),
}

_CATALOG_MAP: Dict[str, Dict[str, Any]] = {
    "mcu": MCU_CATALOG,
    "imu": IMU_CATALOG,
    "magnetometer": MAG_CATALOG,
    "sun_sensor": SUN_CATALOG,
    "power_sensor": POWER_SENSOR_CATALOG,
    "temp_sensor": TEMP_CATALOG,
    "battery": BATTERY_CATALOG,
    "regulator": REGULATOR_CATALOG,
    "reaction_wheels": RW_CATALOG,
    "magnetorquers": MTQ_CATALOG,
    "gps": GPS_CATALOG,
    "comms": COMMS_CATALOG,
    "payload": PAYLOAD_CATALOG,
    "charger": CHARGER_CATALOG,
    "adc_interface": ADC_INTERFACE_CATALOG,
    "heater": HEATER_CATALOG,
}

SPEC_CLASSES: Dict[str, Type[Any]] = {
    "mcu": MCUSpec,
    "imu": IMUSpec,
    "magnetometer": MagSpec,
    "sun_sensor": SunSensorSpec,
    "power_sensor": PowerSensorSpec,
    "temp_sensor": TempSensorSpec,
    "battery": BatterySpec,
    "regulator": RegulatorSpec,
    "reaction_wheels": ReactionWheelSpec,
    "magnetorquers": MagnetorquerSpec,
    "gps": GPSSpec,
    "comms": CommsSpec,
    "payload": PayloadSpec,
    "charger": ChargerSpec,
    "adc_interface": ADCInterfaceSpec,
    "heater": HeaterSpec,
}


def register_component(category: str, spec_or_dict: Any) -> Any:
    """Register a custom component dataclass or dict into a catalog at runtime."""
    cat_key = category.lower().strip()
    if cat_key not in _CATALOG_MAP:
        raise ValueError(f"Unknown catalog category '{category}'. Valid: {sorted(_CATALOG_MAP.keys())}")
    cls = SPEC_CLASSES[cat_key]
    if isinstance(spec_or_dict, cls):
        spec = spec_or_dict
    elif isinstance(spec_or_dict, dict):
        data = dict(spec_or_dict)
        if "supported_buses" in data and isinstance(data["supported_buses"], list):
            data["supported_buses"] = tuple(data["supported_buses"])
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown fields for {cls.__name__}: {sorted(unknown)}")
        spec = cls(**data)
    else:
        raise TypeError(f"Expected {cls.__name__} or dict, got {type(spec_or_dict).__name__}")
    _CATALOG_MAP[cat_key][spec.name] = spec
    return spec


def register_components_from_dict(custom_map: Dict[str, Dict[str, Any]]) -> int:
    """Register multiple custom components grouped by {category: {name: fields}}."""
    count = 0
    for cat_key, items in (custom_map or {}).items():
        if not isinstance(items, dict):
            raise ValueError(f"Expected dict of components under category '{cat_key}'")
        for comp_name, payload in items.items():
            d = dict(payload)
            d.setdefault("name", comp_name)
            register_component(cat_key, d)
            count += 1
    return count


def load_custom_catalog_yaml(yaml_path: str) -> int:
    """Load and register custom COTS components from a standalone YAML plugin file."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "custom_components" in data and isinstance(data["custom_components"], dict):
        data = data["custom_components"]
    return register_components_from_dict(data)


def get_component(category: str, name: str) -> Any:
    """Look up a validated COTS component spec by category and exact key."""
    cat_key = category.lower().strip()
    if cat_key not in _CATALOG_MAP:
        raise ValueError(f"Unknown catalog category '{category}'. Valid: {sorted(_CATALOG_MAP.keys())}")
    table = _CATALOG_MAP[cat_key]
    if name not in table:
        raise ValueError(f"Unknown {cat_key} '{name}'. Valid options: {sorted(table.keys())}")
    return table[name]


def list_catalog() -> Dict[str, Tuple[str, ...]]:
    """Return all available component keys grouped by category."""
    return {k: tuple(v.keys()) for k, v in _CATALOG_MAP.items()}
