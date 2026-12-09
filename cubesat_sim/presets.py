"""Ready-made Egyptian-market CubeSat mission presets and domain randomizer."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .catalog import (
    ADC_INTERFACE_CATALOG,
    BATTERY_CATALOG,
    CHARGER_CATALOG,
    COMMS_CATALOG,
    GPS_CATALOG,
    HEATER_CATALOG,
    IMU_CATALOG,
    MAG_CATALOG,
    MCU_CATALOG,
    MTQ_CATALOG,
    PAYLOAD_CATALOG,
    POWER_SENSOR_CATALOG,
    REGULATOR_CATALOG,
    RW_CATALOG,
    SUN_CATALOG,
    TEMP_CATALOG,
)
from .config import (
    BOMConfig,
    BusTopologyConfig,
    FaultEvent,
    MissionConfig,
    OrbitConfig,
    StructureConfig,
)
from .faults import FaultType


def get_preset_names() -> Tuple[str, ...]:
    return (
        "egypt_1u_sso_noon",
        "egypt_2u_dual_stm32_iss",
        "egypt_3u_imaging_sso_dawn",
        "egypt_3u_high_polar",
        "egypt_2u_elliptical_leo",
        "egypt_2u_flatsat_cairo",
    )


def _sample_fault_schedule(duration_hours: float, seed: int) -> List[FaultEvent]:
    """Generate a non-overlapping sequence of faults across a multi-orbit flight."""
    rng = np.random.default_rng(seed + 777)
    total_s = duration_hours * 3600.0
    if total_s < 600.0:
        return []
    n_faults = min(6, max(2, int(duration_hours)))
    starts = np.linspace(total_s * 0.12, total_s * 0.85, n_faults)
    fault_pool = [ft.name for ft in FaultType if ft != FaultType.NOMINAL]
    chosen = rng.choice(fault_pool, size=n_faults, replace=False)
    onsets = ["abrupt", "ramp", "intermittent"]
    events: List[FaultEvent] = []
    for st, fname in zip(starts, chosen):
        dur = float(rng.uniform(120.0, min(300.0, (total_s * 0.7) / n_faults)))
        onset = str(rng.choice(onsets))
        tgt = None
        if fname == "SENSOR_FLATLINE_I2C_LOCKUP":
            tgt = "I2C1"
        elif fname in ("RW_FRICTION_STALL", "RW_SPEED_RUNAWAY"):
            tgt = str(rng.choice(["X", "Y", "Z"]))
        elif fname == "MTQ_COIL_OPEN_SHORT":
            tgt = str(rng.choice(["OPEN_X", "SHORT_Y"]))
        elif fname == "THERMAL_RUNAWAY_HEATER_STUCK":
            tgt = str(rng.choice(["BATT", "OBC", "ADCS"]))
        events.append(
            FaultEvent(
                fault_type=str(fname),
                start_s=float(st),
                duration_s=dur,
                severity=float(rng.uniform(0.85, 1.25)),
                onset=onset,
                target_axis_or_bus=tgt,
            )
        )
    return events


def build_preset(
    preset_name: str,
    duration_hours: float = 6.0,
    sampling_hz: float = 1.0,
    inject_faults: bool = False,
    seed: int = 42,
) -> MissionConfig:
    """Build a named mission preset covering Egyptian-market hardware and diverse LEO orbits."""
    name = preset_name.strip().lower()
    if name == "egypt_1u_sso_noon":
        cfg = MissionConfig(
            name="Egypt_1U_SSO_Noon",
            orbit=OrbitConfig(alt_km=550.0, ecc=0.0011, inc_deg=97.6, raan_deg=110.0),
            structure=StructureConfig(form_factor="1U"),
            bom=BOMConfig(
                obc_mcu="STM32F103C8T6",
                adcs_mcu="STM32F103C8T6",
                imu="MPU6050",
                magnetometer="QMC5883L",
                sun_sensor="BPW34_6FACE",
                power_sensor="INA219",
                temp_sensor="DS18B20",
                battery="NCR18650B_2S1P",
                reg_3v3="MP1584_BUCK",
                reg_5v0="LM2596_BUCK",
                reaction_wheels="RW_DC_N20_HALL",
                magnetorquers="MTQ_AIRCORE_DRV8833",
                gps="NONE",
                comms="SX1278_LORA",
            ),
            topology=BusTopologyConfig(imu_bus="I2C1", mag_bus="I2C1", sun_bus="ADC1", power_bus="I2C2", temp_bus="1WIRE", adcs_obc_link="UART"),
            sampling_hz=sampling_hz,
            duration_hours=duration_hours,
            seed=seed,
        )
    elif name == "egypt_2u_dual_stm32_iss":
        cfg = MissionConfig(
            name="Egypt_2U_DualSTM32_ISS",
            orbit=OrbitConfig(alt_km=405.0, ecc=0.0008, inc_deg=51.6, raan_deg=65.0),
            structure=StructureConfig(form_factor="2U"),
            bom=BOMConfig(
                obc_mcu="STM32F103C8T6",
                adcs_mcu="STM32F411CEU6",
                imu="MPU9250",
                magnetometer="AK8963",
                sun_sensor="BPW34_6FACE",
                power_sensor="INA226",
                temp_sensor="TMP102",
                battery="NCR18650B_2S2P",
                reg_3v3="MP1584_BUCK",
                reg_5v0="LM2596_BUCK",
                reaction_wheels="RW_BLDC_2204_AS5600",
                magnetorquers="MTQ_AIRCORE_DRV8833",
                gps="NEO6M",
                comms="SX1278_LORA",
            ),
            topology=BusTopologyConfig(imu_bus="SPI1", mag_bus="I2C1", sun_bus="ADC1", power_bus="I2C2", temp_bus="I2C2", adcs_obc_link="UART"),
            sampling_hz=sampling_hz,
            duration_hours=duration_hours,
            seed=seed,
        )
    elif name == "egypt_3u_imaging_sso_dawn":
        # Choose RAAN placing orbit plane near perpendicular to Dec 4 Sun (~90 deg from 252 deg RA) -> high Beta
        cfg = MissionConfig(
            name="Egypt_3U_Imaging_SSO_Dawn",
            orbit=OrbitConfig(alt_km=600.0, ecc=0.0010, inc_deg=97.8, raan_deg=342.0),
            structure=StructureConfig(form_factor="3U"),
            bom=BOMConfig(
                obc_mcu="STM32F103C8T6",
                adcs_mcu="STM32F411CEU6",
                imu="ICM20948",
                magnetometer="LIS3MDL",
                sun_sensor="BH1750_6FACE",
                power_sensor="INA226",
                temp_sensor="DS18B20",
                battery="NCR18650B_2S2P",
                reg_3v3="MP1584_BUCK",
                reg_5v0="LM2596_BUCK",
                reaction_wheels="RW_BLDC_2204_AS5600",
                magnetorquers="MTQ_TORQUEROD_L298N",
                gps="NEOM8N",
                comms="NRF24L01_PA",
            ),
            topology=BusTopologyConfig(imu_bus="SPI1", mag_bus="SPI1", sun_bus="I2C2", power_bus="I2C2", temp_bus="1WIRE", adcs_obc_link="CAN"),
            sampling_hz=sampling_hz,
            duration_hours=duration_hours,
            seed=seed,
        )
    elif name == "egypt_3u_high_polar":
        cfg = MissionConfig(
            name="Egypt_3U_High_Polar",
            orbit=OrbitConfig(alt_km=780.0, ecc=0.0015, inc_deg=98.5, raan_deg=140.0),
            structure=StructureConfig(form_factor="3U"),
            bom=BOMConfig(
                obc_mcu="STM32F411CEU6",
                adcs_mcu="STM32F411CEU6",
                imu="BMI160",
                magnetometer="LIS3MDL",
                sun_sensor="BPW34_6FACE",
                power_sensor="INA226",
                temp_sensor="BMP280",
                battery="INR18650_25R_2S1P",
                reg_3v3="MP1584_BUCK",
                reg_5v0="LM2596_BUCK",
                reaction_wheels="RW_BLDC_2204_AS5600",
                magnetorquers="MTQ_TORQUEROD_L298N",
                gps="NEOM8N",
                comms="SX1278_LORA",
            ),
            topology=BusTopologyConfig(imu_bus="I2C1", mag_bus="I2C1", sun_bus="ADC1", power_bus="I2C2", temp_bus="I2C2", adcs_obc_link="SPI"),
            sampling_hz=sampling_hz,
            duration_hours=duration_hours,
            seed=seed,
        )
    elif name == "egypt_2u_elliptical_leo":
        cfg = MissionConfig(
            name="Egypt_2U_Elliptical_LEO",
            orbit=OrbitConfig(alt_km=570.0, ecc=0.021, inc_deg=65.0, raan_deg=200.0, argp_deg=45.0),
            structure=StructureConfig(form_factor="2U"),
            bom=BOMConfig(
                obc_mcu="STM32F103C8T6",
                adcs_mcu="STM32F103C8T6",
                imu="MPU6050",
                magnetometer="HMC5883L",
                sun_sensor="LDR_6FACE",
                power_sensor="ACS712_5A",
                temp_sensor="NTC_10K_3950",
                battery="NCR18650B_2S1P",
                reg_3v3="AMS1117_LDO",
                reg_5v0="LM2596_BUCK",
                reaction_wheels="RW_DC_N20_HALL",
                magnetorquers="MTQ_AIRCORE_DRV8833",
                gps="NEO6M",
                comms="NRF24L01_STD",
            ),
            topology=BusTopologyConfig(imu_bus="I2C1", mag_bus="I2C1", sun_bus="ADC1", power_bus="ADC1", temp_bus="ADC1", adcs_obc_link="UART"),
            sampling_hz=sampling_hz,
            duration_hours=duration_hours,
            seed=seed,
        )
    elif name == "egypt_2u_flatsat_cairo":
        cfg = MissionConfig(
            name="Egypt_2U_FlatSat_Cairo",
            orbit=OrbitConfig(alt_km=550.0, ecc=0.001, inc_deg=97.6, raan_deg=115.0),
            structure=StructureConfig(form_factor="2U"),
            bom=BOMConfig(
                obc_mcu="STM32F103C8T6",
                adcs_mcu="STM32F411CEU6",
                imu="MPU6050",
                magnetometer="QMC5883L",
                sun_sensor="BPW34_6FACE",
                power_sensor="INA226",
                temp_sensor="DS18B20",
                battery="NCR18650B_2S1P",
                reg_3v3="MP1584_BUCK",
                reg_5v0="LM2596_BUCK",
                reaction_wheels="RW_BLDC_2204_AS5600",
                magnetorquers="MTQ_AIRCORE_DRV8833",
                gps="NEO6M",
                comms="SX1278_LORA",
                payload="ESP32_CAM_OV2640",
                charger="CN3791_MPPT",
                adc_interface="ADS1115_16BIT",
                heater="BATT_HEATER_2W_MOSFET",
            ),
            topology=BusTopologyConfig(
                imu_bus="I2C1",
                mag_bus="I2C1",
                sun_bus="ADC1",
                power_bus="I2C2",
                temp_bus="1WIRE",
                i2c_mux="TCA9548A",
                adcs_obc_link="UART",
            ),
            sampling_hz=sampling_hz,
            duration_hours=duration_hours,
            seed=seed,
            environment_mode="FLATSAT_CAIRO",
            initial_tipoff_dps=6.0,
            deploy_burnwire_s=30.0,
        )
    else:
        raise ValueError(f"Unknown preset '{preset_name}'. Valid: {get_preset_names()}")

    if inject_faults:
        cfg.faults = _sample_fault_schedule(duration_hours, seed)
    cfg.validate()
    return cfg


def random_domain_mission(
    seed: int = 100,
    duration_hours: float = 4.0,
    sampling_hz: float = 1.0,
    inject_faults: bool = False,
) -> MissionConfig:
    """Sample a physically valid COTS CubeSat BOM + wiring topology + diverse LEO orbit."""
    rng = np.random.default_rng(seed)

    form_factor = str(rng.choice(["1U", "2U", "3U"]))
    alt_km = float(rng.uniform(380.0, 820.0))
    inc_deg = float(rng.choice([51.6, 65.0, 82.0, 97.6, 98.5]))
    ecc = float(rng.uniform(0.0005, 0.018))
    raan_deg = float(rng.uniform(0.0, 360.0))

    imu_key = str(rng.choice(list(IMU_CATALOG.keys())))
    mag_key = str(rng.choice(list(MAG_CATALOG.keys())))
    sun_key = str(rng.choice(list(SUN_CATALOG.keys())))
    pwr_key = str(rng.choice(list(POWER_SENSOR_CATALOG.keys())))
    tmp_key = str(rng.choice(list(TEMP_CATALOG.keys())))
    bat_key = str(rng.choice(list(BATTERY_CATALOG.keys())))
    reg3_key = str(rng.choice(["MP1584_BUCK", "AMS1117_LDO"]))
    rw_key = str(rng.choice(list(RW_CATALOG.keys())))
    mtq_candidates = [k for k in MTQ_CATALOG.keys() if (rw_key != "NONE" or k != "NONE")]
    mtq_key = str(rng.choice(mtq_candidates))
    gps_key = str(rng.choice(list(GPS_CATALOG.keys())))
    comms_key = str(rng.choice([k for k in COMMS_CATALOG.keys() if k != "NONE"]))
    payload_key = str(rng.choice(list(PAYLOAD_CATALOG.keys())))
    charger_key = str(rng.choice(list(CHARGER_CATALOG.keys())))
    adc_key = str(rng.choice(list(ADC_INTERFACE_CATALOG.keys())))
    heater_key = str(rng.choice(list(HEATER_CATALOG.keys())))
    mux_key = str(rng.choice(["NONE", "TCA9548A"]))

    imu_spec = IMU_CATALOG[imu_key]
    mag_spec = MAG_CATALOG[mag_key]
    sun_spec = SUN_CATALOG[sun_key]
    pwr_spec = POWER_SENSOR_CATALOG[pwr_key]
    tmp_spec = TEMP_CATALOG[tmp_key]

    cfg = MissionConfig(
        name=f"Rand_{form_factor}_{alt_km:.0f}km_s{seed}",
        orbit=OrbitConfig(
            alt_km=alt_km,
            ecc=ecc,
            inc_deg=inc_deg,
            raan_deg=raan_deg,
            argp_deg=float(rng.uniform(0.0, 360.0)),
            mean_anom_deg=float(rng.uniform(0.0, 360.0)),
        ),
        structure=StructureConfig(
            form_factor=form_factor,
            solar_cell_eff_25c=float(rng.uniform(0.24, 0.30)),
        ),
        bom=BOMConfig(
            obc_mcu=str(rng.choice(list(MCU_CATALOG.keys())[:3])),
            adcs_mcu=str(rng.choice(list(MCU_CATALOG.keys())[:3])),
            imu=imu_key,
            magnetometer=mag_key,
            sun_sensor=sun_key,
            power_sensor=pwr_key,
            temp_sensor=tmp_key,
            battery=bat_key,
            reg_3v3=reg3_key,
            reg_5v0="LM2596_BUCK",
            reaction_wheels=rw_key,
            magnetorquers=mtq_key,
            gps=gps_key,
            comms=comms_key,
            payload=payload_key,
            charger=charger_key,
            adc_interface=adc_key,
            heater=heater_key,
        ),
        topology=BusTopologyConfig(
            imu_bus=str(rng.choice(imu_spec.supported_buses)),
            mag_bus=str(rng.choice(mag_spec.supported_buses)),
            sun_bus=str(rng.choice(sun_spec.supported_buses)),
            power_bus=str(rng.choice(pwr_spec.supported_buses)),
            temp_bus=str(rng.choice(tmp_spec.supported_buses)),
            i2c_mux=mux_key,
            adcs_obc_link=str(rng.choice(["UART", "CAN", "SPI"])),
            adcs_obc_drop_rate=float(rng.uniform(0.002, 0.02)),
        ),
        sampling_hz=sampling_hz,
        duration_hours=duration_hours,
        seed=seed,
        domain_randomize=True,
        initial_tipoff_dps=float(rng.uniform(0.3, 5.0)),
    )
    if inject_faults:
        cfg.faults = _sample_fault_schedule(duration_hours, seed)
    cfg.validate()
    return cfg
