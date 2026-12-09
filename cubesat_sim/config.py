"""Declarative mission, BOM, structure, bus topology, and fault configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import yaml

from .catalog import get_component, register_components_from_dict
from .faults import parse_fault_type


FORM_FACTOR_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "1U": {
        "mass_kg": 1.33,
        "inertia_diag_kgm2": (0.0022, 0.0022, 0.0022),
        "face_areas_m2": (0.01, 0.01, 0.01, 0.01, 0.01, 0.01),
        "solar_panel_faces": ("+X", "-X", "+Y", "-Y", "+Z", "-Z"),
        "cp_cm_offset_m": (0.008, -0.006, 0.005),
    },
    "2U": {
        "mass_kg": 2.66,
        "inertia_diag_kgm2": (0.0110, 0.0110, 0.0044),
        "face_areas_m2": (0.02, 0.02, 0.02, 0.02, 0.01, 0.01),
        "solar_panel_faces": ("+X", "-X", "+Y", "-Y"),
        "cp_cm_offset_m": (0.010, -0.008, 0.012),
    },
    "3U": {
        "mass_kg": 4.00,
        "inertia_diag_kgm2": (0.0340, 0.0340, 0.0067),
        "face_areas_m2": (0.03, 0.03, 0.03, 0.03, 0.01, 0.01),
        "solar_panel_faces": ("+X", "-X", "+Y", "-Y"),
        "cp_cm_offset_m": (0.012, -0.010, 0.018),
    },
    "6U": {
        "mass_kg": 8.00,
        "inertia_diag_kgm2": (0.0750, 0.0950, 0.0420),
        "face_areas_m2": (0.06, 0.06, 0.03, 0.03, 0.02, 0.02),
        "solar_panel_faces": ("+X", "-X", "+Y", "-Y"),
        "cp_cm_offset_m": (0.015, -0.012, 0.020),
    },
}


@dataclass
class OrbitConfig:
    """Orbit definition via either two-line element (TLE) or Keplerian elements."""

    tle_line1: Optional[str] = None
    tle_line2: Optional[str] = None
    alt_km: float = 550.0
    ecc: float = 0.0011
    inc_deg: float = 97.6
    raan_deg: float = 120.0
    argp_deg: float = 90.0
    mean_anom_deg: float = 270.0
    epoch_iso: str = "2026-12-04T00:00:00"


@dataclass
class StructureConfig:
    """Physical geometry, inertia, and solar cell layout (+X,-X,+Y,-Y,+Z,-Z)."""

    form_factor: str = "2U"
    mass_kg: Optional[float] = None
    inertia_diag_kgm2: Optional[Tuple[float, float, float]] = None
    face_areas_m2: Optional[Tuple[float, float, float, float, float, float]] = None
    solar_panel_faces: Optional[Tuple[str, ...]] = None
    solar_cell_eff_25c: float = 0.28
    solar_packing_factor: float = 0.72
    cp_cm_offset_m: Optional[Tuple[float, float, float]] = None
    residual_dipole_Am2: Tuple[float, float, float] = (0.003, -0.002, 0.002)

    def resolved(self) -> Dict[str, Any]:
        ff = self.form_factor.strip().upper()
        if ff not in FORM_FACTOR_DEFAULTS:
            raise ValueError(f"Unsupported form_factor '{self.form_factor}'. Valid: {list(FORM_FACTOR_DEFAULTS.keys())}")
        d = FORM_FACTOR_DEFAULTS[ff]
        return {
            "form_factor": ff,
            "mass_kg": float(self.mass_kg if self.mass_kg is not None else d["mass_kg"]),
            "inertia_diag_kgm2": tuple(self.inertia_diag_kgm2 or d["inertia_diag_kgm2"]),
            "face_areas_m2": tuple(self.face_areas_m2 or d["face_areas_m2"]),
            "solar_panel_faces": tuple(self.solar_panel_faces or d["solar_panel_faces"]),
            "solar_cell_eff_25c": float(self.solar_cell_eff_25c),
            "solar_packing_factor": float(self.solar_packing_factor),
            "cp_cm_offset_m": tuple(self.cp_cm_offset_m or d["cp_cm_offset_m"]),
            "residual_dipole_Am2": tuple(self.residual_dipole_Am2),
        }


@dataclass
class BOMConfig:
    """Hardware Bill-of-Materials referencing cubesat_sim.catalog entries."""

    obc_mcu: str = "STM32F103C8T6"
    adcs_mcu: str = "STM32F411CEU6"
    imu: str = "MPU6050"
    magnetometer: str = "QMC5883L"
    sun_sensor: str = "BPW34_6FACE"
    power_sensor: str = "INA219"
    temp_sensor: str = "DS18B20"
    battery: str = "NCR18650B_2S1P"
    reg_3v3: str = "MP1584_BUCK"
    reg_5v0: str = "LM2596_BUCK"
    reaction_wheels: str = "RW_BLDC_2204_AS5600"
    magnetorquers: str = "MTQ_AIRCORE_DRV8833"
    gps: str = "NEO6M"
    comms: str = "SX1278_LORA"
    payload: str = "ESP32_CAM_OV2640"
    charger: str = "CN3791_MPPT"
    adc_interface: str = "INTERNAL_MCU_ADC"
    heater: str = "BATT_HEATER_2W_MOSFET"

    def resolve_specs(self) -> Dict[str, Any]:
        return {
            "obc_mcu": get_component("mcu", self.obc_mcu),
            "adcs_mcu": get_component("mcu", self.adcs_mcu),
            "imu": get_component("imu", self.imu),
            "magnetometer": get_component("magnetometer", self.magnetometer),
            "sun_sensor": get_component("sun_sensor", self.sun_sensor),
            "power_sensor": get_component("power_sensor", self.power_sensor),
            "temp_sensor": get_component("temp_sensor", self.temp_sensor),
            "battery": get_component("battery", self.battery),
            "reg_3v3": get_component("regulator", self.reg_3v3),
            "reg_5v0": get_component("regulator", self.reg_5v0),
            "reaction_wheels": get_component("reaction_wheels", self.reaction_wheels),
            "magnetorquers": get_component("magnetorquers", self.magnetorquers),
            "gps": get_component("gps", self.gps),
            "comms": get_component("comms", self.comms),
            "payload": get_component("payload", self.payload),
            "charger": get_component("charger", self.charger),
            "adc_interface": get_component("adc_interface", self.adc_interface),
            "heater": get_component("heater", self.heater),
        }


@dataclass
class BusTopologyConfig:
    """Physical bus wiring and OBC<->ADCS inter-MCU link parameters."""

    imu_bus: str = "I2C1"
    mag_bus: str = "I2C1"
    sun_bus: str = "ADC1"
    power_bus: str = "I2C2"
    temp_bus: str = "1WIRE"
    i2c_mux: str = "NONE"  # "NONE" or "TCA9548A"
    adcs_obc_link: str = "UART"
    adcs_obc_drop_rate: float = 0.012
    i2c_pullup_noise: float = 0.002
    ground_bounce_ohm: float = 0.015

    def validate(self) -> None:
        valid_links = {"UART", "CAN", "SPI", "I2C"}
        if self.adcs_obc_link.upper() not in valid_links:
            raise ValueError(f"Unsupported adcs_obc_link '{self.adcs_obc_link}'. Valid: {sorted(valid_links)}")
        valid_mux = {"NONE", "TCA9548A"}
        if self.i2c_mux.upper() not in valid_mux:
            raise ValueError(f"Unsupported i2c_mux '{self.i2c_mux}'. Valid: {sorted(valid_mux)}")


@dataclass
class FaultEvent:
    """Scheduled fault injection scenario."""

    fault_type: str
    start_s: float
    duration_s: float
    severity: float = 1.0
    onset: str = "abrupt"  # "abrupt", "ramp", "intermittent"
    target_axis_or_bus: Optional[str] = None

    def validate(self) -> None:
        parse_fault_type(self.fault_type)
        if self.onset.lower() not in {"abrupt", "ramp", "intermittent"}:
            raise ValueError(f"Invalid onset '{self.onset}'. Must be abrupt, ramp, or intermittent.")


@dataclass
class MissionConfig:
    """Complete self-contained mission specification for simulation."""

    name: str = "EgyptSat_Default"
    orbit: OrbitConfig = field(default_factory=OrbitConfig)
    structure: StructureConfig = field(default_factory=StructureConfig)
    bom: BOMConfig = field(default_factory=BOMConfig)
    topology: BusTopologyConfig = field(default_factory=BusTopologyConfig)
    sampling_hz: float = 1.0
    duration_hours: float = 6.0
    seed: int = 42
    ground_station_lat_deg: float = 30.0444  # Cairo
    ground_station_lon_deg: float = 31.2357
    faults: List[FaultEvent] = field(default_factory=list)
    domain_randomize: bool = True
    environment_mode: str = "ORBIT"  # "ORBIT", "FLATSAT_CAIRO", "FLATSAT_CUSTOM"
    initial_tipoff_dps: float = 0.5
    deploy_burnwire_s: Optional[float] = None
    custom_components: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def validate(self) -> None:
        if self.custom_components:
            register_components_from_dict(self.custom_components)
        env_m = self.environment_mode.strip().upper()
        if env_m not in {"ORBIT", "FLATSAT_CAIRO", "FLATSAT_CUSTOM"}:
            raise ValueError(f"Unsupported environment_mode '{self.environment_mode}'.")
        self.structure.resolved()
        self.bom.resolve_specs()
        self.topology.validate()
        for f in self.faults:
            f.validate()
        if self.sampling_hz <= 0.0:
            raise ValueError("sampling_hz must be > 0.")
        if self.duration_hours <= 0.0:
            raise ValueError("duration_hours must be > 0.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MissionConfig":
        custom_components = dict(data.get("custom_components", {}) or {})
        if custom_components:
            register_components_from_dict(custom_components)
        orbit = OrbitConfig(**data.get("orbit", {}))
        st_raw = dict(data.get("structure", {}))
        for k in ("inertia_diag_kgm2", "face_areas_m2", "solar_panel_faces", "cp_cm_offset_m", "residual_dipole_Am2"):
            if k in st_raw and isinstance(st_raw[k], list):
                st_raw[k] = tuple(st_raw[k])
        structure = StructureConfig(**st_raw)
        bom = BOMConfig(**data.get("bom", {}))
        topology = BusTopologyConfig(**data.get("topology", {}))
        faults = [FaultEvent(**f) for f in data.get("faults", [])]
        cfg = cls(
            name=data.get("name", "Custom_Mission"),
            orbit=orbit,
            structure=structure,
            bom=bom,
            topology=topology,
            sampling_hz=float(data.get("sampling_hz", 1.0)),
            duration_hours=float(data.get("duration_hours", 6.0)),
            seed=int(data.get("seed", 42)),
            ground_station_lat_deg=float(data.get("ground_station_lat_deg", 30.0444)),
            ground_station_lon_deg=float(data.get("ground_station_lon_deg", 31.2357)),
            faults=faults,
            domain_randomize=bool(data.get("domain_randomize", True)),
            environment_mode=str(data.get("environment_mode", "ORBIT")),
            initial_tipoff_dps=float(data.get("initial_tipoff_dps", 0.5)),
            deploy_burnwire_s=float(data["deploy_burnwire_s"]) if data.get("deploy_burnwire_s") is not None else None,
            custom_components=custom_components,
        )
        cfg.validate()
        return cfg

    def to_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, path: str) -> "MissionConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)
