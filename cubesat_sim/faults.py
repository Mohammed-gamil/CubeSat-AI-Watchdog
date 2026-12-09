"""16-Mode Physical & Embedded CubeSat Fault Injector.

Models realistic fault progressions (abrupt, ramp/degradation, intermittent)
and maps each fault mode to its owning FDIR subsystem and affected channels,
plus natural non-fault transient radiation SEUs and UART framing drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Set, Tuple


class FaultSubsystem(IntEnum):
    EPS = 0
    ADCS = 1
    THM = 2
    OBC = 3


class FaultType(IntEnum):
    NOMINAL = 0
    RW_FRICTION_STALL = 1
    RW_SPEED_RUNAWAY = 2
    GYRO_BIAS_DRIFT = 3
    MAG_HARD_IRON_SHIFT = 4
    SUN_SENSOR_DARK_LEAK = 5
    SOLAR_CELL_DEGRADATION = 6
    BATTERY_INTERNAL_RES_HIGH = 7
    BATTERY_COLD_CUTOFF_FAULT = 8
    RAIL_3V3_BROWNOUT = 9
    RAIL_5V0_BROWNOUT = 10
    SENSOR_FLATLINE_I2C_LOCKUP = 11
    ADCS_MCU_FREEZE_DESYNC = 12
    MTQ_COIL_OPEN_SHORT = 13
    THERMAL_RUNAWAY_HEATER_STUCK = 14
    GPS_SPOOF_OR_LOSS = 15
    COMMS_PA_OVERCURRENT = 16
    PAYLOAD_OVERCURRENT_LATCHUP = 17
    I2C_MUX_CHANNEL_FREEZE = 18


FAULT_SUBSYSTEM_MAP: Dict[FaultType, FaultSubsystem] = {
    FaultType.NOMINAL: FaultSubsystem.OBC,
    FaultType.RW_FRICTION_STALL: FaultSubsystem.ADCS,
    FaultType.RW_SPEED_RUNAWAY: FaultSubsystem.ADCS,
    FaultType.GYRO_BIAS_DRIFT: FaultSubsystem.ADCS,
    FaultType.MAG_HARD_IRON_SHIFT: FaultSubsystem.ADCS,
    FaultType.SUN_SENSOR_DARK_LEAK: FaultSubsystem.THM,
    FaultType.SOLAR_CELL_DEGRADATION: FaultSubsystem.EPS,
    FaultType.BATTERY_INTERNAL_RES_HIGH: FaultSubsystem.EPS,
    FaultType.BATTERY_COLD_CUTOFF_FAULT: FaultSubsystem.EPS,
    FaultType.RAIL_3V3_BROWNOUT: FaultSubsystem.EPS,
    FaultType.RAIL_5V0_BROWNOUT: FaultSubsystem.EPS,
    FaultType.SENSOR_FLATLINE_I2C_LOCKUP: FaultSubsystem.ADCS,
    FaultType.ADCS_MCU_FREEZE_DESYNC: FaultSubsystem.OBC,
    FaultType.MTQ_COIL_OPEN_SHORT: FaultSubsystem.ADCS,
    FaultType.THERMAL_RUNAWAY_HEATER_STUCK: FaultSubsystem.THM,
    FaultType.GPS_SPOOF_OR_LOSS: FaultSubsystem.OBC,
    FaultType.COMMS_PA_OVERCURRENT: FaultSubsystem.OBC,
    FaultType.PAYLOAD_OVERCURRENT_LATCHUP: FaultSubsystem.OBC,
    FaultType.I2C_MUX_CHANNEL_FREEZE: FaultSubsystem.EPS,
}


def parse_fault_type(name: str | int | FaultType) -> FaultType:
    """Resolve a fault name, enum, or integer ID into FaultType."""
    if isinstance(name, FaultType):
        return name
    if isinstance(name, int):
        return FaultType(name)
    key = str(name).strip().upper()
    if key in FaultType.__members__:
        return FaultType[key]
    raise ValueError(f"Unknown fault_type '{name}'. Valid: {list(FaultType.__members__.keys())}")


@dataclass
class FaultEffects:
    """Instantaneous physical & embedded fault multipliers/offsets at time t."""

    active_fault_id: int = 0
    active_subsystem: int = int(FaultSubsystem.OBC)
    severity: float = 0.0

    # Actuator faults
    rw_friction_mult: float = 1.0
    rw_stall_axis: Optional[int] = None
    rw_runaway_axis: Optional[int] = None
    mtq_open_axis: Optional[int] = None
    mtq_short_axis: Optional[int] = None

    # Sensor faults
    gyro_bias_offset_dps: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mag_hard_iron_shift_uT: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    sun_dark_leak_norm: float = 0.0
    sun_bias_offset: float = 0.0

    # EPS faults
    solar_degrad_factor: float = 1.0
    batt_r_int_mult: float = 1.0
    force_charge_cutoff: bool = False
    rail_3v3_droop_V: float = 0.0
    rail_5v0_droop_V: float = 0.0

    # Thermal / OBC / Bus / Payload faults
    thermal_extra_heat_W: float = 0.0
    thermal_target_node: int = 1  # default eps_batt
    heater_stuck_on: bool = False
    locked_buses: Set[str] = field(default_factory=set)
    i2c_mux_freeze: bool = False
    adcs_mcu_freeze: bool = False
    gps_spoof: bool = False
    comms_pa_extra_mA: float = 0.0
    payload_extra_mA: float = 0.0


def _axis_from_target(target: Optional[str], default: int = 0) -> int:
    if target is None:
        return default
    t = target.strip().upper()
    if t in ("X", "0"):
        return 0
    if t in ("Y", "1"):
        return 1
    if t in ("Z", "2"):
        return 2
    return default


def _envelope(t_sec: float, start_s: float, duration_s: float, onset: str, severity: float) -> float:
    """Compute instantaneous severity envelope in [0, severity]."""
    if t_sec < start_s or t_sec >= (start_s + duration_s):
        return 0.0
    elapsed = t_sec - start_s
    onset_l = onset.strip().lower()
    if onset_l == "ramp":
        ramp_t = max(min(duration_s * 0.4, 90.0), 5.0)
        frac = min(1.0, elapsed / ramp_t)
        return severity * frac
    if onset_l == "intermittent":
        # 20s on / 10s off cycle
        return severity if (int(elapsed) % 30) < 20 else 0.0
    return severity


class FaultManager:
    """Evaluates scheduled MissionConfig fault events into instantaneous effects."""

    def __init__(self, events: List[object]):
        self.events = list(events)

    def evaluate(self, t_sec: float) -> FaultEffects:
        eff = FaultEffects()
        for ev in self.events:
            ft = parse_fault_type(ev.fault_type)
            if ft == FaultType.NOMINAL:
                continue
            sev = _envelope(t_sec, ev.start_s, ev.duration_s, ev.onset, ev.severity)
            if sev <= 0.0:
                continue

            # Record primary active fault label (first active or highest severity)
            if eff.active_fault_id == 0 or sev > eff.severity:
                eff.active_fault_id = int(ft)
                eff.active_subsystem = int(FAULT_SUBSYSTEM_MAP[ft])
                eff.severity = sev

            if ft == FaultType.RW_FRICTION_STALL:
                eff.rw_friction_mult = max(eff.rw_friction_mult, 1.0 + 18.0 * sev)
                eff.rw_stall_axis = _axis_from_target(ev.target_axis_or_bus, default=0)

            elif ft == FaultType.RW_SPEED_RUNAWAY:
                eff.rw_runaway_axis = _axis_from_target(ev.target_axis_or_bus, default=0)

            elif ft == FaultType.GYRO_BIAS_DRIFT:
                eff.gyro_bias_offset_dps = (
                    eff.gyro_bias_offset_dps[0] + 6.5 * sev,
                    eff.gyro_bias_offset_dps[1] - 4.8 * sev,
                    eff.gyro_bias_offset_dps[2] + 3.2 * sev,
                )

            elif ft == FaultType.MAG_HARD_IRON_SHIFT:
                eff.mag_hard_iron_shift_uT = (
                    eff.mag_hard_iron_shift_uT[0] + 35.0 * sev,
                    eff.mag_hard_iron_shift_uT[1] - 28.0 * sev,
                    eff.mag_hard_iron_shift_uT[2] + 22.0 * sev,
                )

            elif ft == FaultType.SUN_SENSOR_DARK_LEAK:
                eff.sun_dark_leak_norm += 0.35 * sev
                eff.sun_bias_offset += 0.28 * sev

            elif ft == FaultType.SOLAR_CELL_DEGRADATION:
                eff.solar_degrad_factor = min(eff.solar_degrad_factor, max(0.15, 1.0 - 0.65 * sev))

            elif ft == FaultType.BATTERY_INTERNAL_RES_HIGH:
                eff.batt_r_int_mult = max(eff.batt_r_int_mult, 1.0 + 7.5 * sev)

            elif ft == FaultType.BATTERY_COLD_CUTOFF_FAULT:
                eff.force_charge_cutoff = True

            elif ft == FaultType.RAIL_3V3_BROWNOUT:
                eff.rail_3v3_droop_V = max(eff.rail_3v3_droop_V, 0.75 * sev)

            elif ft == FaultType.RAIL_5V0_BROWNOUT:
                eff.rail_5v0_droop_V = max(eff.rail_5v0_droop_V, 1.35 * sev)

            elif ft == FaultType.SENSOR_FLATLINE_I2C_LOCKUP:
                bus_name = (ev.target_axis_or_bus or "I2C1").strip().upper()
                eff.locked_buses.add(bus_name)

            elif ft == FaultType.ADCS_MCU_FREEZE_DESYNC:
                eff.adcs_mcu_freeze = True

            elif ft == FaultType.MTQ_COIL_OPEN_SHORT:
                tgt = (ev.target_axis_or_bus or "SHORT_X").strip().upper()
                ax = 1 if "Y" in tgt else (2 if "Z" in tgt else 0)
                if "OPEN" in tgt:
                    eff.mtq_open_axis = ax
                else:
                    eff.mtq_short_axis = ax

            elif ft == FaultType.THERMAL_RUNAWAY_HEATER_STUCK:
                eff.thermal_extra_heat_W += 6.5 * sev
                tgt = (ev.target_axis_or_bus or "BATT").strip().upper()
                if "OBC" in tgt:
                    eff.thermal_target_node = 2
                elif "ADCS" in tgt:
                    eff.thermal_target_node = 3
                elif "RW" in tgt or "ACT" in tgt:
                    eff.thermal_target_node = 4
                elif "COM" in tgt:
                    eff.thermal_target_node = 5
                else:
                    eff.thermal_target_node = 1
                    eff.heater_stuck_on = True

            elif ft == FaultType.GPS_SPOOF_OR_LOSS:
                eff.gps_spoof = True

            elif ft == FaultType.COMMS_PA_OVERCURRENT:
                eff.comms_pa_extra_mA += 220.0 * sev

            elif ft == FaultType.PAYLOAD_OVERCURRENT_LATCHUP:
                eff.payload_extra_mA += 480.0 * sev
                eff.thermal_extra_heat_W += 2.5 * sev
                eff.thermal_target_node = 5

            elif ft == FaultType.I2C_MUX_CHANNEL_FREEZE:
                eff.i2c_mux_freeze = True
                bus_name = (ev.target_axis_or_bus or "I2C2").strip().upper()
                eff.locked_buses.add(bus_name)

        return eff
