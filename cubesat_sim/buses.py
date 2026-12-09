"""Embedded bus topology, shared I2C lockups, 12-bit MCU ADC, and dual-STM32 link."""

from __future__ import annotations

from typing import Dict
import numpy as np

from .catalog import ADCInterfaceSpec, MCUSpec
from .config import BusTopologyConfig
from .faults import FaultEffects


class BusController:
    """Models I2C/SPI/UART/1WIRE shared buses, TCA9548A mux, ADS1115/MCU ADC, and dual-STM32 link."""

    def __init__(
        self,
        topology: BusTopologyConfig,
        obc_mcu: MCUSpec,
        adcs_mcu: MCUSpec,
        rng: np.random.Generator,
        adc_interface: ADCInterfaceSpec | None = None,
    ):
        self.topology = topology
        self.obc_mcu = obc_mcu
        self.adcs_mcu = adcs_mcu
        self.rng = rng
        self.adc_interface = adc_interface

        self._last_bus_values: Dict[str, np.ndarray] = {}
        self._last_adcs_frame: np.ndarray | None = None
        self._adcs_hb: int = 0
        self._i2c_err_cnt: int = 0
        self._step_i2c_errs: int = 0

    def apply_bus_effects(
        self,
        bus_name: str,
        device_name: str,
        value: np.ndarray,
        v_3v3_actual_V: float,
        fault: FaultEffects,
    ) -> np.ndarray:
        """Apply shared bus lockup, TCA9548A mux freeze, ADC Vref/INL artifacts, or I2C pull-up noise."""
        b = bus_name.strip().upper()
        key = f"{b}_{device_name}"

        mux_locked = fault.i2c_mux_freeze and (self.topology.i2c_mux.upper() == "TCA9548A") and b.startswith("I2C")
        adc_bus_locked = (
            b.startswith("ADC")
            and self.adc_interface is not None
            and self.adc_interface.bus.upper() in fault.locked_buses
        )
        if b in fault.locked_buses or mux_locked or adc_bus_locked:
            self._i2c_err_cnt += 1
            self._step_i2c_errs += 1
            if key in self._last_bus_values:
                return self._last_bus_values[key].copy()

        out = value.astype(np.float64, copy=True)

        # Analog ADC channels reflect either ADS1115 (16-bit isolated) or internal MCU ADC (Vref-coupled!)
        if b.startswith("ADC"):
            vref_coupled = self.adc_interface.vref_coupled if self.adc_interface is not None else True
            adc_bits = self.adc_interface.bits if self.adc_interface is not None else self.obc_mcu.adc_bits
            adc_inl = self.adc_interface.inl_lsb if self.adc_interface is not None else self.obc_mcu.adc_inl_lsb
            if vref_coupled:
                vref_ratio = 3.3 / max(v_3v3_actual_V, 2.2)
                out = out * vref_ratio
            inl_noise = float(self.rng.normal(0.0, adc_inl / float((1 << adc_bits) - 1)))
            out = out + inl_noise
        elif b.startswith("I2C"):
            out = out + self.rng.normal(0.0, self.topology.i2c_pullup_noise, out.shape)

        self._last_bus_values[key] = out.copy()
        return out

    def transfer_adcs_to_obc(
        self,
        adcs_frame: np.ndarray,
        fault: FaultEffects,
        v_3v3_adcs_V: float,
    ) -> tuple[np.ndarray, float, float, float]:
        """Simulate packet transmission from ADCS STM32 to OBC STM32.

        Returns:
            (received_adcs_frame, hb_delta, link_ok, delta_i2c_err)
        """
        step_errs = float(self._step_i2c_errs)
        self._step_i2c_errs = 0

        brownout_freeze = v_3v3_adcs_V < 2.25
        if fault.adcs_mcu_freeze or brownout_freeze:
            hb_delta = 0.0
            link_ok = 0.0
            frame_out = self._last_adcs_frame.copy() if self._last_adcs_frame is not None else adcs_frame.copy()
            return frame_out, hb_delta, link_ok, step_errs

        # Natural transient UART/SPI packet drop (1 step)
        if self._last_adcs_frame is not None and self.rng.random() < self.topology.adcs_obc_drop_rate:
            return self._last_adcs_frame.copy(), 0.0, 0.0, step_errs

        prev_hb = self._adcs_hb
        self._adcs_hb = (self._adcs_hb + 1) % 256
        hb_delta = float((self._adcs_hb - prev_hb) % 256)
        self._last_adcs_frame = adcs_frame.copy()
        return adcs_frame.copy(), hb_delta, 1.0, step_errs
