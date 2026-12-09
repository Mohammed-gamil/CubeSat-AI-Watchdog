"""OrbitFiLM-TCN v2.1 + Hybrid Variance-Adaptive Prognostics Engine for CubeSat FDIR."""

from .model import (
    OrbitFiLMBlock,
    OrbitFiLMTCN,
    beta_nll_loss,
    count_stm32_footprint,
    quantize_state_dict_int8,
)
from .dataset import (
    DYNAMIC_CHANNEL_MASK,
    SUBSYSTEM_CHANNELS,
    SUBSYSTEM_NAMES,
    RobustBaselineNormalizer,
    OrbitWindowDataset,
    generate_cubesat_corpus,
    load_nasa_smap_msl_if_available,
)
from .prognostics import (
    FDIRState,
    FDIRPrognosticsEngine,
    SubsystemCalib,
)

__all__ = [
    "OrbitFiLMBlock",
    "OrbitFiLMTCN",
    "beta_nll_loss",
    "count_stm32_footprint",
    "quantize_state_dict_int8",
    "DYNAMIC_CHANNEL_MASK",
    "SUBSYSTEM_CHANNELS",
    "SUBSYSTEM_NAMES",
    "RobustBaselineNormalizer",
    "OrbitWindowDataset",
    "generate_cubesat_corpus",
    "load_nasa_smap_msl_if_available",
    "FDIRState",
    "FDIRPrognosticsEngine",
    "SubsystemCalib",
]
