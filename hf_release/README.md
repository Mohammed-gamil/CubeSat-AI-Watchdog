---
language: en
license: apache-2.0
tags:
- cubesat
- aerospace
- fdir
- prognostics
- tinyml
- stm32
- time-series
- anomaly-detection
---

# OrbitFiLM-TCN v2.1: Orbit-Conditioned CubeSat FDIR & Early Prognostics

Pretrained INT8 QAT checkpoint and bare-metal C99 weights header for **OrbitFiLM-TCN v2.1**, an autonomous Fault Detection, Isolation, and Recovery (FDIR) and Prognostics and Health Management (PHM) engine built to run end-to-end inside a **64 KB Flash / 20 KB SRAM ARM Cortex-M3 MCU (`STM32F103C8T6`)** with no hardware FPU.

## Included Files
- `orbit_film_tcn_v2.pt` — Frozen PyTorch INT8 Quantization-Aware Trained checkpoint (`51,614 B`) covering all 4 subsystems (EPS, ADCS, THM, OBC; 32 telemetry channels @ 1 Hz) conditioned on a leak-free 10-D orbital context vector `c_orb`.
- `fdir_weights.h` — Exported C99 INT8 weights, Q11/Q3 quantization scales, Shrinkage Mahalanobis matrices, and 8-lag PCA Spectral Guard subspace constants for bare-metal Cortex-M3 deployment.
- `config.json` — Model architecture and verified hardware/benchmark metadata.
- `benchmark_summary.json`, `real_flight_stress_test.json`, `stm32_hil_results.json` — Exact JSON outputs from evaluation, external flight transfer, and live STM32 hardware-in-the-loop (HIL) verification.

## Verified Results (Strictly Zero Point-Adjustment)

| Benchmark / Metric | Result | Notes |
|---|---:|---|
| CubeSat Unseen Missions (Mean Event F1) | **0.736** | Reaches `1.000` on unseen mixed-orbit & FlatSat Cairo |
| Clean Orbit False Positive Rate (1-Orbit Cal. / Pure ZS) | **0.17% / 0.38%** | Strictly zero test-label tuning |
| Slow 600 s Degradation Mean Lead Time | **139.0 s** | Across 4/5 held-out gradual ramps |
| Compound Multi-Channel Drift (`1.5σ` / `2.0σ` Catch) | **50.0% / 62.5%** | vs. 18.8% / 31.2% Max-Only & 6.2% PCA |
| Intermittent 20 s Fault Burst Recall | **100.0%** | Capped Leaky Persistence Counter |
| ESA OPS-SAT (`OPSSAT-AD`, `c_orb=0`, 529 segs) | **0.416 F1 / 0.701 ROC-AUC** | `1.20%` nominal FPR (Compact 8-Lag Spectral Guard) |
| NASA SMAP (55 ch, `c_orb=0`, Zero PA) | **0.519 Event F1** | VUS-PR `0.416`, Point Recall `76.7%` |
| NASA MSL (27 ch, `c_orb=0`, Zero PA) | **0.549 Event F1** | VUS-PR `0.353`, Point Recall `84.2%` |
| **STM32F103C8T6 Live 600-Frame HIL @ 72 MHz** | **23.90 ms / 99.83% Parity** | Complete ELF: **22.49 KB Flash / 16.33 KB SRAM** (`2.39%` of 1 Hz CPU budget) |

## Quick Usage (PyTorch & STM32 Upload)

```python
import torch

ckpt = torch.load("orbit_film_tcn_v2.pt", map_location="cpu", weights_only=False)
print("Loaded OrbitFiLM-TCN v2.1 keys:", list(ckpt.keys())[:10])
```

To publish or update this bundle on Hugging Face Hub after authenticating (`huggingface-cli login` or `HF_TOKEN`):

```bash
python hf_release/upload_to_hf.py
```

Source code & LaTeX paper: https://github.com/Mohammed-gamil/CubeSat-AI-Watchdog

## License & Mandatory Attribution
Licensed under **Apache License 2.0** (`LICENSE`) with mandatory `NOTICE` attribution: **Copyright 2026 Mohammed-gamil**. Any redistribution or derivative work must preserve this attribution notice.
