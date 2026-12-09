# OrbitFiLM-TCN v2.1: Orbit-Conditioned CubeSat FDIR & Early Prognostics

[![Paper](https://img.shields.io/badge/Paper-PDF-1B365D)](paper/main.pdf)
[![arXiv Bundle](https://img.shields.io/badge/arXiv-Submission_Tarball-0D9488)](paper/arxiv_submission.tar.gz)
[![Hugging Face Bundle](https://img.shields.io/badge/HuggingFace-Model_Bundle-D97706)](hf_release/README.md)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-475569)](LICENSE)

> **Guides:** [How to Use (`USAGE.md`)](USAGE.md) | [Contributing & Adding Hardware (`CONTRIBUTING.md`)](CONTRIBUTING.md)

**OrbitFiLM-TCN v2.1** is an orbit-conditioned, zero-shot and few-shot Fault Detection, Isolation, and Recovery (FDIR) and Prognostics and Health Management (PHM) framework built specifically for ultra-constrained, FPU-less spacecraft flight computers (**STM32F103C8T6**, ARM Cortex-M3 @ 72 MHz, 64 KB Flash / 20 KB SRAM).

---

## Key Verified Performance (Zero Point-Adjustment)

| Benchmark / Target | Verified Result | Notes |
|---|---:|---|
| **CubeSat Unseen Missions** | **0.736 Mean Event F1** | Reaches `1.000` on unseen mixed-orbit & `FLATSAT_CAIRO` |
| **Clean Orbit False Positive Rate** | **0.17% (1-Orbit) / 0.38% (ZS)** | Strictly zero test-label tuning |
| **Gradual 600 s Degradation Lead** | **139.0 s Mean Lead** | Dual-timescale MEWMA + Huber-clipped two-sided CUSUM |
| **Compound Drift (`1.5σ` / `2.0σ`)** | **50.0% / 62.5% Catch** | Shrinkage Mahalanobis (`L_s`) + `χ²_32` fusion |
| **Intermittent 20 s Burst Recall** | **100.0%** | Capped Leaky Persistence Counter (`+1 / -1`) |
| **ESA OPS-SAT (`OPSSAT-AD`, `c_orb=0`)** | **0.416 F1 / 0.701 ROC-AUC** | `1.20%` nominal FPR (8-Lag DC-Removed Spectral Guard) |
| **NASA SMAP / MSL (`c_orb=0`)** | **0.519 / 0.549 Event F1** | VUS-PR `0.416 / 0.353`, Point Recall `76.7% / 84.2%` |
| **STM32F103C8T6 Live 600-Frame HIL** | **23.90 ms avg / 99.83% Parity** | Complete ELF: **22.49 KB Flash / 16.33 KB SRAM** (`2.39%` of 1 Hz budget) |

---

## Repository Structure

```text
├── cubesat_sim/          # Multi-orbit 1U–6U CubeSat digital twin (SGP4, IGRF-13, RK4 ADCS, 6-node thermal, 18 faults)
├── fdir_ai/              # OrbitFiLM-TCN v2.1 PyTorch INT8 QAT training, prognostics engine, HIL & flight benchmarks
│   ├── checkpoints/      # Frozen INT8 QAT model checkpoint (orbit_film_tcn_v2.pt, 51.6 KB)
│   └── results/          # Verified JSON outputs & live HIL stream
├── Core/                 # Bare-metal C99 STM32F103C8T6 firmware (O(1) Causal TCN Cache, pure int32 MLA, zero libm.a)
├── hf_release/           # Ready-to-upload Hugging Face model card, config.json, weights & metrics bundle
├── paper/                # IEEE-style LaTeX source (main.tex), compiled main.pdf, vector PDFs & arxiv_submission.tar.gz
└── tests/                # Unit and simulation validation suites
```

---

## Quick Start

### 1. Install Python Dependencies & Verify Unit Checks
```bash
pip install -r requirements.txt
python -m unittest discover -s tests
```

### 2. Run CubeSat Evaluation & Real-Flight Stress Tests
```bash
python -u -m fdir_ai.eval_benchmark
python -u -m fdir_ai.stress_test_real_flight
```

### 3. Live STM32F103 Hardware-in-the-Loop (USART1 @ 115200 baud)
```bash
python -u -m fdir_ai.export_stm32
python -u -m fdir_ai.stm32_hil_v2 --port COM6 --baud 115200 --pub-fig paper/figs/fig_stm32_hil.pdf
```

---

## Publication & Model Release Bundles

- **Preprint PDF:** [`paper/main.pdf`](paper/main.pdf)
- **arXiv Upload Archive:** [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz) — standalone-verified package containing `\pdfoutput=1`, `main.tex`, precompiled `main.bbl`, `references.bib`, and `figs/`.
- **Hugging Face Checkpoints (`hf_release/`):**
  ```bash
  huggingface-cli login   # or export HF_TOKEN=...
  python hf_release/upload_to_hf.py
  ```

---

## License & Mandatory Attribution

This repository is licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)) with a mandatory [`NOTICE`](NOTICE) file and [`CITATION.cff`](CITATION.cff):
- **Owner / Author:** **Mohammed-gamil** (`https://github.com/Mohammed-gamil/CubeSat-AI-Watchdog`)
- Any redistribution, fork, binary release, or derivative work using this code, firmware, or pretrained checkpoints **must retain** the [`NOTICE`](NOTICE) attribution identifying **Mohammed-gamil** as the original owner under Apache-2.0 Section 4(c)–(d).
