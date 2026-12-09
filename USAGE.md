# How to Use OrbitFiLM-TCN v2.1 & `cubesat_sim`

## 1. Environment Setup
```bash
git clone https://github.com/Mohammed-gamil/CubeSat-AI-Watchdog.git
cd CubeSat-AI-Watchdog
pip install -r requirements.txt
python -m unittest discover -s tests
```

## 2. Run the Multi-Orbit CubeSat Digital Twin
Simulate nominal or faulted 1U–6U CubeSat missions (or `FLATSAT_CAIRO` lab benchtop mode) using YAML configs:
```bash
python -m cubesat_sim.cli --config cubesat_sim/example_mission.yaml
python -m cubesat_sim.cli --config cubesat_sim/custom_components_example.yaml
```
Physics verification (SGP4, IGRF-13, quaternion conservation, 6-node thermal):
```bash
python -m cubesat_sim.verify_physics
```

## 3. Run FDIR Benchmarks & Real-Flight Stress Tests
Evaluate the frozen INT8 QAT model (`fdir_ai/checkpoints/orbit_film_tcn_v2.pt`) on unseen CubeSat orbits, slow degradation ramps, and compound multi-channel drifts:
```bash
python -u -m fdir_ai.eval_benchmark
```
Run the external NASA SMAP/MSL, ESA OPS-SAT (`OPSSAT-AD`), and 5-mode stress matrix:
```bash
python -u -m fdir_ai.stress_test_real_flight
```

## 4. Export C99 Weights & Run Live STM32F103C8T6 HIL
Export quantized weights, Shrinkage Mahalanobis matrices, and 8-lag Spectral Guard constants to `Core/Inc/fdir_weights.h` + `fdir_ai/results/stm32_hil_stream.npz`:
```bash
python -u -m fdir_ai.export_stm32
```
Stream 600 live telemetry frames over USART1 (`115200` baud) to the `STM32F103C8T6` and verify latency (`23.90 ms` avg) & state parity (`99.83%`):
```bash
python -u -m fdir_ai.stm32_hil_v2 --port COM6 --baud 115200 --pub-fig paper/figs/fig_stm32_hil.pdf
```

## 5. Load Pretrained Weights from Hugging Face
```python
from huggingface_hub import hf_hub_download
import torch

ckpt_path = hf_hub_download(
    repo_id="Medochi/OrbitFiLM-TCN-CubeSat-FDIR",
    filename="orbit_film_tcn_v2.pt",
)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
```
