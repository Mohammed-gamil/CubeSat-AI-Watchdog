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

---

## 6. 1-Orbit Unsupervised Calibration (No Neural Retraining)
When deploying onto a new CubeSat bus, inclination, or `FLATSAT_CAIRO` bench without retraining neural weights:
1. **Collect 1 clean commissioning orbit** (~90 min = `5,400` samples @ `1 Hz` with nominal mode transitions and zero fault labels).
2. **Update statistical calibration only** (frozen `Median/MAD` channel scales `m_s, \varsigma_s`, Ledoit-Wolf Shrinkage Mahalanobis `L_s`, residual quantiles, and the 8-lag DC-removed Spectral Guard subspace) using `fdir_ai/prognostics.py` (`calibrate_from_clean_mission` / `OrbitPrognosticsEngine` calibration flow used in `fdir_ai/eval_benchmark.py`).
3. **Re-export C99 constants** to `Core/Inc/fdir_weights.h` and verify on hardware:
   ```bash
   python -u -m fdir_ai.eval_benchmark
   python -u -m fdir_ai.export_stm32
   ```
This preserves `orbit_film_tcn_v2.pt` weights intact while cutting clean-orbit FPR (e.g., from `0.38%` pure zero-shot down to `0.17%`).

---

## 7. General Fine-Tuning & Retraining (`OrbitFiLM-TCN v2.1`)
If your spacecraft uses a fundamentally different telemetry schema or sampling regime and you want to retrain or fine-tune the backbone:
1. **Prepare or regenerate training missions** (12+ clean multi-orbit missions by default, or add your custom YAML/NPZ telemetry in `fdir_ai/dataset.py`).
2. **Run QAT training** (includes Context Dropout, denoising input perturbations, $\beta$-NLL uncertainty, and INT8 fake quantization in the final 25% of epochs):
   ```bash
   python -u -m fdir_ai.train_backbone --epochs 24 --batch-size 512 --lr 2e-3 --n-train 12 --duration-h 3.0
   ```
   *(Pass `--force-regen` to rebuild cached `.npz` training splits after modifying `cubesat_sim` or YAML components.)*
3. **Verify & Export to STM32:**
   ```bash
   python -u -m fdir_ai.eval_benchmark
   python -u -m fdir_ai.export_stm32
   ```
