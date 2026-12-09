"""Unit checks for causality, QAT quantization, STM32 memory budget, and exact horizon alignment."""

from __future__ import annotations

import numpy as np
import torch

from fdir_ai.dataset import RobustBaselineNormalizer
from fdir_ai.model import (
    OrbitFiLMTCN,
    beta_nll_loss,
    count_stm32_footprint,
    quantize_state_dict_int8,
)
from fdir_ai.prognostics import FDIRPrognosticsEngine, PrognosticsConfig


def main() -> None:
    # 1. Exact strict causality check: perturbing future index t > t0 must NOT change earlier outputs (impossible for causal conv at last step t_end)
    m_short = OrbitFiLMTCN(long_horizon_heads=False).eval()
    m_long = OrbitFiLMTCN(long_horizon_heads=True).eval()

    x = torch.randn(2, 8, 32)
    c = torch.zeros(2, 10)
    # Identity initialization check: at c=0, gamma=1 and beta=0
    g, b = m_long.film(c)
    assert torch.allclose(g, torch.ones_like(g)), "FiLM gamma not initialized to identity!"
    assert torch.allclose(b, torch.zeros_like(b)), "FiLM beta not initialized to zero!"

    # Causal conv check at interior step: changing x[:, :, 20:] must not alter stem output[:, :, :20]
    x2 = x.clone()
    x2[:, :, 20:] += 99.0
    s1 = m_long.stem(x)[:, :, :20]
    s2 = m_long.stem(x2)[:, :, :20]
    assert torch.allclose(s1, s2, atol=1e-6), "Stem convolution leaked future samples!"

    # 2. QAT forward + Beta-NLL backward check
    m_long.train()
    m_long.set_qat(True)
    out = m_long(x, torch.randn(2, 10))
    loss = beta_nll_loss(out["pred"][:, :8], torch.randn(2, 8), out["log_var"], beta=0.5)
    loss.backward()
    assert torch.isfinite(loss), "Non-finite beta-NLL loss under QAT!"
    m_long.eval()

    # 3. Quantize & Verify exact STM32 budget
    fp = count_stm32_footprint(m_short, m_long)
    assert fp["total_flash_kb"] <= 12.0, f"Model Flash exceeded budget: {fp['total_flash_kb']:.2f} KB"
    assert fp["total_sram_kb"] <= 14.5, f"AI+Prognostics SRAM exceeded budget: {fp['total_sram_kb']:.2f} KB"
    qdict = quantize_state_dict_int8(m_long)
    assert "stem" in qdict and qdict["stem"]["weight_int8"].dtype == np.int8

    # 4. Exact horizon alignment check with synthetic step impulse at t = 100
    eng = FDIRPrognosticsEngine(m_short, m_long, cfg=PrognosticsConfig(quantize_ring_q11=False), device="cpu")
    z = np.zeros((200, 4, 8), dtype=np.float32)
    z[100, 0, 0] = 8.0
    c_orb = np.zeros((200, 10), dtype=np.float32)
    preds = eng._run_tcn_sequence(z, c_orb)
    res = eng._compute_aligned_residuals(z, preds)
    # Before t=100, z[99] knows nothing about t=100, so residual at t=100 must spike directly at t=100!
    assert abs(res["r4"][99, 0, 0]) < 1.0, "Pre-impulse residual leaked!"
    assert abs(res["r4"][100, 0, 0]) > 5.0, f"H=4 residual misaligned at impulse t=100: {res['r4'][100,0,0]}"
    assert abs(res["r16"][100, 0, 0]) > 3.0, f"H=16 residual misaligned at impulse t=100: {res['r16'][100,0,0]}"

    print(
        f"[verify_unit] ALL CHECKS PASSED | Flash={fp['total_flash_kb']:.2f} KB ({fp['total_flash_bytes']} B) | "
        f"SRAM={fp['total_sram_kb']:.2f} KB ({fp['total_sram_bytes']} B)"
    )


if __name__ == "__main__":
    main()
