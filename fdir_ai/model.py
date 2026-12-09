"""OrbitFiLM-TCN v2.1 neural backbone with Causal Convolutions, OrbitFiLM, Beta-NLL, and INT8 QAT."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SymInt8FakeQuantSTE(torch.autograd.Function):
    """Straight-through per-tensor symmetric INT8 fake quantization matching C99 int8_t * scale."""

    @staticmethod
    def forward(ctx, w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        max_abs = w.detach().abs().max().clamp(min=1e-8)
        scale = max_abs / 127.0
        q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
        return q * scale, scale

    @staticmethod
    def backward(ctx, grad_w_q: torch.Tensor, grad_scale: Optional[torch.Tensor]):
        return grad_w_q


class FakeQuantCausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-only zero padding) with optional INT8 QAT."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_pad = (kernel_size - 1) * dilation
        self.weight = nn.Parameter(torch.empty(out_ch, in_ch, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.qat_enabled: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        w = _SymInt8FakeQuantSTE.apply(self.weight)[0] if self.qat_enabled else self.weight
        return F.conv1d(x, w, self.bias, dilation=self.dilation)


class FakeQuantLinear(nn.Module):
    """Linear layer with optional straight-through per-tensor INT8 weight fake quantization."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.qat_enabled: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _SymInt8FakeQuantSTE.apply(self.weight)[0] if self.qat_enabled else self.weight
        return F.linear(x, w, self.bias)


class OrbitFiLMBlock(nn.Module):
    """Identity-initialized FiLM conditioner: (1 + delta_gamma) * h + beta."""

    def __init__(self, ctx_dim: int = 10, hidden_dim: int = 16, feat_dim: int = 24):
        super().__init__()
        self.fc1 = FakeQuantLinear(ctx_dim, hidden_dim)
        self.fc2 = FakeQuantLinear(hidden_dim, 2 * feat_dim)
        # Identity initialization so c_orb=0 or early epochs preserve unmodulated features
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.feat_dim = feat_dim

    def forward(self, c_orb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc1(c_orb))
        out = self.fc2(h)
        d_gamma, beta = out[:, : self.feat_dim], out[:, self.feat_dim :]
        # Clamp delta_gamma gently to avoid instability under unseen context outliers
        d_gamma = torch.clamp(d_gamma, -0.75, 0.75)
        beta = torch.clamp(beta, -2.5, 2.5)
        return (1.0 + d_gamma).unsqueeze(-1), beta.unsqueeze(-1)


class OrbitFiLMTCN(nn.Module):
    """Compact STM32-ready Causal OrbitFiLM-TCN with shared bottleneck multi-horizon & Beta-NLL heads."""

    def __init__(
        self,
        in_ch: int = 8,
        ctx_dim: int = 10,
        stem_ch: int = 24,
        branch_ch: int = 12,
        enc_dim: int = 20,
        long_horizon_heads: bool = False,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.ctx_dim = ctx_dim
        self.stem_ch = stem_ch
        self.branch_ch = branch_ch
        self.enc_dim = enc_dim
        self.long_horizon_heads = long_horizon_heads

        self.stem = FakeQuantCausalConv1d(in_ch, stem_ch, kernel_size=3, dilation=1)
        self.film = OrbitFiLMBlock(ctx_dim=ctx_dim, hidden_dim=16, feat_dim=stem_ch)
        self.b_d1 = FakeQuantCausalConv1d(stem_ch, branch_ch, kernel_size=3, dilation=1)
        self.b_d3 = FakeQuantCausalConv1d(stem_ch, branch_ch, kernel_size=3, dilation=3)
        self.enc = FakeQuantLinear(4 * branch_ch, enc_dim)

        # Primary target head: [y_future (8), dy_future (8)]
        self.dec_main = FakeQuantLinear(enc_dim, 2 * in_ch)

        if long_horizon_heads:
            # Decimated H=64 value trend head + heteroscedastic aleatoric log_var head for H=16
            self.dec_h64 = FakeQuantLinear(enc_dim, in_ch)
            self.dec_logvar = FakeQuantLinear(enc_dim, in_ch)
            nn.init.zeros_(self.dec_logvar.weight)
            nn.init.constant_(self.dec_logvar.bias, -1.0)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, (FakeQuantCausalConv1d, FakeQuantLinear)):
                m.qat_enabled = enabled

    def forward(self, x_win: torch.Tensor, c_orb: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass: x_win [B, C=8, W=32], c_orb [B, 10] (defaults to zeros)."""
        bsz = x_win.shape[0]
        if c_orb is None:
            c_orb = torch.zeros(bsz, self.ctx_dim, device=x_win.device, dtype=x_win.dtype)

        h = F.relu(self.stem(x_win))
        gamma, beta = self.film(c_orb)
        h = gamma * h + beta

        b1 = F.relu(self.b_d1(h))
        b3 = F.relu(self.b_d3(h))
        cat = torch.cat([b1, b3], dim=1)  # [B, 24, W]

        pool = torch.cat([cat.mean(dim=-1), cat[:, :, -1]], dim=-1)  # DualPool [mean, last] -> [B, 48]
        z_enc = F.relu(self.enc(pool))  # [B, 20]

        out: Dict[str, torch.Tensor] = {"pred": self.dec_main(z_enc)}
        if self.long_horizon_heads:
            out["pred_h64"] = self.dec_h64(z_enc)
            raw_lv = self.dec_logvar(z_enc)
            # Smoothly bound log_var to [-2.4, +3.2] => sigma in [0.30, 4.95] (physical sensor noise floor)
            out["log_var"] = 0.4 + 2.8 * torch.tanh(raw_lv / 2.8)
        return out


def beta_nll_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 0.5,
) -> torch.Tensor:
    """Seitzer et al. (ICLR 2022) beta-NLL loss preventing variance collapse."""
    inv_var = torch.exp(-log_var)
    nll = 0.5 * (log_var + (target - pred) ** 2 * inv_var)
    if beta > 0.0:
        weight = torch.exp(beta * log_var).detach()
        nll = nll * weight
    return nll.mean()


def compute_short_loss(
    out: Dict[str, torch.Tensor],
    y_h4: torch.Tensor,
    dy_h4: torch.Tensor,
) -> torch.Tensor:
    target = torch.cat([y_h4, dy_h4], dim=-1)
    return F.smooth_l1_loss(out["pred"], target, beta=1.0)


def compute_long_loss(
    out: Dict[str, torch.Tensor],
    y_h16: torch.Tensor,
    dy_h16: torch.Tensor,
    y_h64: torch.Tensor,
    beta: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pred_y16 = out["pred"][:, : y_h16.shape[1]]
    pred_dy16 = out["pred"][:, y_h16.shape[1] :]
    loss_nll = beta_nll_loss(pred_y16, y_h16, out["log_var"], beta=beta)
    loss_dy = F.smooth_l1_loss(pred_dy16, dy_h16, beta=1.0)
    loss_h64 = F.smooth_l1_loss(out["pred_h64"], y_h64, beta=1.0)
    total = loss_nll + 0.5 * loss_dy + 0.5 * loss_h64
    parts = {
        "nll16": float(loss_nll.detach()),
        "dy16": float(loss_dy.detach()),
        "h64": float(loss_h64.detach()),
    }
    return total, parts


def quantize_state_dict_int8(model: nn.Module) -> Dict[str, Dict[str, object]]:
    """Export per-tensor symmetric INT8 weights, FP32 biases, and scales matching C99 structs."""
    exported: Dict[str, Dict[str, object]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (FakeQuantCausalConv1d, FakeQuantLinear)):
            w = mod.weight.detach().cpu().float()
            max_abs = float(w.abs().max().clamp(min=1e-8).item())
            scale = max_abs / 127.0
            w_q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
            exported[name] = {
                "weight_int8": w_q.numpy(),
                "bias_fp32": mod.bias.detach().cpu().float().numpy(),
                "scale_fp32": scale,
            }
    return exported


def count_stm32_footprint(short_model: OrbitFiLMTCN, long_model: OrbitFiLMTCN) -> Dict[str, float]:
    """Compute exact byte-level Flash and SRAM budget for STM32F103C8T6 across 4 subsystems."""

    def _model_flash_bytes(m: OrbitFiLMTCN) -> int:
        total = 0
        for mod in m.modules():
            if isinstance(mod, (FakeQuantCausalConv1d, FakeQuantLinear)):
                total += mod.weight.numel() * 1      # int8_t weight
                total += mod.bias.numel() * 4        # float32 bias
                total += 4                           # float32 per-tensor scale
        return total

    m4_bytes = _model_flash_bytes(short_model)
    m16_bytes = _model_flash_bytes(long_model)
    norm_bytes = 32 * 3 * 4          # 32 ch * (median, mad_scale, mu_res) float32
    mahal_bytes = 4 * 36 * 4         # 4 subsystems * lower-triangular 8x8 Cholesky float32
    total_flash_bytes = m4_bytes + m16_bytes + norm_bytes + mahal_bytes

    # SRAM across all 4 subsystems (shared scratchpad + Q11 ring buffers + uint8 logvar + CUSUM/MEWMA)
    scratchpad_bytes = 6144          # single shared float32 scratchpad (24*32*4 = 3072 B, padded double)
    win_buf_bytes = 4 * 8 * 32 * 4   # 4 subsystems * 8 ch * 32 win * float32 = 4096 B
    ring_h4_bytes = 4 * 4 * 8 * 2    # 4 * H4 * 8ch * int16 Q11 = 256 B
    ring_h16_bytes = 4 * 16 * 8 * 2  # 4 * H16 * 8ch * int16 Q11 = 1024 B
    ring_h64_bytes = 4 * 16 * 8 * 2  # 4 * 16 strided(4s) * 8ch * int16 Q11 = 1024 B
    ring_sig_bytes = 4 * 16 * 8 * 1  # 4 * H16 * 8ch * uint8 logvar = 512 B
    prog_state_bytes = 4 * 3 * 8 * 4 # C+, C-, MEWMA per channel = 768 B
    total_sram_bytes = (
        scratchpad_bytes
        + win_buf_bytes
        + ring_h4_bytes
        + ring_h16_bytes
        + ring_h64_bytes
        + ring_sig_bytes
        + prog_state_bytes
    )

    return {
        "m4_flash_bytes": m4_bytes,
        "m16_flash_bytes": m16_bytes,
        "norm_flash_bytes": norm_bytes,
        "mahal_flash_bytes": mahal_bytes,
        "total_flash_bytes": total_flash_bytes,
        "total_flash_kb": total_flash_bytes / 1024.0,
        "total_sram_bytes": total_sram_bytes,
        "total_sram_kb": total_sram_bytes / 1024.0,
        "m4_params": sum(p.numel() for p in short_model.parameters()),
        "m16_params": sum(p.numel() for p in long_model.parameters()),
    }
