#!/usr/bin/env python3
"""
export_weights.py — Neuro-Symbolic Dual-Horizon FDIR Weight & Guard Exporter.

Supports:
  1. Direct PyTorch export (`--ckpt-h4`, `--ckpt-h16`, `--calib-json`, `--out`)
     when running in an environment with PyTorch installed (e.g., Google Colab).
  2. Pure-Python/NumPy C-header generation (`--from-payload`) from a zlib+base64
     JSON payload produced on Colab, requiring zero local PyTorch installation.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class F4_SOTA_TCN_STM32(nn.Module):
        """Locked Dual-Branch Multi-Scale TCN for STM32F103C8T6."""

        def __init__(self, in_channels: int) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.stem = nn.Conv1d(in_channels, 24, kernel_size=3, padding=1)
            self.branch_d1 = nn.Conv1d(24, 12, kernel_size=3, padding=1, dilation=1)
            self.branch_d3 = nn.Conv1d(24, 12, kernel_size=3, padding=3, dilation=3)
            self.encoder = nn.Linear(48, 20)
            self.decoder = nn.Linear(20, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, C, W=32)
            h = F.relu(self.stem(x))
            m1 = F.relu(self.branch_d1(h))
            m3 = F.relu(self.branch_d3(h))
            m = torch.cat([m1, m3], dim=1)  # (B, 24, 32)
            feat = torch.cat([m.mean(dim=-1), m[:, :, -1]], dim=-1)  # (B, 48)
            enc = F.relu(self.encoder(feat))
            return self.decoder(enc)


def quantize_symmetric_int8(w_np: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor PTQ to int8_t: s_w = max|W|/127 + 1e-8."""
    w_f32 = np.asarray(w_np, dtype=np.float32)
    scale = float(np.max(np.abs(w_f32)) / 127.0 + 1e-8)
    q = np.clip(np.round(w_f32 / np.float32(scale)), -127, 127).astype(np.int8)
    return q, float(np.float32(scale))


def _extract_tcn_layers_pytorch(model: "F4_SOTA_TCN_STM32") -> Dict[str, Any]:
    """Extract and INT8-quantize a PyTorch F4_SOTA_TCN_STM32 instance."""
    layers = {
        "stem": model.stem,
        "bd1": model.branch_d1,
        "bd3": model.branch_d3,
        "enc": model.encoder,
        "dec": model.decoder,
    }
    out: Dict[str, Any] = {}
    for name, mod in layers.items():
        w_np = mod.weight.detach().cpu().to(torch.float32).numpy()
        b_np = mod.bias.detach().cpu().to(torch.float32).numpy()
        q, scale = quantize_symmetric_int8(w_np)
        out[f"{name}_w"] = q.reshape(-1).tolist()
        out[f"{name}_b"] = [float(v) for v in b_np.reshape(-1).tolist()]
        out[f"{name}_s"] = float(scale)
    return out


def _fmt_float(val: float) -> str:
    """Format a Python float as a valid C99 float literal with 'f' suffix."""
    fval = float(np.float32(val))
    if fval == 0.0:
        return "0.0f"
    s = f"{fval:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _fmt_int8_array(name: str, values: Iterable[int], per_line: int = 16) -> str:
    vals = [str(int(v)) for v in values]
    lines = [f"static const int8_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(vals[i : i + per_line])
        comma = "," if (i + per_line) < len(vals) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def _fmt_float_array(name: str, values: Iterable[float], per_line: int = 8) -> str:
    vals = [_fmt_float(v) for v in values]
    lines = [f"static const float {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(vals[i : i + per_line])
        comma = "," if (i + per_line) < len(vals) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def _fmt_uint8_array(name: str, values: Iterable[int], per_line: int = 16) -> str:
    vals = [str(int(v)) for v in values]
    lines = [f"static const uint8_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(vals[i : i + per_line])
        comma = "," if (i + per_line) < len(vals) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def _fmt_uint16_array(name: str, values: Iterable[int], per_line: int = 16) -> str:
    vals = [str(int(v)) for v in values]
    lines = [f"static const uint16_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(vals[i : i + per_line])
        comma = "," if (i + per_line) < len(vals) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def compute_flash_footprint(payload: Dict[str, Any]) -> Dict[str, int]:
    """Compute exact Flash bytes for weights, biases, calibration, and guard."""
    w_bytes = 0
    b_bytes = 0
    for h_key in ("h4", "h16"):
        h = payload[h_key]
        for layer in ("stem", "bd1", "bd3", "enc", "dec"):
            w_bytes += len(h[f"{layer}_w"])  # int8_t = 1 B
            b_bytes += len(h[f"{layer}_b"]) * 4  # float = 4 B
    norm_bytes = (len(payload["norm_mu"]) + len(payload["norm_sd"])) * 4
    # Struct scalars: 10 scales (40 B) + 6 calib floats (24 B) + guard scalars
    return {
        "int8_weights_bytes": w_bytes,
        "float_biases_bytes": b_bytes,
        "norm_stats_bytes": norm_bytes,
        "total_array_bytes": w_bytes + b_bytes + norm_bytes,
    }


def write_fdir_weights_header(payload: Dict[str, Any], out_path: str | Path) -> Dict[str, int]:
    """Write Core/Inc/fdir_weights.h from a quantized model & calibration payload."""
    num_ch = int(payload["num_channels"])
    h4 = payload["h4"]
    h16 = payload["h16"]
    calib = payload["calib"]
    guard = payload["guard"]

    parts: List[str] = [
        "#ifndef FDIR_WEIGHTS_H",
        "#define FDIR_WEIGHTS_H",
        "",
        "/* Auto-generated by export_weights.py — DO NOT EDIT MANUALLY */",
        '#include "fdir_engine.h"',
        "",
        f'#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L',
        f'_Static_assert({num_ch}U <= FDIR_MAX_CHANNELS, "num_channels exceeds FDIR_MAX_CHANNELS");',
        "#endif",
        "",
        "/* ==========================================================================",
        " * Horizon H = 4 INT8 Quantized TCN Weights & Biases",
        " * ========================================================================== */",
    ]

    for tag, h in (("h4", h4), ("h16", h16)):
        if tag == "h16":
            parts.extend([
                "",
                "/* ==========================================================================",
                " * Horizon H = 16 INT8 Quantized TCN Weights & Biases",
                " * ========================================================================== */",
            ])
        for layer in ("stem", "bd1", "bd3", "enc", "dec"):
            parts.append(_fmt_int8_array(f"fdir_{layer}_w_{tag}", h[f"{layer}_w"]))
            parts.append(_fmt_float_array(f"fdir_{layer}_b_{tag}", h[f"{layer}_b"]))

    parts.extend([
        "",
        "/* ==========================================================================",
        " * Channel Standardization Statistics (Protected Z-Score)",
        " * ========================================================================== */",
        _fmt_float_array("fdir_norm_mu", payload["norm_mu"]),
        _fmt_float_array("fdir_norm_sd", payload["norm_sd"]),
        "",
        "/* ==========================================================================",
        " * Locked Neuro-Symbolic Model Configuration Instance",
        " * ========================================================================== */",
        "static const FDIR_ModelConfig_t g_fdir_model_cfg = {",
        f"    .num_channels = {num_ch}U,",
        "",
        "    /* TCN Horizon 4 */",
        "    .stem_w_h4 = fdir_stem_w_h4,",
        "    .stem_b_h4 = fdir_stem_b_h4,",
        f"    .stem_s_h4 = {_fmt_float(h4['stem_s'])},",
        "    .bd1_w_h4  = fdir_bd1_w_h4,",
        "    .bd1_b_h4  = fdir_bd1_b_h4,",
        f"    .bd1_s_h4  = {_fmt_float(h4['bd1_s'])},",
        "    .bd3_w_h4  = fdir_bd3_w_h4,",
        "    .bd3_b_h4  = fdir_bd3_b_h4,",
        f"    .bd3_s_h4  = {_fmt_float(h4['bd3_s'])},",
        "    .enc_w_h4  = fdir_enc_w_h4,",
        "    .enc_b_h4  = fdir_enc_b_h4,",
        f"    .enc_s_h4  = {_fmt_float(h4['enc_s'])},",
        "    .dec_w_h4  = fdir_dec_w_h4,",
        "    .dec_b_h4  = fdir_dec_b_h4,",
        f"    .dec_s_h4  = {_fmt_float(h4['dec_s'])},",
        "",
        "    /* TCN Horizon 16 */",
        "    .stem_w_h16 = fdir_stem_w_h16,",
        "    .stem_b_h16 = fdir_stem_b_h16,",
        f"    .stem_s_h16 = {_fmt_float(h16['stem_s'])},",
        "    .bd1_w_h16  = fdir_bd1_w_h16,",
        "    .bd1_b_h16  = fdir_bd1_b_h16,",
        f"    .bd1_s_h16  = {_fmt_float(h16['bd1_s'])},",
        "    .bd3_w_h16  = fdir_bd3_w_h16,",
        "    .bd3_b_h16  = fdir_bd3_b_h16,",
        f"    .bd3_s_h16  = {_fmt_float(h16['bd3_s'])},",
        "    .enc_w_h16  = fdir_enc_w_h16,",
        "    .enc_b_h16  = fdir_enc_b_h16,",
        f"    .enc_s_h16  = {_fmt_float(h16['enc_s'])},",
        "    .dec_w_h16  = fdir_dec_w_h16,",
        "    .dec_b_h16  = fdir_dec_b_h16,",
        f"    .dec_s_h16  = {_fmt_float(h16['dec_s'])},",
        "",
        "    /* Calibration & Thresholds */",
        "    .norm_mu = fdir_norm_mu,",
        "    .norm_sd = fdir_norm_sd,",
        f"    .med_p   = {_fmt_float(calib['med_p'])},",
        f"    .mad_p   = {_fmt_float(calib['mad_p'])},",
        f"    .th_p    = {_fmt_float(calib['th_p'])},",
        f"    .med_e   = {_fmt_float(calib['med_e'])},",
        f"    .mad_e   = {_fmt_float(calib['mad_e'])},",
        f"    .th_e    = {_fmt_float(calib['th_e'])},",
        "",
        "    /* Surgical Deterministic Guard */",
        f"    .flatline_enabled = {'true' if guard['flatline_enabled'] else 'false'},",
        f"    .flatline_thresh  = {int(guard['flatline_thresh'])}U,",
        f"    .safe_hi          = {_fmt_float(guard['safe_hi'])},",
        f"    .safe_lo          = {_fmt_float(guard['safe_lo'])},",
        f"    .tr_span          = {_fmt_float(guard['tr_span'])},",
        "",
        "    /* Command-Response Contract */",
        f"    .cmd_contract_enabled = {'true' if guard['cmd_contract_enabled'] else 'false'},",
        f"    .cmd_channel_idx      = {int(guard['cmd_channel_idx'])}U,",
        f"    .cmd_expected_delta   = {_fmt_float(guard['cmd_expected_delta'])},",
        f"    .cmd_tolerance        = {_fmt_float(guard['cmd_tolerance'])}",
        "};",
        "",
        "#endif /* FDIR_WEIGHTS_H */",
        "",
    ])

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(parts), encoding="utf-8")
    return compute_flash_footprint(payload)


def write_test_vectors_header(payload: Dict[str, Any], out_path: str | Path) -> int:
    """Write tests/fdir_bit_exact_vectors.h from PyTorch CPU FP32 reference data."""
    vec = payload["test_vectors"]
    samples: List[List[float]] = vec["samples"]
    n_samples = len(samples)
    n_ch = len(samples[0])

    sample_rows = []
    for i, row in enumerate(samples):
        row_str = ", ".join(_fmt_float(x) for x in row)
        comma = "," if i + 1 < n_samples else ""
        sample_rows.append(f"    {{ {row_str} }}{comma}")

    parts: List[str] = [
        "#ifndef FDIR_BIT_EXACT_VECTORS_H",
        "#define FDIR_BIT_EXACT_VECTORS_H",
        "",
        "/* Auto-generated PyTorch CPU FP32 reference vectors for Bit-Exact C Verification */",
        "#include <stdint.h>",
        "",
        f"#define TEST_NUM_SAMPLES   {n_samples}U",
        f"#define TEST_NUM_CHANNELS  {n_ch}U",
        "",
        f"static const float test_samples[TEST_NUM_SAMPLES][TEST_NUM_CHANNELS] = {{",
        *sample_rows,
        "};",
        "",
        _fmt_float_array("exp_neural_score", vec["neural_score"]),
        _fmt_float_array("exp_det_score", vec["det_score"]),
        _fmt_float_array("exp_unified_score", vec["unified_score"]),
        _fmt_float_array("exp_ewma_h4", vec["ewma_h4"]),
        _fmt_float_array("exp_ewma_h16", vec["ewma_h16"]),
        _fmt_uint8_array("exp_alarm", vec["alarm_confirmed"]),
        _fmt_uint8_array("exp_fault_type", vec["fault_type"]),
        _fmt_uint8_array("exp_recovery_action", vec["recovery_action"]),
        _fmt_uint16_array("exp_primary_ch", vec["primary_fault_channel"]),
        "",
        "#endif /* FDIR_BIT_EXACT_VECTORS_H */",
        "",
    ]

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(parts), encoding="utf-8")
    return n_samples


def write_full_eval_npz(payload: Dict[str, Any], out_path: str | Path) -> int:
    """Save full official NASA test set + ground-truth anomaly windows + PyTorch refs as .npz."""
    fe = payload["full_eval"]
    samples = np.asarray(fe["samples"], dtype=np.float32)
    seqs = np.asarray(payload["anomaly_sequences"], dtype=np.int32)
    chan = np.array([str(payload.get("channel_name", "UNKNOWN"))])
    np.savez_compressed(
        str(out_path),
        channel_name=chan,
        anomaly_sequences=seqs,
        samples=samples,
        neural_score=np.asarray(fe["neural_score"], dtype=np.float32),
        det_score=np.asarray(fe["det_score"], dtype=np.float32),
        unified_score=np.asarray(fe["unified_score"], dtype=np.float32),
        alarm_confirmed=np.asarray(fe["alarm_confirmed"], dtype=np.uint8),
        fault_type=np.asarray(fe["fault_type"], dtype=np.uint8),
        recovery_action=np.asarray(fe["recovery_action"], dtype=np.uint8),
        primary_fault_channel=np.asarray(fe["primary_fault_channel"], dtype=np.uint16),
    )
    return int(samples.shape[0])


def export_pytorch_models(
    model_h4: "F4_SOTA_TCN_STM32",
    model_h16: "F4_SOTA_TCN_STM32",
    norm_mu: np.ndarray,
    norm_sd: np.ndarray,
    calib_dict: Dict[str, float],
    guard_dict: Dict[str, Any],
    out_header_path: str | Path,
) -> Dict[str, int]:
    """Quantize two PyTorch models (H=4 & H=16) and write Core/Inc/fdir_weights.h."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for export_pytorch_models().")
    payload: Dict[str, Any] = {
        "num_channels": int(model_h4.in_channels),
        "h4": _extract_tcn_layers_pytorch(model_h4),
        "h16": _extract_tcn_layers_pytorch(model_h16),
        "norm_mu": [float(v) for v in np.asarray(norm_mu, dtype=np.float32).tolist()],
        "norm_sd": [float(v) for v in np.asarray(norm_sd, dtype=np.float32).tolist()],
        "calib": calib_dict,
        "guard": guard_dict,
    }
    return write_fdir_weights_header(payload, out_header_path)


def decode_payload_file(payload_path: str | Path) -> Dict[str, Any]:
    """Decode raw base64+zlib or marker-wrapped payload text into a Python dict."""
    raw_text = Path(payload_path).read_text(encoding="utf-8").strip()
    m = re.search(
        r"===BEGIN_FDIR_PAYLOAD===\s*([A-Za-z0-9+/=\s]+?)\s*===END_FDIR_PAYLOAD===",
        raw_text,
    )
    b64_str = m.group(1) if m else raw_text
    b64_clean = "".join(b64_str.split())
    compressed = base64.b64decode(b64_clean)
    return json.loads(zlib.decompress(compressed).decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FDIR INT8 weights and calibration to C99 headers.")
    parser.add_argument("--from-payload", type=str, help="Path to zlib+base64 payload file exported from Colab.")
    parser.add_argument("--out-weights", type=str, default="Core/Inc/fdir_weights.h", help="Output C weights header.")
    parser.add_argument("--out-vectors", type=str, default="", help="Optional output C bit-exact test vectors header.")
    parser.add_argument("--out-npz", type=str, default="", help="Optional output .npz for full NASA SMAP HIL evaluation.")
    parser.add_argument("--ckpt-h4", type=str, help="Path to H=4 PyTorch state_dict checkpoint (.pt/.pth).")
    parser.add_argument("--ckpt-h16", type=str, help="Path to H=16 PyTorch state_dict checkpoint (.pt/.pth).")
    parser.add_argument("--calib-json", type=str, help="Path to calibration/guard JSON for direct PyTorch export.")
    parser.add_argument("--num-channels", type=int, default=8, help="Input channel count for direct PyTorch export.")
    args = parser.parse_args()

    if args.from_payload:
        payload = decode_payload_file(args.from_payload)
        fp = write_fdir_weights_header(payload, args.out_weights)
        print(
            f"[export_weights] Wrote {args.out_weights}: "
            f"int8_weights={fp['int8_weights_bytes']} B, "
            f"float_biases={fp['float_biases_bytes']} B, "
            f"norm_stats={fp['norm_stats_bytes']} B, "
            f"total_arrays={fp['total_array_bytes']} B"
        )
        if args.out_vectors and "test_vectors" in payload:
            n_vec = write_test_vectors_header(payload, args.out_vectors)
            print(f"[export_weights] Wrote {args.out_vectors}: {n_vec} verification steps.")
        if args.out_npz and "full_eval" in payload:
            n_full = write_full_eval_npz(payload, args.out_npz)
            print(f"[export_weights] Wrote {args.out_npz}: {n_full} full NASA eval samples ({payload.get('channel_name')}).")
        return

    if args.ckpt_h4 and args.ckpt_h16 and args.calib_json:
        if not HAS_TORCH:
            raise SystemExit("Error: Direct checkpoint export requires PyTorch. Run on Colab or pass --from-payload.")
        meta = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))
        m4 = F4_SOTA_TCN_STM32(args.num_channels)
        m16 = F4_SOTA_TCN_STM32(args.num_channels)
        m4.load_state_dict(torch.load(args.ckpt_h4, map_location="cpu"))
        m16.load_state_dict(torch.load(args.ckpt_h16, map_location="cpu"))
        m4.eval()
        m16.eval()
        fp = export_pytorch_models(
            m4,
            m16,
            np.asarray(meta["norm_mu"], dtype=np.float32),
            np.asarray(meta["norm_sd"], dtype=np.float32),
            meta["calib"],
            meta["guard"],
            args.out_weights,
        )
        print(f"[export_weights] Wrote {args.out_weights}: total_arrays={fp['total_array_bytes']} B")
        return

    parser.print_help()
    raise SystemExit(1)


if __name__ == "__main__":
    main()
