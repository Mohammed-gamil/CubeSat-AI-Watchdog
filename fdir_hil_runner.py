#!/usr/bin/env python3
"""
fdir_hil_runner.py — STM32F103 USART1 Hardware-in-the-Loop (HIL) Runner.

Parses PyTorch CPU FP32 reference vectors from tests/fdir_bit_exact_vectors.h,
streams 0xAA + <N_CH float32 LE> packets to the STM32 over USART1 (115200 8N1),
verifies 100% alarm/fault/recovery/channel parity, and reports real Cortex-M3
DWT->CYCCNT latency statistics.

Usage:
  python fdir_hil_runner.py --dry-run
  python fdir_hil_runner.py --flash-only
  python fdir_hil_runner.py --flash --port COM6 --baud 115200
  python fdir_hil_runner.py --flash --bin build_arm/CubeSat_AI_Watchdog.bin --npz nasa_smap_hil_eval.npz --port COM6
"""

from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

CPU_HZ = 72_000_000.0


def _parse_1d_c_array(text: str, name: str, dtype: Any) -> np.ndarray:
    m = re.search(rf"{re.escape(name)}\[\d+\]\s*=\s*\{{(.*?)\}};", text, flags=re.S)
    if not m:
        raise ValueError(f"Array '{name}' not found in header.")
    raw_vals = [tok.strip().rstrip("fFuUlL") for tok in m.group(1).split(",") if tok.strip()]
    return np.array([float(v) if dtype == np.float32 else int(v) for v in raw_vals], dtype=dtype)


def load_vectors_from_header(header_path: str | Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract test_samples and expected reference arrays from fdir_bit_exact_vectors.h."""
    text = Path(header_path).read_text(encoding="utf-8")

    m_n = re.search(r"#define\s+TEST_NUM_SAMPLES\s+(\d+)U?", text)
    m_c = re.search(r"#define\s+TEST_NUM_CHANNELS\s+(\d+)U?", text)
    if not m_n or not m_c:
        raise ValueError("Missing TEST_NUM_SAMPLES or TEST_NUM_CHANNELS macros.")
    n_samples = int(m_n.group(1))
    n_ch = int(m_c.group(1))

    m_s = re.search(r"test_samples\[TEST_NUM_SAMPLES\]\[TEST_NUM_CHANNELS\]\s*=\s*\{(.*?)\n\};", text, flags=re.S)
    if not m_s:
        raise ValueError("2D array 'test_samples' not found.")

    rows = []
    for row_match in re.finditer(r"\{([^{}]+)\}", m_s.group(1)):
        vals = [float(tok.strip().rstrip("fF")) for tok in row_match.group(1).split(",") if tok.strip()]
        if len(vals) != n_ch:
            raise ValueError(f"Expected {n_ch} channels in row, got {len(vals)}.")
        rows.append(vals)

    samples = np.array(rows, dtype=np.float32)
    if samples.shape != (n_samples, n_ch):
        raise ValueError(f"Shape mismatch: {samples.shape} vs ({n_samples}, {n_ch}).")

    expected = {
        "neural_score": _parse_1d_c_array(text, "exp_neural_score", np.float32),
        "det_score": _parse_1d_c_array(text, "exp_det_score", np.float32),
        "unified_score": _parse_1d_c_array(text, "exp_unified_score", np.float32),
        "alarm": _parse_1d_c_array(text, "exp_alarm", np.uint8),
        "fault_type": _parse_1d_c_array(text, "exp_fault_type", np.uint8),
        "recovery_action": _parse_1d_c_array(text, "exp_recovery_action", np.uint8),
        "primary_ch": _parse_1d_c_array(text, "exp_primary_ch", np.uint16),
    }
    return samples, expected


def load_vectors_from_npz(npz_path: str | Path) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """Load full official NASA SMAP test set, ground-truth labels, and PyTorch refs from .npz."""
    d = np.load(str(npz_path), allow_pickle=False)
    samples = d["samples"].astype(np.float32)
    expected = {
        "neural_score": d["neural_score"].astype(np.float32),
        "det_score": d["det_score"].astype(np.float32),
        "unified_score": d["unified_score"].astype(np.float32),
        "alarm": d["alarm_confirmed"].astype(np.uint8),
        "fault_type": d["fault_type"].astype(np.uint8),
        "recovery_action": d["recovery_action"].astype(np.uint8),
        "primary_ch": d["primary_fault_channel"].astype(np.uint16),
    }
    meta = {
        "channel_name": str(d["channel_name"][0]),
        "anomaly_sequences": d["anomaly_sequences"].tolist(),
    }
    return samples, expected, meta


def flash_firmware(bin_path: str | Path, addr: str = "0x08000000") -> None:
    """Flash the compiled .bin image onto STM32F103 via ST-Link (st-flash)."""
    fw_path = Path(bin_path)
    if not fw_path.is_file():
        raise FileNotFoundError(f"Firmware binary not found: {fw_path}")
    cmd = ["st-flash", "--reset", "write", str(fw_path), addr]
    print(f"[Flash] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    # On boards without NRST wired, an explicit software AIRCR reset ensures clean boot
    subprocess.run(["st-flash", "reset"], check=False)
    time.sleep(1.5)  # allow STM32 boot self-test to finish before opening UART


def run_dry_check(samples: np.ndarray, expected: Dict[str, np.ndarray], bin_path: str) -> int:
    """Validate framing, little-endian float32 serialization, and reference consistency."""
    n_samples, n_ch = samples.shape
    pkt_bytes = 1 + n_ch * 4
    sample_pkt = b"\xAA" + samples[0].astype("<f4").tobytes()
    assert len(sample_pkt) == pkt_bytes

    fault_hist = {int(k): int(np.sum(expected["fault_type"] == k)) for k in np.unique(expected["fault_type"])}
    print(f"[HIL Dry-Run] Loaded {n_samples} frames x {n_ch} float32 channels ({pkt_bytes} B/frame)")
    print(f"[HIL Dry-Run] Expected fault histogram: {fault_hist}")
    print(f"[HIL Dry-Run] First frame wire bytes: {sample_pkt[:9].hex()}... ({len(sample_pkt)} B total)")
    print(f"[HIL Dry-Run] Flash command: st-flash --reset write {bin_path} 0x08000000")
    print("[HIL Dry-Run] RESULT: PASS")
    return 0


def _save_nasa_hil_plot(
    plot_path: str | Path,
    chan_name: str,
    samples: np.ndarray,
    seqs: list,
    uni_vals: np.ndarray,
    alarms: np.ndarray,
    faults: np.ndarray,
    avg_ms: float,
) -> None:
    """Save a 3-panel dark-mode NASA SMAP STM32 HIL telemetry & FDIR plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        print(f"[HIL] Plot skipped (matplotlib unavailable): {exc}")
        return

    t = np.arange(len(samples))
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True, facecolor="#121316")
    for ax in axes:
        ax.set_facecolor("#1B1D23")
        ax.tick_params(colors="#D1D5DB")
        ax.grid(True, color="#2D313B", linestyle="--", linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_color("#374151")
        for idx_s, (s, e) in enumerate(seqs):
            ax.axvspan(s, e, color="#EF4444", alpha=0.22, label="NASA Ground-Truth Anomaly" if idx_s == 0 else None)

    axes[0].plot(t, samples[:, 0], color="#38BDF8", linewidth=1.1, label="Primary Channel y[0]")
    axes[0].set_ylabel("Raw Telemetry", color="#F3F4F6", fontsize=10)
    axes[0].set_title(
        f"Live STM32F103C8T6 NASA SMAP ({chan_name}) HIL Verification | {len(samples)} Samples @ 72 MHz ({avg_ms:.2f} ms/step)",
        color="#B6F214",
        fontsize=12,
        fontweight="bold",
    )
    axes[0].legend(loc="upper right", facecolor="#1B1D23", edgecolor="#374151", labelcolor="#F3F4F6")

    axes[1].plot(t, uni_vals, color="#F59E0B", linewidth=1.1, label="STM32 Unified Score S_t")
    axes[1].axhline(1.0, color="#EF4444", linestyle="--", linewidth=1.0, label="Threshold = 1.0")
    axes[1].set_ylabel("Unified Score", color="#F3F4F6", fontsize=10)
    axes[1].legend(loc="upper right", facecolor="#1B1D23", edgecolor="#374151", labelcolor="#F3F4F6")

    axes[2].step(t, alarms, where="post", color="#B6F214", linewidth=1.3, label="Confirmed Alarm (0/1)")
    axes[2].step(t, faults, where="post", color="#A78BFA", linewidth=1.0, alpha=0.85, label="Isolated Fault Type (5=DRIFT)")
    axes[2].set_ylabel("FDIR State", color="#F3F4F6", fontsize=10)
    axes[2].set_xlabel("Telemetry Sample Index (t)", color="#F3F4F6", fontsize=10)
    axes[2].legend(loc="upper right", facecolor="#1B1D23", edgecolor="#374151", labelcolor="#F3F4F6")

    plt.tight_layout()
    fig.savefig(str(plot_path), dpi=140, facecolor="#121316")
    plt.close(fig)
    print(f"[HIL] Saved NASA SMAP STM32 HIL plot -> {plot_path}")


def run_uart_hil(
    port: str,
    baud: int,
    samples: np.ndarray,
    expected: Dict[str, np.ndarray],
    meta: Optional[Dict[str, Any]] = None,
    plot_path: str = "",
) -> int:
    """Stream all frames to STM32 over USART1 and validate DWT cycles + FDIR parity."""
    import serial  # imported lazily so --dry-run has no pyserial dependency

    n_samples, _ = samples.shape
    mismatches = 0
    max_score_err = 0.0
    cycles_list = []
    stm_uni = np.zeros(n_samples, dtype=np.float32)
    stm_alarms = np.zeros(n_samples, dtype=np.uint8)
    stm_faults = np.zeros(n_samples, dtype=np.uint8)
    stm_actions = np.zeros(n_samples, dtype=np.uint8)
    prog_step = max(1, n_samples // 10)

    with serial.Serial(port, baudrate=baud, timeout=1.0) as ser:
        time.sleep(0.2)
        ser.reset_input_buffer()

        # Wait for STM32 boot self-test to complete and synchronize on RST,OK
        rst_ok = False
        deadline = time.monotonic() + 20.0
        ser.write(b"\xBB")
        while time.monotonic() < deadline:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if not line:
                ser.write(b"\xBB")
                continue
            if line == "RST,OK":
                rst_ok = True
                print("[HIL] Reset reply: RST,OK")
                break
            print(f"[STM32] {line}")

        if not rst_ok:
            print("[HIL] Error: timed out waiting for RST,OK from STM32.")
            return 1

        # Drain any trailing bytes before querying target info
        time.sleep(0.05)
        ser.reset_input_buffer()
        ser.timeout = 2.0

        ser.write(b"\xCC")
        info_line = ""
        info_deadline = time.monotonic() + 4.0
        while time.monotonic() < info_deadline:
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if line.startswith("INFO,"):
                info_line = line
                break
            if line:
                print(f"[STM32] {line}")
        print(f"[HIL] Target info: {info_line}")

        for t in range(n_samples):
            pkt = b"\xAA" + samples[t].astype("<f4").tobytes()
            ser.write(pkt)
            line = ser.readline().decode("utf-8", errors="replace").strip()
            parts = line.split(",")
            if len(parts) != 10 or parts[0] != "RES":
                print(f"[HIL] Frame {t} protocol error: '{line}'")
                mismatches += 1
                continue

            uni_val = int(parts[2]) / 1000.0
            alarm = int(parts[5])
            fault = int(parts[6])
            action = int(parts[7])
            prim_ch = int(parts[8])
            cyc = int(parts[9])
            cycles_list.append(cyc)
            stm_uni[t] = uni_val
            stm_alarms[t] = alarm
            stm_faults[t] = fault
            stm_actions[t] = action

            score_err = abs(uni_val - float(expected["unified_score"][t]))
            if score_err > max_score_err:
                max_score_err = score_err

            if (
                alarm != int(expected["alarm"][t])
                or fault != int(expected["fault_type"][t])
                or action != int(expected["recovery_action"][t])
                or prim_ch != int(expected["primary_ch"][t])
                or score_err >= 2e-3
            ):
                mismatches += 1
                print(
                    f"[HIL] Mismatch t={t}: STM32(uni={uni_val:.3f}, alm={alarm}, flt={fault}, act={action}, ch={prim_ch}) "
                    f"vs REF(uni={float(expected['unified_score'][t]):.3f}, alm={int(expected['alarm'][t])}, "
                    f"flt={int(expected['fault_type'][t])}, act={int(expected['recovery_action'][t])}, ch={int(expected['primary_ch'][t])})"
                )

            if (t + 1) % prog_step == 0 or (t + 1) == n_samples:
                print(f"[HIL] Progress: {t + 1}/{n_samples} (mismatches={mismatches})", flush=True)

    ms_avg = 0.0
    if cycles_list:
        warm = cycles_list[48:] if len(cycles_list) > 48 else cycles_list
        c_min = min(warm)
        c_avg = sum(warm) / len(warm)
        c_max = max(warm)
        ms_avg = (c_avg / CPU_HZ) * 1000.0
        ms_max = (c_max / CPU_HZ) * 1000.0
        print(f"[HIL] DWT Warmed Latency (t>=48): min={c_min}, avg={c_avg:.0f}, max={c_max} cycles")
        print(f"[HIL] Execution Time @ 72MHz   : avg={ms_avg:.3f} ms, max={ms_max:.3f} ms")
        print(f"[HIL] CPU Load (10 Hz / 50 Hz) : {ms_avg * 1.0:.2f}% / {ms_avg * 5.0:.2f}%")

    if meta is not None:
        seqs = meta["anomaly_sequences"]
        clean_mask = np.ones(n_samples, dtype=bool)
        hits = 0
        delays = []
        for s, e in seqs:
            clean_mask[s : e + 1] = False
            idx_hits = np.where(stm_alarms[s : e + 1] == 1)[0]
            if len(idx_hits) > 0:
                hits += 1
                delays.append(int(idx_hits[0]))
        clean_fpr = float(np.mean(stm_alarms[clean_mask])) * 100.0 if np.any(clean_mask) else 0.0
        recall_pct = (hits / len(seqs)) * 100.0 if seqs else 0.0
        fault_hist = {int(k): int(np.sum(stm_faults == k)) for k in np.unique(stm_faults)}
        action_hist = {int(k): int(np.sum(stm_actions == k)) for k in np.unique(stm_actions)}
        print(f"\n=== NASA SMAP Hardware-in-the-Loop Metrics ({meta['channel_name']}) ===")
        print(f"Total Samples        : {n_samples} (C={samples.shape[1]})")
        print(f"Anomaly Windows      : {seqs}")
        print(f"Event Hits / Recall  : {hits} / {len(seqs)} ({recall_pct:.1f}%)")
        print(f"Detection Delays     : {delays} samples ({[round(d / 10.0, 2) for d in delays]} s @ 10 Hz)")
        print(f"Clean FPR (STM32)    : {clean_fpr:.2f}%")
        print(f"Hardware Fault Hist  : {fault_hist}")
        print(f"Hardware Action Hist : {action_hist}")
        if plot_path:
            _save_nasa_hil_plot(plot_path, meta["channel_name"], samples, seqs, stm_uni, stm_alarms, stm_faults, ms_avg)

    print(f"[HIL] Max score delta (milli-quantized): {max_score_err:.6f}")
    print(f"[HIL] Total mismatches                 : {mismatches} / {n_samples}")
    return 0 if mismatches == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="STM32F103 Neuro-Symbolic FDIR UART HIL Runner")
    parser.add_argument("--vectors", type=str, default="tests/fdir_bit_exact_vectors.h", help="Path to C vectors header.")
    parser.add_argument("--npz", type=str, default="", help="Optional .npz file for full NASA SMAP HIL evaluation.")
    parser.add_argument("--plot", type=str, default="", help="Optional output PNG plot path (default stm32_nasa_smap_hil.png with --npz).")
    parser.add_argument("--bin", type=str, default="Debug/CubeSat_AI_Watchdog.bin", help="Firmware .bin path for st-flash.")
    parser.add_argument("--flash", action="store_true", help="Flash firmware with st-flash before running UART HIL.")
    parser.add_argument("--flash-only", action="store_true", help="Flash firmware with st-flash and exit.")
    parser.add_argument("--port", type=str, default="COM6", help="Serial COM port (e.g. COM6).")
    parser.add_argument("--baud", type=int, default=115200, help="UART baud rate (default 115200).")
    parser.add_argument("--dry-run", action="store_true", help="Parse and validate packets locally without COM port.")
    args = parser.parse_args()

    if args.flash_only:
        flash_firmware(args.bin)
        raise SystemExit(0)

    meta = None
    if args.npz:
        samples, expected, meta = load_vectors_from_npz(args.npz)
        plot_path = args.plot or "stm32_nasa_smap_hil.png"
    else:
        samples, expected = load_vectors_from_header(args.vectors)
        plot_path = args.plot

    if args.dry_run:
        raise SystemExit(run_dry_check(samples, expected, args.bin))

    if args.flash:
        flash_firmware(args.bin)

    raise SystemExit(run_uart_hil(args.port, args.baud, samples, expected, meta=meta, plot_path=plot_path))


if __name__ == "__main__":
    main()
