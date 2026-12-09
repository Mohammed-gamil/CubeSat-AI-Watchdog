"""Flash STM32F103 & execute live 4-subsystem (32-ch + 10-ctx) USART1 HIL verification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import serial

CPU_HZ = 72_000_000.0


def flash_stm32(bin_path: str | Path = "build_arm/CubeSat_AI_Watchdog.bin", addr: str = "0x08000000") -> None:
    fw = Path(bin_path)
    if not fw.is_file():
        raise FileNotFoundError(f"Firmware binary missing: {fw}")
    cmd = ["st-flash", "--reset", "write", str(fw), addr]
    print(f"[HIL] Flashing: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    subprocess.run(["st-flash", "reset"], check=False)
    time.sleep(1.5)


def run_hil(
    port: str = "COM6",
    baud: int = 115200,
    stream_path: str = "fdir_ai/results/stm32_hil_stream.npz",
    results_dir: str = "fdir_ai/results",
    elf_path: str = "build_arm/CubeSat_AI_Watchdog.elf",
    do_flash: bool = True,
    bin_path: str = "build_arm/CubeSat_AI_Watchdog.bin",
    pub_fig: str | None = None,
) -> Dict[str, object]:
    if do_flash:
        flash_stm32(bin_path=bin_path)

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(stream_path, allow_pickle=False)
    tel_32 = d["telemetry_32"].astype(np.float32)
    c_orb = d["c_orb"].astype(np.float32)
    ref_state = d["ref_state_sys"].astype(np.int32)
    ref_max = d["ref_score_max"].astype(np.float32)
    ref_prog = d["ref_score_prog"].astype(np.float32)
    ref_sys_prog = d["ref_score_sys_prog"].astype(np.float32)
    fault_labels = d["fault_labels"].astype(np.int32)
    n_samples = tel_32.shape[0]

    stm_state = np.zeros(n_samples, dtype=np.int32)
    stm_max = np.zeros(n_samples, dtype=np.float32)
    stm_prog = np.zeros(n_samples, dtype=np.float32)
    stm_sys_prog = np.zeros(n_samples, dtype=np.float32)
    stm_rc_sub = np.full(n_samples, -1, dtype=np.int32)
    stm_rc_ch = np.full(n_samples, -1, dtype=np.int32)
    cycles: List[int] = []

    with serial.Serial(port, baudrate=baud, timeout=1.5) as ser:
        time.sleep(0.25)
        ser.reset_input_buffer()

        # Synchronize via 0xBB reset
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
                print("[HIL] Sync RST,OK")
                break
            print(f"[STM32] {line}")
        if not rst_ok:
            raise RuntimeError(f"Timed out waiting for RST,OK on {port}")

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
        print(f"[HIL] Target Info: {info_line}")

        step_prog = max(1, n_samples // 6)
        t0 = time.perf_counter()
        for t in range(n_samples):
            pkt = b"\xAA" + tel_32[t].astype("<f4").tobytes() + c_orb[t].astype("<f4").tobytes()
            ser.write(pkt)
            line = ser.readline().decode("utf-8", errors="replace").strip()
            parts = line.split(",")
            if len(parts) != 9 or parts[0] != "RES":
                raise RuntimeError(f"Frame {t} protocol error on {port}: '{line}'")
            stm_state[t] = int(parts[2])
            stm_max[t] = float(int(parts[3])) / 1000.0
            stm_prog[t] = float(int(parts[4])) / 1000.0
            stm_sys_prog[t] = float(int(parts[5])) / 1000.0
            stm_rc_sub[t] = int(parts[6])
            stm_rc_ch[t] = int(parts[7])
            cycles.append(int(parts[8]))

            if (t + 1) % step_prog == 0 or t == n_samples - 1:
                print(
                    f"  [{t+1:3d}/{n_samples}] STM state={stm_state[t]} (ref={ref_state[t]}) | "
                    f"max={stm_max[t]:.3f} (ref={ref_max[t]:.3f}) | sys_prog={stm_sys_prog[t]:.3f} | "
                    f"cyc={cycles[-1]:,} ({1000.0*cycles[-1]/CPU_HZ:.2f} ms)"
                )

        wall_s = time.perf_counter() - t0

    cyc_arr = np.array(cycles, dtype=np.float64)
    steady = cyc_arr[min(100, len(cyc_arr) - 1) :]
    avg_ms = float(np.mean(steady) * 1000.0 / CPU_HZ)
    max_ms = float(np.max(steady) * 1000.0 / CPU_HZ)
    min_ms = float(np.min(steady) * 1000.0 / CPU_HZ)

    state_match_pct = float(100.0 * np.mean(stm_state == ref_state))
    max_diff_score = float(np.max(np.abs(stm_max - ref_max)))
    med_diff_score = float(np.median(np.abs(stm_max - ref_max)))
    max_diff_sys_prog = float(np.max(np.abs(stm_sys_prog - ref_sys_prog)))

    # Get exact ELF Flash / SRAM sizes via arm-none-eabi-size if present
    size_info = {"text": 0, "data": 0, "bss": 0, "flash_kb": 0.0, "sram_kb": 0.0}
    gcc_dir = Path(
        "D:/stm32cubeide_2.2.0-Win-x86_64.exe/STM32CubeIDE_2.2.0/STM32CubeIDE/plugins/"
        "com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.100.202602081740/tools/bin"
    )
    size_exe = gcc_dir / "arm-none-eabi-size.exe"
    if size_exe.exists() and Path(elf_path).exists():
        sp = subprocess.run([str(size_exe), str(elf_path)], capture_output=True, text=True, check=True)
        for ln in sp.stdout.splitlines()[1:]:
            toks = ln.split()
            if len(toks) >= 3:
                txt, dat, bss = int(toks[0]), int(toks[1]), int(toks[2])
                size_info = {
                    "text": txt,
                    "data": dat,
                    "bss": bss,
                    "flash_kb": (txt + dat) / 1024.0,
                    "sram_kb": (dat + bss) / 1024.0,
                }
                break

    summary = {
        "port": port,
        "baud": baud,
        "frames_streamed": int(n_samples),
        "wall_time_s": float(wall_s),
        "info_line": info_line,
        "state_match_pct": state_match_pct,
        "stm_nom_ticks": int(np.sum(stm_state == 0)),
        "stm_warn_ticks": int(np.sum(stm_state == 1)),
        "stm_crit_ticks": int(np.sum(stm_state == 2)),
        "ref_nom_ticks": int(np.sum(ref_state == 0)),
        "ref_warn_ticks": int(np.sum(ref_state == 1)),
        "ref_crit_ticks": int(np.sum(ref_state == 2)),
        "max_abs_diff_score_max": max_diff_score,
        "median_abs_diff_score_max": med_diff_score,
        "max_abs_diff_sys_prog": max_diff_sys_prog,
        "cycles_steady_min": int(np.min(steady)),
        "cycles_steady_avg": int(np.mean(steady)),
        "cycles_steady_max": int(np.max(steady)),
        "latency_min_ms": min_ms,
        "latency_avg_ms": avg_ms,
        "latency_max_ms": max_ms,
        "cpu_budget_1hz_pct": float(100.0 * avg_ms / 1000.0),
        "elf_size": size_info,
    }

    with open(res_dir / "stm32_hil_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Dark-mode 3-panel live STM32 silicon verification figure
    t_arr = np.arange(n_samples)
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 7.6), dpi=150, sharex=True, facecolor="#121316")
    for ax in axes:
        ax.set_facecolor("#1B1D23")
        ax.tick_params(colors="#D1D5DB")
        ax.grid(True, color="#2D313B", linestyle="--", linewidth=0.6)
        for sp in ax.spines.values():
            sp.set_color("#374151")
        fault_idx = np.where(fault_labels > 0)[0]
        if len(fault_idx) > 0:
            ax.axvspan(int(fault_idx[0]), int(fault_idx[-1]), color="#EF4444", alpha=0.16, label="Degradation Ramp + Brownout Onset")

    axes[0].plot(t_arr, ref_max, color="#38BDF8", linewidth=1.3, label="PyTorch QAT Ref Max Residual")
    axes[0].plot(t_arr, stm_max, color="#F59E0B", linestyle="--", linewidth=1.1, label="STM32F103 Silicon Max Residual")
    axes[0].set_ylabel("Max Z-Residual", color="#F3F4F6")
    axes[0].set_title(
        f"Live STM32F103C8T6 32-Ch HIL Verification ({n_samples} Frames @ 72 MHz: {avg_ms:.2f} ms/tick avg | Parity={state_match_pct:.1f}%)",
        color="#B6F214",
        fontweight="bold",
    )
    axes[0].legend(loc="upper left", facecolor="#1B1D23", edgecolor="#374151", labelcolor="#F3F4F6")

    axes[1].plot(t_arr, ref_sys_prog, color="#38BDF8", linewidth=1.3, label="PyTorch QAT System Prog Score")
    axes[1].plot(t_arr, stm_sys_prog, color="#F472B6", linestyle="--", linewidth=1.1, label="STM32F103 System Prog Score")
    axes[1].set_ylabel("Sys Fusion Score", color="#F3F4F6")
    axes[1].legend(loc="upper left", facecolor="#1B1D23", edgecolor="#374151", labelcolor="#F3F4F6")

    axes[2].step(t_arr, ref_state, where="post", color="#38BDF8", linewidth=1.8, label="PyTorch Ref Health State")
    axes[2].step(t_arr, stm_state, where="post", color="#B6F214", linestyle="--", linewidth=1.4, label="STM32 Silicon Health State (0/1/2)")
    axes[2].set_yticks([0, 1, 2])
    axes[2].set_yticklabels(["NOMINAL", "WARNING", "CRITICAL"])
    axes[2].set_xlabel("HIL Telemetry Frame (1 Hz Orbit Samples)", color="#F3F4F6")
    axes[2].legend(loc="upper left", facecolor="#1B1D23", edgecolor="#374151", labelcolor="#F3F4F6")

    plt.tight_layout()
    plt.savefig(res_dir / "stm32_hil_live.png", facecolor="#121316")
    plt.close(fig)

    if pub_fig:
        pub_path = Path(pub_fig)
        pub_path.parent.mkdir(parents=True, exist_ok=True)
        fig_p, ax_p = plt.subplots(3, 1, figsize=(10.2, 5.8), sharex=True, facecolor="#FFFFFF")
        fault_idx = np.where(fault_labels > 0)[0]
        for ax in ax_p:
            ax.set_facecolor("#FFFFFF")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#334155")
            ax.spines["bottom"].set_color("#334155")
            ax.grid(True, color="#CBD5E1", linestyle="--", linewidth=0.6, alpha=0.7)
            if len(fault_idx) > 0:
                ax.axvspan(int(fault_idx[0]), int(fault_idx[-1]), color="#B91C1C", alpha=0.08,
                           label="Degradation Ramp + Brownout Onset")
        ax_p[0].plot(t_arr, ref_max, color="#1B365D", linewidth=1.35, label="PyTorch QAT Ref Max Residual")
        ax_p[0].plot(t_arr, stm_max, color="#D97706", linestyle="--", linewidth=1.15, label="STM32F103 Silicon Max Residual")
        ax_p[0].set_ylabel("Max Z-Residual", fontsize=9.5)
        ax_p[0].set_title(
            f"Live STM32F103C8T6 32-Ch HIL Verification ({n_samples} Frames @ 72 MHz: {avg_ms:.2f} ms/tick avg | Parity={state_match_pct:.2f}%)",
            fontsize=10.5, fontweight="bold", color="#0F172A",
        )
        ax_p[0].legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

        ax_p[1].plot(t_arr, ref_sys_prog, color="#1B365D", linewidth=1.35, label="PyTorch QAT System Prog Score")
        ax_p[1].plot(t_arr, stm_sys_prog, color="#0D9488", linestyle="--", linewidth=1.25, label="STM32F103 System Prog Score")
        ax_p[1].set_ylabel("Sys Fusion Score", fontsize=9.5)
        ax_p[1].legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

        ax_p[2].step(t_arr, ref_state, where="post", color="#1B365D", linewidth=1.7, label="PyTorch Ref Health State")
        ax_p[2].step(t_arr, stm_state, where="post", color="#0D9488", linestyle="--", linewidth=1.4, label="STM32 Silicon Health State (0/1/2)")
        ax_p[2].set_yticks([0, 1, 2])
        ax_p[2].set_yticklabels(["NOMINAL", "WARNING", "CRITICAL"], fontsize=8.5)
        ax_p[2].set_xlabel("HIL Telemetry Frame (1 Hz Orbit Samples)", fontsize=9.5)
        ax_p[2].legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

        fig_p.tight_layout()
        fig_p.savefig(pub_path)
        fig_p.savefig(pub_path.with_suffix(".png"), dpi=240)
        plt.close(fig_p)

    print("\n=== STM32F103 LIVE SILICON HIL SUMMARY ===")
    print(f"  Parity: {state_match_pct:.2f}% | Max Score Diff: {max_diff_score:.5f} | Med Diff: {med_diff_score:.5f}")
    print(f"  SysProg Max Diff: {max_diff_sys_prog:.5f} | STM32 Latency: min={min_ms:.2f} ms, avg={avg_ms:.2f} ms, max={max_ms:.2f} ms ({summary['cpu_budget_1hz_pct']:.2f}% of 1Hz budget)")
    print(f"  Built ELF: Flash={size_info['flash_kb']:.2f} KB ({size_info['text']+size_info['data']} B) | SRAM={size_info['sram_kb']:.2f} KB ({size_info['data']+size_info['bss']} B)")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="COM6")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--flash", action="store_true")
    p.add_argument("--pub-fig", default=None)
    args = p.parse_args()
    run_hil(port=args.port, baud=args.baud, do_flash=args.flash, pub_fig=args.pub_fig)
