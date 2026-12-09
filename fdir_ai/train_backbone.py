"""Train OrbitFiLM-TCN v2.1 (H=4 and H=16/64 + Beta-NLL) with vectorized GPU batching and INT8 QAT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .dataset import RobustBaselineNormalizer, generate_cubesat_corpus, load_mission_npz
from .model import (
    OrbitFiLMTCN,
    compute_long_loss,
    compute_short_loss,
    count_stm32_footprint,
)


def _preload_split_tensors(
    npz_paths: Sequence[Path],
    win_len: int = 32,
    h_trend: int = 64,
    stride: int = 2,
    device: str = "cpu",
) -> Tuple[torch.Tensor, ...]:
    """Pre-pack clean normalized windows and targets directly as contiguous tensors (~10x-40x faster than Python __getitem__)."""
    xs, cs, y4s, dy4s, y16s, dy16s, y64s = [], [], [], [], [], [], []
    for p in npz_paths:
        m = load_mission_npz(p)
        norm = RobustBaselineNormalizer.fit_from_telemetry(m["telemetry_32"])
        z = norm.transform_all(m["telemetry_32"])  # [T, 4, 8]
        dy = np.zeros_like(z)
        dy[1:] = np.clip(z[1:] - z[:-1], -6.0, 6.0)
        c_orb = m["c_orb"]  # [T, 10]

        T = z.shape[0]
        t_ends = np.arange(win_len - 1, T - h_trend, stride)
        n_t = len(t_ends)
        # Gather windows [n_t, 4, 8, W]
        win_view = np.lib.stride_tricks.sliding_window_view(z, window_shape=win_len, axis=0)
        x_m = win_view[t_ends - (win_len - 1)].reshape(n_t * 4, 8, win_len)
        c_m = np.repeat(c_orb[t_ends], repeats=4, axis=0)

        xs.append(x_m)
        cs.append(c_m)
        y4s.append(z[t_ends + 4].reshape(n_t * 4, 8))
        dy4s.append(dy[t_ends + 4].reshape(n_t * 4, 8))
        y16s.append(z[t_ends + 16].reshape(n_t * 4, 8))
        dy16s.append(dy[t_ends + 16].reshape(n_t * 4, 8))
        y64s.append(z[t_ends + 64].reshape(n_t * 4, 8))

    to_dev = lambda a: torch.from_numpy(np.concatenate(a, axis=0).astype(np.float32)).to(device)
    return to_dev(xs), to_dev(cs), to_dev(y4s), to_dev(dy4s), to_dev(y16s), to_dev(dy16s), to_dev(y64s)


def _apply_batch_augmentations(
    xb: torch.Tensor,
    cb: torch.Tensor,
    ctx_drop_p: float = 0.25,
    denoise_p: float = 0.20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU Context Dropout & Denoising Input-Perturbation (zero CPU overhead)."""
    bsz, n_ch, win_len = xb.shape
    dev = xb.device

    if ctx_drop_p > 0.0:
        drop_mask = (torch.rand(bsz, 1, device=dev) >= ctx_drop_p).float()
        cb = cb * drop_mask

    if denoise_p > 0.0:
        aug_mask = torch.rand(bsz, device=dev) < denoise_p
        n_aug = int(aug_mask.sum().item())
        if n_aug > 0:
            xb = xb.clone()
            idx = torch.nonzero(aug_mask, as_tuple=False).squeeze(-1)
            ch_idx = torch.randint(0, n_ch, (n_aug,), device=dev)
            signs = (torch.randint(0, 2, (n_aug,), device=dev).float() * 2.0 - 1.0)
            mags = torch.empty(n_aug, device=dev).uniform_(0.5, 2.2) * signs

            # Apply half as trailing 16-tick ramps, half as localized spikes
            half = n_aug // 2
            if half > 0:
                ramp = torch.linspace(0.0, 1.0, 16, device=dev).unsqueeze(0) * mags[:half].unsqueeze(1)
                xb[idx[:half], ch_idx[:half], -16:] += ramp
            if n_aug > half:
                pos = torch.randint(0, win_len, (n_aug - half,), device=dev)
                xb[idx[half:], ch_idx[half:], pos] += mags[half:]

    return xb, cb


def train_orbit_film_tcn(
    data_dir: str = "fdir_ai/data",
    ckpt_path: str = "fdir_ai/checkpoints/orbit_film_tcn_v2.pt",
    results_dir: str = "fdir_ai/results",
    n_train: int = 12,
    duration_h: float = 3.0,
    epochs: int = 24,
    batch_size: int = 512,
    lr: float = 2e-3,
    qat_start_frac: float = 0.75,
    beta_nll: float = 0.5,
    seed: int = 42,
    force_regen: bool = False,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    corpus = generate_cubesat_corpus(
        out_dir=data_dir,
        n_train=n_train,
        duration_h=duration_h,
        seed=100,
        force=force_regen,
        max_workers=4,
    )

    tr_x, tr_c, tr_y4, tr_dy4, tr_y16, tr_dy16, tr_y64 = _preload_split_tensors(corpus["train"], stride=2, device=device)
    va_x, va_c, va_y4, va_dy4, va_y16, va_dy16, va_y64 = _preload_split_tensors(corpus["val"], stride=6, device=device)
    n_train_w = tr_x.shape[0]
    n_val_w = va_x.shape[0]
    print(f"[train] GPU Preloaded Train windows: {n_train_w:,} | Val windows: {n_val_w:,}")

    short_model = OrbitFiLMTCN(long_horizon_heads=False).to(device)
    long_model = OrbitFiLMTCN(long_horizon_heads=True).to(device)
    fp = count_stm32_footprint(short_model, long_model)
    print(
        f"[train] STM32 Footprint: Flash(Model+Norm+Mahal)={fp['total_flash_kb']:.2f} KB ({fp['total_flash_bytes']} B) | "
        f"SRAM(AI+Prognostics)={fp['total_sram_kb']:.2f} KB ({fp['total_sram_bytes']} B)"
    )

    opt_s = torch.optim.AdamW(short_model.parameters(), lr=lr, weight_decay=1e-4)
    opt_l = torch.optim.AdamW(long_model.parameters(), lr=lr, weight_decay=1e-4)
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs, eta_min=lr * 0.05)
    sched_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=epochs, eta_min=lr * 0.05)

    qat_epoch = int(round(epochs * qat_start_frac))
    best_val = float("inf")
    history: List[Dict[str, float]] = []

    ckpt_file = Path(ckpt_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        if ep == qat_epoch:
            short_model.set_qat(True)
            long_model.set_qat(True)
            best_val = float("inf")
            print(f"[train] Epoch {ep}: Enabling INT8 Quantization-Aware Training (QAT)")

        short_model.train()
        long_model.train()
        perm = torch.randperm(n_train_w, device=device)
        tr_s_sum = 0.0
        tr_l_sum = 0.0
        n_b = 0

        for start in range(0, n_train_w, batch_size):
            idx = perm[start : start + batch_size]
            xb, cb = _apply_batch_augmentations(tr_x[idx], tr_c[idx], ctx_drop_p=0.25, denoise_p=0.20)

            opt_s.zero_grad(set_to_none=True)
            loss_s = compute_short_loss(short_model(xb, cb), tr_y4[idx], tr_dy4[idx])
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(short_model.parameters(), 1.0)
            opt_s.step()

            opt_l.zero_grad(set_to_none=True)
            loss_l, _ = compute_long_loss(long_model(xb, cb), tr_y16[idx], tr_dy16[idx], tr_y64[idx], beta=beta_nll)
            loss_l.backward()
            torch.nn.utils.clip_grad_norm_(long_model.parameters(), 1.0)
            opt_l.step()

            if not (torch.isfinite(loss_s) and torch.isfinite(loss_l)):
                raise RuntimeError(f"Non-finite training loss at epoch {ep}")

            tr_s_sum += float(loss_s.item())
            tr_l_sum += float(loss_l.item())
            n_b += 1

        sched_s.step()
        sched_l.step()

        # Validation
        short_model.eval()
        long_model.eval()
        va_s_sum = 0.0
        va_l_sum = 0.0
        va_nll_sum = 0.0
        va_h64_sum = 0.0
        n_vb = 0
        with torch.no_grad():
            for start in range(0, n_val_w, batch_size * 2):
                end = min(start + batch_size * 2, n_val_w)
                xb, cb = va_x[start:end], va_c[start:end]
                ls = compute_short_loss(short_model(xb, cb), va_y4[start:end], va_dy4[start:end])
                ll, parts = compute_long_loss(
                    long_model(xb, cb),
                    va_y16[start:end],
                    va_dy16[start:end],
                    va_y64[start:end],
                    beta=beta_nll,
                )
                va_s_sum += float(ls.item())
                va_l_sum += float(ll.item())
                va_nll_sum += parts["nll16"]
                va_h64_sum += parts["h64"]
                n_vb += 1

        tr_s = tr_s_sum / max(1, n_b)
        tr_l = tr_l_sum / max(1, n_b)
        va_s = va_s_sum / max(1, n_vb)
        va_l = va_l_sum / max(1, n_vb)
        va_tot = va_s + va_l
        history.append(
            {
                "epoch": ep,
                "qat": float(ep >= qat_epoch),
                "train_short": tr_s,
                "train_long": tr_l,
                "val_short": va_s,
                "val_long": va_l,
                "val_nll16": va_nll_sum / max(1, n_vb),
                "val_h64": va_h64_sum / max(1, n_vb),
            }
        )
        print(
            f"  Ep {ep:02d}/{epochs:02d} {'[QAT]' if ep >= qat_epoch else '[FP ]'} | "
            f"tr_s={tr_s:.4f} va_s={va_s:.4f} | tr_l={tr_l:.4f} va_l={va_l:.4f} (nll={va_nll_sum/max(1,n_vb):.4f}, h64={va_h64_sum/max(1,n_vb):.4f})"
        )

        if va_tot < best_val:
            best_val = va_tot
            torch.save(
                {
                    "short_state": short_model.state_dict(),
                    "long_state": long_model.state_dict(),
                    "footprint": fp,
                    "epoch": ep,
                    "qat": ep >= qat_epoch,
                    "history": history,
                },
                ckpt_file,
            )

    elapsed = time.perf_counter() - t0
    print(f"[train] Finished {epochs} epochs in {elapsed:.1f}s -> saved {ckpt_file}")

    # Plot training curve
    eps = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    ax[0].plot(eps, [h["train_short"] for h in history], label="Train Short (H=4)")
    ax[0].plot(eps, [h["val_short"] for h in history], label="Val Short (H=4)")
    ax[0].axvline(qat_epoch, color="crimson", linestyle="--", label="QAT Start")
    ax[0].set_title("Short Horizon (H=4) Huber Loss")
    ax[0].set_xlabel("Epoch")
    ax[0].grid(alpha=0.3)
    ax[0].legend()

    ax[1].plot(eps, [h["train_long"] for h in history], label="Train Long (H=16/64)")
    ax[1].plot(eps, [h["val_long"] for h in history], label="Val Long (H=16/64)")
    ax[1].axvline(qat_epoch, color="crimson", linestyle="--", label="QAT Start")
    ax[1].set_title("Long Horizon (H=16 Beta-NLL + H=64) Loss")
    ax[1].set_xlabel("Epoch")
    ax[1].grid(alpha=0.3)
    ax[1].legend()

    plt.tight_layout()
    plt.savefig(res_dir / "training_curves.png")
    plt.close(fig)

    with open(res_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": elapsed, "device": device, "footprint": fp, "history": history}, f, indent=2)
    return {"ckpt": str(ckpt_file), "footprint": fp, "elapsed_s": elapsed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--n-train", type=int, default=12)
    parser.add_argument("--duration-h", type=float, default=3.0)
    parser.add_argument("--force-regen", action="store_true")
    args = parser.parse_args()
    train_orbit_film_tcn(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        n_train=args.n_train,
        duration_h=args.duration_h,
        force_regen=args.force_regen,
    )
