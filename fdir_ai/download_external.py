"""Download (small) external spacecraft telemetry subsets used by eval_real_datasets.

Sources
-------
1. NASA SMAP/MSL (Telemanom release, anonymised & pre-scaled to [-1, 1]) mirrored as
   per-channel Parquet on the Hugging Face Hub (`appleparan/telemanom`).
2. ESA-ADB: the official records live on Zenodo (blocked on this network); we try the
   GitHub sample bundle and otherwise report it as unavailable instead of faking data.

Only the scalar `value` column of each channel is required by the evaluation, so the
Parquet mirrors keep the download to ~20 MB instead of the full 1.4 GB raw archive.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import urllib.request

HF_BASE = "https://huggingface.co/datasets/appleparan/telemanom/resolve/main"
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def load_label_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def download_telemanom(out_dir: Path, max_channels: int = 0, workers: int = 8) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "labeled_anomalies.csv"
    if not csv_path.exists():
        csv_path.write_bytes(_get(f"{HF_BASE}/labeled_anomalies.csv"))
    rows = load_label_rows(csv_path)
    chans = [r["chan_id"] for r in rows]
    if max_channels:
        chans = chans[:max_channels]

    jobs = []
    for ch in chans:
        for split in ("train", "test"):
            dst = out_dir / f"{split}_{ch}.parquet"
            if dst.exists() and dst.stat().st_size > 512:
                continue
            jobs.append((split, ch, dst))

    print(f"[download] {len(chans)} channels, {len(jobs)} parquet files pending")
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_get, f"{HF_BASE}/data/{split}/{ch}.parquet"): (split, ch, dst)
            for split, ch, dst in jobs
        }
        for i, fut in enumerate(as_completed(futs), 1):
            split, ch, dst = futs[fut]
            try:
                dst.write_bytes(fut.result())
            except Exception as exc:  # noqa: BLE001
                failed.append((split, ch, repr(exc)))
                print(f"  [warn] {split}/{ch}: {exc}")
            if i % 20 == 0:
                print(f"  [{i}/{len(jobs)}] downloaded")

    manifest = {
        "source": "NASA SMAP/MSL via Telemanom (anonymised, pre-scaled [-1,1])",
        "hub": "appleparan/telemanom",
        "n_channels": len(chans),
        "n_train_files": len(list(out_dir.glob("train_*.parquet"))),
        "n_test_files": len(list(out_dir.glob("test_*.parquet"))),
        "failed": failed,
    }
    (out_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[download] done: {manifest['n_train_files']} train / {manifest['n_test_files']} test")
    return manifest


def try_esa_adb(out_dir: Path) -> dict:
    """Record ESA-ADB availability honestly (Zenodo blocked; public repo ships no records)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = [
        "https://raw.githubusercontent.com/esa/ESA-ADB/main/README.md",
        "https://zenodo.org/records/7529242",
    ]
    status = {}
    for url in probe:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                status[url] = r.status
        except Exception as exc:  # noqa: BLE001
            status[url] = f"{type(exc).__name__}: {exc}"
    info = {
        "dataset": "ESA-ADB (ESA Anomaly Detection Benchmark)",
        "available": False,
        "probe": status,
        "reason": "Official Mission1/Mission2 records are hosted on Zenodo which is blocked in this "
        "environment; ESA-ADB is therefore reported as not evaluated rather than substituted.",
    }
    (out_dir / "esa_adb_status.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[esa-adb] available={info['available']} probe={status}")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fdir_ai/data/external/telemanom")
    ap.add_argument("--max-channels", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.out)
    download_telemanom(root, max_channels=args.max_channels, workers=args.workers)
    try_esa_adb(root.parent / "esa_adb")
