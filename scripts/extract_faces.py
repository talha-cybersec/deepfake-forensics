"""Step 5: detect, track and crop faces for every video in a manifest split.

Output, one small file per video:  <out>/<dataset>/<split>/<sample_id>.npz
  boxes / landmarks for EVERY frame (lets later steps crop any frame without re-detecting),
  16 face crops (224x224 JPEG) with a per-frame fake/real label, and quality stats.
Plus an index CSV per run with one row per video (ok, det_rate, seconds...).

The run is resumable (finished videos are skipped) and can be split into shards, so the
work can be spread across several Kaggle sessions or teammates' accounts.

    python scripts/extract_faces.py --dataset lavdf --split train --per-class 12000
    python scripts/extract_faces.py --dataset lavdf --split test  --per-class 3000 --shard 0 --num-shards 2
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff.video import faces as F  # noqa: E402

_det = None
_cfg = None


def _init(model_path: str, cfg: dict) -> None:
    global _det, _cfg
    import cv2
    cv2.setNumThreads(1)  # one process per core is faster than threads inside OpenCV
    _det, _cfg = F.FaceDetector(model_path), cfg


def _work(job: dict) -> dict:
    t0 = time.time()
    row = {"sample_id": job["sample_id"], "label": job["label"], "ok": 0,
           "n_frames": 0, "det_rate": 0.0, "secs": 0.0, "error": ""}
    try:
        res = F.process_video(job["video"], _det, fake_periods=json.loads(job["fake_periods"]),
                              video_fake=int(job["video_fake"]), label=int(job["label"]), **_cfg)
        if res is None:
            row["error"] = "no face found"
        else:
            out = Path(job["out"])
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez(tmp, **res)
            tmp.replace(out)  # write-then-rename: a killed session never leaves a half file
            row.update(ok=1, n_frames=int(res["n_frames"]), det_rate=float(res["det_rate"]))
    except Exception as e:  # one broken video must not stop a 10-hour run
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    row["secs"] = round(time.time() - t0, 2)
    return row


def select(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Balanced, reproducible subset: up to per_class real + per_class fake videos."""
    if per_class <= 0:
        return df
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sort_values("sample_id")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["lavdf", "dfdc"])
    ap.add_argument("--split", required=True, help="train / val / test / smoke / all")
    ap.add_argument("--per-class", type=int, default=0, help="real and fake videos each (0 = all)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "data/faces"))
    ap.add_argument("--model", default=str(ROOT / "data/models/yunet.onnx"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--crops", type=int, default=16)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--scale", type=float, default=1.3)
    ap.add_argument("--detect-every", type=int, default=2)
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many videos (quick tests)")
    ap.add_argument("--retry-failed", action="store_true", help="try again videos that failed before")
    a = ap.parse_args()

    cfg_paths = yaml.safe_load((ROOT / "configs/paths.yaml").read_text())
    data_root = ROOT / cfg_paths["datasets"][a.dataset]
    df = pd.read_csv(ROOT / cfg_paths["manifests"] / f"{a.dataset}.csv")
    if a.split != "all":
        df = df[df["split"] == a.split]
    df = select(df, a.per_class, a.seed)
    df = df.iloc[a.shard::a.num_shards]
    if a.limit:
        df = df.head(a.limit)

    out_dir = Path(a.out) / a.dataset / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = set()
    if not a.retry_failed:
        for idx_file in (Path(a.out) / a.dataset).glob(f"index_{a.split}_shard*.csv"):
            prev = pd.read_csv(idx_file)
            failed |= set(prev.loc[prev["ok"] == 0, "sample_id"])
    jobs = []
    for r in df.itertuples(index=False):
        out = out_dir / f"{r.sample_id}.npz"
        if out.exists() or r.sample_id in failed:
            continue
        jobs.append({"sample_id": r.sample_id, "label": r.label, "video": str(data_root / r.path),
                     "fake_periods": r.fake_periods, "video_fake": r.video_fake, "out": str(out)})
    print(f"{a.dataset}/{a.split} shard {a.shard}/{a.num_shards}: {len(df)} selected, "
          f"{len(df) - len(jobs)} already done or failed before, {len(jobs)} to process with {a.workers} workers")
    if not jobs:
        return 0

    model = F.ensure_yunet(a.model)
    cfg = dict(n_crops=a.crops, size=a.size, scale=a.scale,
               detect_every=a.detect_every, jpeg_quality=a.jpeg_quality)
    index_path = Path(a.out) / a.dataset / f"index_{a.split}_shard{a.shard}.csv"
    write_header = not index_path.exists()

    from tqdm import tqdm
    t0, n_ok, rows = time.time(), 0, []
    with mp.get_context("spawn").Pool(a.workers, _init, (str(model), cfg)) as pool, \
            open(index_path, "a") as fh:
        for row in tqdm(pool.imap_unordered(_work, jobs, chunksize=4), total=len(jobs), smoothing=0.05):
            rows.append(row)
            n_ok += row["ok"]
            pd.DataFrame([row]).to_csv(fh, header=write_header, index=False)
            write_header = False
            fh.flush()

    res = pd.DataFrame(rows)
    took = time.time() - t0
    print(f"\ndone: {n_ok}/{len(res)} ok in {took / 60:.1f} min "
          f"({len(res) / max(took, 1e-6):.2f} videos/s)")
    print(f"mean face-detection rate: {res.loc[res.ok == 1, 'det_rate'].mean():.3f}")
    bad = res[res.ok == 0]
    if len(bad):
        print(f"failed: {len(bad)}  e.g.\n{bad[['sample_id', 'error']].head().to_string(index=False)}")
    sizes = [p.stat().st_size for p in out_dir.glob("*.npz")]
    if sizes:
        print(f"output: {len(sizes)} files, {sum(sizes) / 1e9:.2f} GB, "
              f"{np.mean(sizes) / 1e3:.0f} KB per video")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
