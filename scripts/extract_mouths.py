"""Step 8.1: mouth crops (64x64 grayscale, every frame) for the lip-sync branch.

Re-uses the face track from Step 5 (boxes + landmarks for every frame), so no detection is
needed here. Same balanced video subset rule as before (--per-class, --seed).

    python scripts/extract_mouths.py --faces /tmp/faces/lavdf --split train --per-class 8000 --out /tmp/mouths
"""
from __future__ import annotations

import argparse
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

from dff.data.manifests import balanced_subset  # noqa: E402
from dff.lipsync.mouths import mouth_crops  # noqa: E402


def _work(job):
    import cv2
    cv2.setNumThreads(1)
    try:
        z = np.load(job["npz"])
        m = mouth_crops(job["video"], z["boxes"], z["landmarks"], job["size"])
        if len(m) == 0:
            return job["sample_id"], 0, "no frames decoded"
        tmp = job["out"] + ".tmp.npy"
        np.save(tmp, m)
        os.replace(tmp, job["out"])
        return job["sample_id"], len(m), ""
    except Exception as e:
        return job["sample_id"], 0, f"{type(e).__name__}: {e}"[:200]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True, help="folder with train/ val/ test/ .npz from Step 5")
    ap.add_argument("--split", required=True)
    ap.add_argument("--per-class", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/paths.yaml").read_text())
    root = ROOT / cfg["datasets"]["lavdf"]
    df = pd.read_csv(ROOT / cfg["manifests"] / "lavdf.csv")
    df = balanced_subset(df[df["split"] == a.split], a.per_class, a.seed)
    out_dir = Path(a.out) / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    faces = Path(a.faces) / a.split
    jobs = []
    for r in df.itertuples(index=False):
        npz, out = faces / f"{r.sample_id}.npz", out_dir / f"{r.sample_id}.npy"
        if npz.exists() and not out.exists():
            jobs.append({"sample_id": r.sample_id, "npz": str(npz), "video": str(root / r.path),
                         "out": str(out), "size": a.size})
    print(f"{a.split}: {len(df)} selected, {len(jobs)} to extract with {a.workers} workers", flush=True)
    if not jobs:
        return 0
    from tqdm import tqdm
    t0, bad = time.time(), []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for sid, n, err in tqdm(pool.imap_unordered(_work, jobs, chunksize=8), total=len(jobs), mininterval=30):
            if err:
                bad.append((sid, err))
    print(f"done in {(time.time() - t0) / 60:.1f} min, failed {len(bad)}" + (f" e.g. {bad[:3]}" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
