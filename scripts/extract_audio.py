"""Step 6.1: pull the sound track out of LAV-DF videos as 16 kHz mono FLAC.

Uses exactly the same video subset as Step 5 (same --per-class and --seed), so the face
crops and the audio of a video always match. FLAC is lossless: lossy formats (mp3, opus)
would smear the tiny artefacts that give a cloned voice away.

    python scripts/extract_audio.py --split train --per-class 12000 --out /kaggle/working/audio
    python scripts/extract_audio.py --split test --out /kaggle/working/audio       # whole split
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

from dff.audio.io import SR, decode_with_ffmpeg  # noqa: E402
from dff.data.manifests import balanced_subset  # noqa: E402


def _work(job: dict) -> dict:
    import soundfile as sf
    t0 = time.time()
    row = {"sample_id": job["sample_id"], "ok": 0, "seconds": 0.0, "error": ""}
    try:
        x = decode_with_ffmpeg(job["video"], SR)
        if len(x) < SR // 10:
            raise ValueError("no audio track (or shorter than 0.1 s)")
        out = Path(job["out"])
        tmp = out.with_name(out.stem + ".tmp.flac")
        sf.write(str(tmp), np.clip(x, -1, 1), SR, subtype="PCM_16")
        tmp.replace(out)
        row.update(ok=1, seconds=round(len(x) / SR, 3))
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    row["secs"] = round(time.time() - t0, 2)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--per-class", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/audio"))
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/paths.yaml").read_text())
    root = ROOT / cfg["datasets"]["lavdf"]
    df = pd.read_csv(ROOT / cfg["manifests"] / "lavdf.csv")
    df = balanced_subset(df[df["split"] == a.split], a.per_class, a.seed)
    if a.limit:
        df = df.head(a.limit)

    out_dir = Path(a.out) / "lavdf" / a.split
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [{"sample_id": r.sample_id, "video": str(root / r.path), "out": str(out_dir / f"{r.sample_id}.flac")}
            for r in df.itertuples(index=False) if not (out_dir / f"{r.sample_id}.flac").exists()]
    print(f"lavdf/{a.split}: {len(df)} selected, {len(df) - len(jobs)} already done, "
          f"{len(jobs)} to extract with {a.workers} workers")
    if not jobs:
        return 0

    from tqdm import tqdm
    t0, rows = time.time(), []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for row in tqdm(pool.imap_unordered(_work, jobs, chunksize=8), total=len(jobs), smoothing=0.05):
            rows.append(row)
    res = pd.DataFrame(rows)
    index = Path(a.out) / "lavdf" / f"index_{a.split}.csv"
    res.to_csv(index, mode="a", header=not index.exists(), index=False)

    ok = res[res.ok == 1]
    took = time.time() - t0
    print(f"\ndone: {len(ok)}/{len(res)} ok in {took / 60:.1f} min, "
          f"{ok['seconds'].sum() / 3600:.1f} h of audio")
    if len(ok) < len(res):
        print(res[res.ok == 0][["sample_id", "error"]].head().to_string(index=False))
    size = sum(p.stat().st_size for p in out_dir.glob("*.flac"))
    print(f"output: {size / 1e9:.2f} GB in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
