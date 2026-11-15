"""Step 12: robustness - does the detector still work on degraded copies of the same videos?

Real deepfakes reach people as re-uploads: WhatsApp/Facebook recompress them, shrink them
and squash the sound. Each LAV-DF test video in a balanced sample is re-encoded with ffmpeg
under several conditions and analysed again with the full pipeline:

  original        as released
  h264_crf35      heavy video compression (social-media level)
  360p            downscaled to 360 pixels high
  audio_aac32k    sound re-encoded at 32 kbit/s, 16 kHz (phone / messenger quality)
  combined        all three at once

    python scripts/eval_robustness.py --models /kaggle/working/models --lavdf-csv .../lavdf.csv \
        --out /kaggle/working/robustness --per-class 150
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402

CONDITIONS = {
    "original": None,
    "h264_crf35": ["-c:v", "libx264", "-crf", "35", "-preset", "veryfast", "-c:a", "copy"],
    "360p": ["-vf", "scale=-2:360", "-c:v", "libx264", "-crf", "23", "-preset", "veryfast", "-c:a", "copy"],
    "audio_aac32k": ["-c:v", "copy", "-c:a", "aac", "-b:a", "32k", "-ar", "16000"],
    "combined": ["-vf", "scale=-2:360", "-c:v", "libx264", "-crf", "35", "-preset", "veryfast",
                 "-c:a", "aac", "-b:a", "32k", "-ar", "16000"],
}


def degrade(src: str, args: list | None, tmpdir: Path) -> str:
    if args is None:
        return src
    dst = tmpdir / (Path(src).stem + ".mp4")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, *args, str(dst)], check=True)
    return str(dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--lavdf-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs/paths.yaml").read_text())
    root = ROOT / cfg["datasets"]["lavdf"]
    df = pd.read_csv(a.lavdf_csv)
    df = df[df["split"] == "test"]
    pick = pd.concat([g.sample(min(len(g), a.per_class), random_state=a.seed) for _, g in df.groupby("label")])
    print(f"{len(pick)} test videos x {len(CONDITIONS)} conditions")

    from dff.pipeline import Analyzer
    an = Analyzer(a.models)
    rows, t0 = [], time.time()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for k, r in enumerate(pick.itertuples(index=False)):
            src = str(root / r.path)
            for cond, args in CONDITIONS.items():
                row = {"sample_id": r.sample_id, "label": int(r.label), "video_fake": int(r.video_fake),
                       "audio_fake": int(r.audio_fake), "condition": cond}
                try:
                    res = an.analyze(degrade(src, args, td))
                    row.update(prob=res.fake_probability, voice=res.branch_scores["Voice"],
                               face=res.branch_scores["Face"], lip=res.branch_scores["Lip-sync"])
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {e}"[:200]
                rows.append(row)
            for f in td.iterdir():
                f.unlink()
            if k % 25 == 0:
                print(f"  {k + 1}/{len(pick)} videos  {(time.time() - t0) / 60:.1f} min", flush=True)

    s = pd.DataFrame(rows)
    s.to_csv(out / "scores.csv", index=False)
    res = {}
    for cond, g in s[s["prob"].notna()].groupby("condition", sort=False):
        res[cond] = {"fusion": metrics.summary(g["label"], g["prob"])}
        for b in ("voice", "face", "lip"):
            d = g[g[b].notna()]
            res[cond][b] = metrics.auc(d["label"], d[b]) if len(d) else None
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
