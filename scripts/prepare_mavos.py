"""Step 13.1: download a balanced MAVOS-DD TRAIN/VALIDATION subset and write data/manifests/mavos.csv.

Only MAVOS-DD's own training generators and languages are used here; its test split (with
unseen generators and languages) stays untouched for scripts/eval_mavos.py, so the
cross-generator test remains fair after fine-tuning.

    python scripts/prepare_mavos.py --per-cell 40 --val-per-cell 8
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_mavos import REPO, load_metadata  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=40, help="train videos per (label x generator x language)")
    ap.add_argument("--val-per-cell", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--relabel", default=None,
                    help="only fix video_fake/audio_fake of an existing mavos.csv from the metadata, then exit")
    a = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/paths.yaml").read_text())
    root = ROOT / cfg["datasets"]["mavos"]
    root.mkdir(parents=True, exist_ok=True)
    meta, available = load_metadata(Path("/tmp/mavos_meta"))
    to01 = lambda c: meta[c].astype(str).str.lower().isin(["1", "true", "fake"]).astype(int) if c in meta else None
    if a.relabel:
        man = pd.read_csv(a.relabel)
        lab = pd.DataFrame({"path": meta["video_path"], "vf": to01("video_fake"), "af": to01("audio_fake")})
        man = man.drop(columns=["video_fake", "audio_fake"]).merge(lab, on="path", how="left") \
                 .rename(columns={"vf": "video_fake", "af": "audio_fake"})
        man.to_csv(a.relabel, index=False)
        print(f"relabelled {a.relabel}:\n" + man.groupby(["label", "video_fake", "audio_fake"]).size().to_string())
        return 0
    meta["label"] = meta["label"].astype(str).str.lower().map(lambda s: 1 if s in ("fake", "1", "true") else 0)
    meta["split_"] = meta["split"].astype(str).str.lower().replace({"validation": "val", "valid": "val", "dev": "val"})
    if available:
        meta = meta[meta["video_path"].isin(available)]
    print(meta.groupby(["split_", "label"]).size().to_string())

    parts = []
    for split, n in (("train", a.per_cell), ("val", a.val_per_cell)):
        m = meta[meta["split_"] == split]
        for (label, lang), g in m.groupby(["label", "language"]):
            if label == 1:      # n per generator in this language
                parts += [gg.sample(min(len(gg), n), random_state=a.seed) for _, gg in g.groupby("generative_method")]
            else:               # as many real videos as fakes in this language, so the classes stay balanced
                n_fake_gens = m[(m["label"] == 1) & (m["language"] == lang)]["generative_method"].nunique()
                parts.append(g.sample(min(len(g), n * max(1, n_fake_gens)), random_state=a.seed))
    pick = pd.concat(parts).reset_index(drop=True)
    print(f"downloading {len(pick)} videos")

    from huggingface_hub import hf_hub_download

    def fetch(p):
        try:
            hf_hub_download(REPO, p, repo_type="dataset", local_dir=str(root))
            return True
        except Exception:
            return False
    with ThreadPoolExecutor(a.workers) as pool:
        ok = list(pool.map(fetch, pick["video_path"]))
    pick = pick[ok]
    sid = lambda p: "mavos_" + re.sub(r"[^A-Za-z0-9]+", "_", p)[:120]
    man = pd.DataFrame({
        "dataset": "mavos", "sample_id": [sid(p) for p in pick["video_path"]], "path": pick["video_path"],
        "modality": "av", "split": pick["split_"], "label": pick["label"],
        "video_fake": to01("video_fake").loc[pick.index] if "video_fake" in pick else pick["label"],
        "audio_fake": to01("audio_fake").loc[pick.index] if "audio_fake" in pick else -1, "fake_periods": "[]", "group": pick["video_path"], "duration": float("nan"),
        "source_attack": pick["generative_method"].astype(str)})
    out = ROOT / cfg["manifests"] / "mavos.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(out, index=False)
    print(f"wrote {len(man)} rows -> {out}")
    print(man.groupby(["split", "label"]).size().to_string())
    print(man.groupby("source_attack").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
