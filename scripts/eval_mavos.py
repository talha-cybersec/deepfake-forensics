"""Step 11: cross-dataset test on MAVOS-DD (2025, 8 languages, 7 generators) - videos the
models have never seen, made by different tools, mostly in other languages.

The dataset's own test protocol is kept:
  in-domain        generator and language both seen in MAVOS-DD training (not ours: we never trained on it)
  open-set model   generator not in MAVOS-DD training
  open-set language language not in MAVOS-DD training
For us every subset is cross-dataset; the split shows how performance changes with the
kind of novelty. A balanced subset is sampled from each (label x protocol) cell.

    python scripts/eval_mavos.py --models /kaggle/working/models --out /kaggle/working/mavos --per-cell 150
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402

REPO = "unibuc-cs/MAVOS-DD"


def load_metadata(work: Path) -> pd.DataFrame:
    """Download everything except videos, then read the metadata (HF 'load_from_disk' folder,
    or any parquet/csv/json table with a video_path column)."""
    from huggingface_hub import HfApi, snapshot_download
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    vids = [f for f in files if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm"))]
    print(f"repo files: {len(files):,} ({len(vids):,} videos)")
    local = Path(snapshot_download(REPO, repo_type="dataset", local_dir=str(work / "meta"),
                                   ignore_patterns=["*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"]))
    for cand in [local] + sorted({p.parent for p in local.rglob("state.json")}):
        if (cand / "state.json").exists() or (cand / "dataset_info.json").exists():
            try:
                from datasets import load_from_disk
                df = load_from_disk(str(cand)).to_pandas()
                if "video_path" in df:
                    print(f"metadata from {cand}: {len(df):,} rows, columns {list(df.columns)}")
                    return df, set(vids)
            except Exception as e:
                print(f"  could not load {cand}: {e}")
    for f in sorted(local.rglob("*")):
        if f.suffix in (".parquet", ".csv", ".json", ".jsonl") and f.stat().st_size > 1000:
            try:
                df = (pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) if f.suffix == ".csv"
                      else pd.read_json(f, lines=f.suffix == ".jsonl"))
                if "video_path" in df:
                    print(f"metadata from {f}: {len(df):,} rows")
                    return df, set(vids)
            except Exception:
                pass
    raise RuntimeError("MAVOS-DD metadata not found; inspect the downloaded 'meta' folder")


def protocol(r) -> str:
    if not r["open_set_model"] and not r["open_set_language"]:
        return "in_domain"
    if r["open_set_model"] and not r["open_set_language"]:
        return "open_model"
    if r["open_set_language"] and not r["open_set_model"]:
        return "open_language"
    return "open_both"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/mavos")
    ap.add_argument("--per-cell", type=int, default=150, help="videos per (real/fake x protocol) cell")
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)

    meta, available = load_metadata(work)
    meta["label"] = meta["label"].astype(str).str.lower().map(lambda s: 1 if s in ("fake", "1", "true") else 0)
    test = meta[meta["split"].astype(str).str.lower() == "test"].copy()
    test["protocol"] = test.apply(protocol, axis=1)
    test = test[test["video_path"].isin(available)] if available else test
    print("test videos by protocol x label:\n" + test.groupby(["protocol", "label"]).size().to_string())
    pick = pd.concat([g.sample(min(len(g), a.per_cell), random_state=a.seed)
                      for _, g in test.groupby(["protocol", "label"])]).reset_index(drop=True)
    print(f"evaluating {len(pick)} videos")

    from huggingface_hub import hf_hub_download
    def fetch(p):
        try:
            return hf_hub_download(REPO, p, repo_type="dataset", local_dir=str(work / "videos"))
        except Exception as e:
            return None
    pool = ThreadPoolExecutor(8)
    futures = [pool.submit(fetch, p) for p in pick["video_path"]]

    from dff.pipeline import Analyzer
    an = Analyzer(a.models)
    rows, t0 = [], time.time()
    for k, (fut, (_, r)) in enumerate(zip(futures, pick.iterrows())):
        local = fut.result()
        to01 = lambda v: int(str(v).lower() in ("1", "true", "fake"))
        row = {"video_path": r["video_path"], "label": int(r["label"]), "protocol": r["protocol"],
               "video_fake": to01(r.get("video_fake", r["label"])), "audio_fake": to01(r.get("audio_fake", 0)),
               "language": r.get("language", ""), "generative_method": r.get("generative_method", "")}
        if local is None:
            row["error"] = "download failed"
        else:
            try:
                res = an.analyze(local, max_seconds=a.max_seconds, detect_every=3)
                row.update(prob=res.fake_probability, verdict=res.verdict,
                           voice=res.branch_scores["Voice"], face=res.branch_scores["Face"],
                           lip=res.branch_scores["Lip-sync"], n_segments=len(res.segments), notes=" | ".join(res.notes))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:200]
            Path(local).unlink(missing_ok=True)
        rows.append(row)
        if k % 50 == 0:
            print(f"  {k + 1}/{len(pick)}  {(time.time() - t0) / 60:.1f} min", flush=True)
            pd.DataFrame(rows).to_csv(out / "scores.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "scores.csv", index=False)
    ok = df[df["prob"].notna()] if "prob" in df else df.iloc[0:0]
    print(f"scored {len(ok)}/{len(df)} videos")
    thr = an.fusion.threshold
    res = {"videos": int(len(ok)), "threshold": thr, "overall": {}, "by_protocol": {}, "by_generator": {},
           "by_language": {}, "branches": {}}
    def block(d):
        r = metrics.summary(d["label"], d["prob"])
        yp = d["prob"] >= thr
        r["balanced_accuracy"] = float(0.5 * (yp[d["label"] == 1].mean() + (~yp[d["label"] == 0]).mean())) \
            if d["label"].nunique() == 2 else float("nan")
        return r
    res["overall"] = block(ok)
    reals = ok[ok["label"] == 0]
    for p_, g in ok.groupby("protocol"):
        res["by_protocol"][p_] = block(g)
    for gen, g in ok[ok["label"] == 1].groupby("generative_method"):
        res["by_generator"][gen] = metrics.summary(pd.concat([reals["label"], g["label"]]), pd.concat([reals["prob"], g["prob"]]))
    for lang, g in ok.groupby("language"):
        res["by_language"][lang] = block(g)
    res["by_fake_type"] = {}
    for kind, q in (("face_only", "video_fake==1 and audio_fake==0"), ("voice_only", "video_fake==0 and audio_fake==1"),
                    ("both", "video_fake==1 and audio_fake==1")):
        sub = pd.concat([reals, ok[ok["label"] == 1].query(q)])
        if sub["label"].nunique() == 2:
            res["by_fake_type"][kind] = {"fusion": metrics.summary(sub["label"], sub["prob"]),
                                         **{b: metrics.auc(sub.loc[sub[b].notna(), "label"], sub.loc[sub[b].notna(), b])
                                            for b in ("voice", "face", "lip")}}
    for b in ("voice", "face", "lip"):
        d = ok[ok[b].notna()]
        res["branches"][b] = metrics.summary(d["label"], d[b]) if len(d) else None
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
