"""Pick a small, varied set of LAV-DF test videos for a live demo.

Categories: real, voice-only fake, face-only fake, both fake.  For each category it
keeps videos the trained system already got right with confidence (from the fusion
test_scores.csv), 6-15 s long, fakes with one clear fake segment, and different
people where possible.  Writes the videos plus demo_guide.csv (expected answer and
the fake seconds) to --out.

    python scripts/pick_demo_videos.py --lavdf-root data/raw/LAV-DF \
        --scores /path/to/test_scores.csv --out /kaggle/working/demo --per-class 2
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

CATS = {
    "real":       (0, 0),
    "voice_fake": (0, 1),
    "face_fake":  (1, 0),
    "both_fake":  (1, 1),
}
EXPECT = {
    "real": "REAL - no manipulation",
    "voice_fake": "FAKE - voice bar high, red seconds on timeline",
    "face_fake": "FAKE - face/lip-sync bar high, red seconds on timeline",
    "both_fake": "FAKE - voice and face high, red seconds on timeline",
}


def load_meta(root: Path) -> pd.DataFrame:
    meta = sorted(root.rglob("metadata.json"), key=lambda m: len(m.parts))
    if not meta:
        raise FileNotFoundError(f"metadata.json not found under {root}")
    base = meta[0].parent
    rows = []
    for it in json.loads(meta[0].read_text()):
        f = it["file"]
        split = it.get("split") or f.split("/")[0]
        if split != "test":
            continue
        rows.append({
            "sample_id": f.rsplit(".", 1)[0].replace("/", "_"),
            "path": str(base / f),
            "video_fake": int(bool(it.get("modify_video"))),
            "audio_fake": int(bool(it.get("modify_audio"))),
            "periods": it.get("fake_periods") or [],
            "duration": float(it.get("duration") or 0),
            "person": it.get("original") or f,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lavdf-root", required=True)
    ap.add_argument("--scores", default=None, help="fusion test_scores.csv (recommended)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--min-dur", type=float, default=6.0)
    ap.add_argument("--max-dur", type=float, default=15.0)
    a = ap.parse_args()

    df = load_meta(Path(a.lavdf_root))
    df = df[(df.duration >= a.min_dur) & (df.duration <= a.max_dur)]
    if a.scores:
        sc = pd.read_csv(a.scores)
        df = df.merge(sc, on="sample_id", how="inner")
    else:
        print("WARNING: no scores file - picking by metadata only (results not pre-checked)")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    guide, used_people = [], set()
    for cat, (vf, af) in CATS.items():
        c = df[(df.video_fake == vf) & (df.audio_fake == af)].copy()
        if cat == "real":
            c = c[c.periods.map(len) == 0]
            if "fusion_prob" in c:
                c = c[c.fusion_prob < 0.05].sort_values("fusion_prob")
        else:
            c = c[c.periods.map(len) == 1]
            c = c[c.periods.map(lambda p: p[0][1] - p[0][0] >= 0.6)]
            if "fusion_prob" in c:
                c = c[c.fusion_prob > 0.95]
                if af:
                    c = c[c.voice_max > 0.9]
                if vf:
                    c = c[c.face_temporal > 0.9]
                if not af:
                    c = c[c.voice_max < 0.2]   # voice-free fake: voice detector must stay quiet
                c = c.sort_values("fusion_prob", ascending=False)
        c = c.sample(frac=1.0, random_state=7) if "fusion_prob" not in c else c
        picked = 0
        for _, r in c.iterrows():
            if r.person in used_people:
                continue
            used_people.add(r.person)
            picked += 1
            name = f"{len(guide) + 1:02d}_{cat}.mp4"
            shutil.copy2(r.path, out / name)
            secs = "; ".join(f"{s:.1f}-{e:.1f} s" for s, e in r.periods) or "-"
            guide.append({"file": name, "type": cat, "expected": EXPECT[cat],
                          "fake_seconds": secs, "duration_s": round(r.duration, 1),
                          "lavdf_id": r.sample_id,
                          "system_score": round(float(r.get("fusion_prob", float("nan"))), 3)})
            if picked == a.per_class:
                break
        print(f"{cat:11s}: picked {picked} (from {len(c)} candidates)")

    g = pd.DataFrame(guide)
    g.to_csv(out / "demo_guide.csv", index=False)
    print(g.to_string(index=False))
    shutil.make_archive(str(out), "zip", out)
    print(f"done -> {out}.zip")


if __name__ == "__main__":
    main()
