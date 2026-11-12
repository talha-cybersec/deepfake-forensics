"""Make a contact sheet of extracted face crops, to check Step 5 by eye.

Each row is one video; green border = genuine face frame, red border = manipulated face frame.
The 5 YuNet landmarks are drawn as dots, so you can see the tracker stayed on the face.

    python scripts/preview_faces.py --dir data/faces/lavdf/train --videos 8 --out preview.png
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff.video.faces import load_crops  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--videos", type=int, default=8)
    ap.add_argument("--per-row", type=int, default=8)
    ap.add_argument("--thumb", type=int, default=112)
    ap.add_argument("--out", default="faces_preview.png")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = sorted(Path(a.dir).glob("*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise SystemExit(f"no .npz files in {a.dir}")
    random.Random(a.seed).shuffle(files)

    # prefer a mix: videos with at least one fake frame first, then genuine ones
    with_fake, genuine = [], []
    for f in files:
        z = np.load(f)
        (with_fake if z["frame_label"].any() else genuine).append(f)
        if len(with_fake) >= a.videos // 2 and len(genuine) >= a.videos:
            break
    pick = (with_fake[: a.videos // 2] + genuine)[: a.videos]

    t, rows = a.thumb, []
    for f in pick:
        z = np.load(f)
        crops, labels, lms = load_crops(z), z["frame_label"], z["crop_landmarks"]
        sel = np.linspace(0, len(crops) - 1, min(a.per_row, len(crops))).round().astype(int)
        tiles = []
        for i in sel:
            img = crops[i].copy()
            for (x, y) in lms[i]:
                cv2.circle(img, (int(x), int(y)), max(2, img.shape[0] // 80), (255, 255, 0), -1)
            img = cv2.resize(img, (t, t), interpolation=cv2.INTER_AREA)
            color = (0, 0, 255) if labels[i] else (0, 200, 0)
            img = cv2.copyMakeBorder(img, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=color)
            tiles.append(img)
        while len(tiles) < a.per_row:
            tiles.append(np.zeros_like(tiles[0]))
        row = np.concatenate(tiles, 1)
        bar = np.full((22, row.shape[1], 3), 255, np.uint8)
        txt = f"{f.stem}  frames={int(z['n_frames'])}  face found in {float(z['det_rate']) * 100:.0f}% of checked frames"
        cv2.putText(bar, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row], 0))

    sheet = np.concatenate(rows, 0)
    cv2.imwrite(a.out, sheet)
    print(f"saved {a.out}  ({len(pick)} videos)")


if __name__ == "__main__":
    main()
