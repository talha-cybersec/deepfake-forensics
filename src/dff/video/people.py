"""Follow every face in a video (multi-person mode).

Each person gets their own box track. A track is only 'visible' on frames close to real
detections: gaps up to ~1 s are bridged (a blink of the detector), longer gaps mean the
person left the picture or the camera moved away. When the same face comes back at about
the same place and size it is joined to its old track, so a camera pan does not split one
person into two.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dff.video.faces import _iou, _smooth


@dataclass
class Track:
    boxes: np.ndarray      # (n, 4) xyxy, interpolated + smoothed (only meaningful where visible)
    lms: np.ndarray        # (n, 5, 2) landmarks
    detected: np.ndarray   # (n,) bool, detector actually found this face on that frame
    visible: np.ndarray    # (n,) bool, face on screen (detections with gaps <= ~1 s bridged)
    size_px: float         # median face box side while visible
    centre_x: float        # median horizontal position (people are numbered left to right)

    @property
    def visible_frames(self) -> int:
        return int(self.visible.sum())


def _box_xyxy(d: np.ndarray) -> np.ndarray:
    return np.c_[d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]]


def _same_person(a: dict, b: dict) -> bool:
    """Is track b (later, no time overlap) plausibly the same face as track a coming back?"""
    fa = a["frames"][-1]; fb = b["frames"][0]
    if fb <= fa:
        return False
    ba, bb = a["box"][fa], b["box"][fb]
    sa, sb = max(ba[2] - ba[0], ba[3] - ba[1]), max(bb[2] - bb[0], bb[3] - bb[1])
    ca, cb = (ba[:2] + ba[2:]) / 2, (bb[:2] + bb[2:]) / 2
    return 0.67 <= sb / max(sa, 1e-6) <= 1.5 and np.linalg.norm(ca - cb) < 1.0 * max(sa, sb)


def track_all_faces(dets: dict[int, np.ndarray], n_frames: int, fps: float, min_iou: float = 0.2,
                    max_gap_s: float = 1.0, min_seen_s: float = 0.5, min_conf: float = 0.6,
                    smooth_window: int = 5) -> list[Track]:
    """dets: frame index -> (N, 15) YuNet detections. Returns tracks sorted left to right."""
    max_gap = max(1, int(round(max_gap_s * fps)))
    live: list[dict] = []
    for i in sorted(dets):
        d = dets[i]
        if i >= n_frames or len(d) == 0:
            continue
        d = d[d[:, 14] >= min_conf] if d.shape[1] > 14 else d
        if len(d) == 0:
            continue
        xyxy = _box_xyxy(d)
        cand = [t for t in live if i - t["frames"][-1] <= max_gap]
        pairs = sorted(((float(_iou(t["last"], xyxy[k:k + 1])[0]), ti, k)
                        for ti, t in enumerate(cand) for k in range(len(xyxy))), reverse=True)
        used_t, used_d = set(), set()
        for iou, ti, k in pairs:
            if iou < min_iou or ti in used_t or k in used_d:
                continue
            used_t.add(ti); used_d.add(k)
            t = cand[ti]
            t["frames"].append(i); t["box"][i] = xyxy[k]; t["lm"][i] = d[k, 4:14].reshape(5, 2)
            t["last"] = xyxy[k]
        for k in range(len(xyxy)):
            if k not in used_d:
                live.append({"frames": [i], "box": {i: xyxy[k]}, "lm": {i: d[k, 4:14].reshape(5, 2)},
                             "last": xyxy[k]})

    # join a face that comes back after a long gap (camera pan, person stepped out)
    live.sort(key=lambda t: t["frames"][0])
    merged: list[dict] = []
    for t in live:
        for m in merged:
            if _same_person(m, t):
                m["frames"] += t["frames"]; m["box"].update(t["box"]); m["lm"].update(t["lm"]); m["last"] = t["last"]
                break
        else:
            merged.append(t)

    step = max(1, int(np.median(np.diff(sorted(dets)))) if len(dets) > 1 else 1)
    out = []
    for t in merged:
        if len(t["frames"]) * step / fps < min_seen_s:
            continue
        out.append(_finish(t, n_frames, max_gap, smooth_window))
    out.sort(key=lambda tr: tr.centre_x)
    return out


def _finish(t: dict, n: int, max_gap: int, smooth_window: int) -> Track:
    hits = np.array(sorted(t["frames"]))
    boxes = np.full((n, 4), np.nan, np.float32)
    lms = np.full((n, 5, 2), np.nan, np.float32)
    for i in hits:
        boxes[i], lms[i] = t["box"][i], t["lm"][i]
    detected = ~np.isnan(boxes[:, 0])
    visible = np.zeros(n, bool)
    visible[hits] = True
    for a, b in zip(hits[:-1], hits[1:]):
        if b - a <= max_gap:
            visible[a:b + 1] = True
    # a detection every `detect_every` frames: count the frame after the last hit as visible too
    visible[hits[-1]: min(n, hits[-1] + 2)] = True
    idx = np.arange(n)
    for c in range(4):
        boxes[:, c] = np.interp(idx, hits, boxes[hits, c])
    flat = lms.reshape(n, 10)
    for c in range(10):
        flat[:, c] = np.interp(idx, hits, flat[hits, c])
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    cxyw = _smooth(np.stack([cx, cy, size], 1), smooth_window)
    half = cxyw[:, 2:3] / 2
    boxes = np.concatenate([cxyw[:, :2] - half, cxyw[:, :2] + half], 1).astype(np.float32)
    lms = _smooth(flat, smooth_window).reshape(n, 5, 2).astype(np.float32)
    return Track(boxes=boxes, lms=lms, detected=detected, visible=visible,
                 size_px=float(np.median(size[visible])), centre_x=float(np.median(cx[visible])))


def runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """[start, end) index pairs of the True stretches in a boolean array."""
    e = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return [(int(s), int(f)) for s, f in zip(np.where(e == 1)[0], np.where(e == -1)[0]) if f - s >= min_len]

