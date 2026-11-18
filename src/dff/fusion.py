"""Fusion: combine the face, voice and lip-sync branches into one verdict and one timeline.

Video level  : a logistic regression over the branch scores (each turned into a logit).
               Small and transparent: its weights say how much each branch counts.
Frame level  : every branch's per-frame probability is resampled to the video frame rate
               (25 fps), combined by a second logistic regression, and turned into
               fake segments [start, end] with a confidence: the timeline.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FPS = 25
VIDEO_FEATURES = ["voice_max", "voice_mean", "face_temporal", "face_mean", "lip_max", "lip_mean"]
FRAME_FEATURES = ["voice", "face", "lip"]


def logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- per-frame alignment
def voice_on_grid(voice_frames: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Voice model frames are 20 ms apart (centre = i*320+200 samples at 16 kHz)."""
    tv = (np.arange(len(voice_frames)) * 320 + 200) / 16000
    return np.interp(t, tv, voice_frames.astype(np.float64)) if len(tv) else np.full(len(t), np.nan)


def face_on_grid(face_t: np.ndarray, face_p: np.ndarray, t: np.ndarray) -> np.ndarray:
    ok = (face_t >= 0) & np.isfinite(face_p)
    if not ok.any():
        return np.full(len(t), np.nan)
    order = np.argsort(face_t[ok])
    return np.interp(t, face_t[ok][order], face_p[ok][order].astype(np.float64))


def frame_matrix(voice: np.ndarray, face: np.ndarray, lip: np.ndarray) -> np.ndarray:
    """(n, 3) logits; a missing branch (NaN) is filled with 0 (= probability 0.5, 'no opinion')."""
    x = np.stack([logit(np.nan_to_num(v, nan=0.5)) for v in (voice, face, lip)], 1)
    for j, v in enumerate((voice, face, lip)):
        x[~np.isfinite(v), j] = 0.0
    return x


# ---------------------------------------------------------------- segments and AP
def segments_from_scores(p: np.ndarray, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), min_frames: int = 2,
                         gap: int = 2, nms_iou: float = 0.7) -> list[tuple[float, float, float]]:
    """Turn a per-frame fake probability into proposals (start_s, end_s, score)."""
    props = []
    for th in thresholds:
        on = p > th
        if gap:
            idx = np.where(on)[0]
            for a, b in zip(idx[:-1], idx[1:]):
                if 1 < b - a <= gap + 1:
                    on[a:b] = True
        edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
        for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if e - s >= min_frames:
                props.append((s / FPS, e / FPS, float(p[s:e].mean())))
    props.sort(key=lambda x: -x[2])
    keep = []
    for pr in props:
        if all(iou1d(pr, k) < nms_iou for k in keep):
            keep.append(pr)
    return keep


def iou1d(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def temporal_ap(props: dict, gts: dict, iou_thr: float) -> float:
    """Average precision of fake-segment proposals over the whole test set (ActivityNet-style)."""
    n_gt = sum(len(g) for g in gts.values())
    if n_gt == 0:
        return float("nan")
    allp = sorted(((sc, v, s, e) for v, ps in props.items() for s, e, sc in ps), key=lambda x: -x[0])
    used = {v: np.zeros(len(g), bool) for v, g in gts.items()}
    tp = np.zeros(len(allp)); fp = np.zeros(len(allp))
    for i, (sc, v, s, e) in enumerate(allp):
        g = gts.get(v, [])
        best, bj = 0.0, -1
        for j, gg in enumerate(g):
            iou = iou1d((s, e), gg)
            if iou > best:
                best, bj = iou, j
        if best >= iou_thr and not used[v][bj]:
            tp[i], used[v][bj] = 1, True
        else:
            fp[i] = 1
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def average_recall(props: dict, gts: dict, top_n: int, thresholds=np.arange(0.5, 1.0, 0.05)) -> float:
    rec = []
    for th in thresholds:
        hit = total = 0
        for v, g in gts.items():
            ps = props.get(v, [])[:top_n]
            for gg in g:
                total += 1
                hit += any(iou1d((s, e), gg) >= th for s, e, _ in ps)
        rec.append(hit / max(total, 1))
    return float(np.mean(rec))


# ---------------------------------------------------------------- saved model (used by the app)
def save_model(path: str | Path, video_lr, video_scaler, threshold: float, frame_lr) -> None:
    d = {"video_features": VIDEO_FEATURES,
         "video_mean": video_scaler.mean_.tolist(), "video_scale": video_scaler.scale_.tolist(),
         "video_coef": video_lr.coef_[0].tolist(), "video_intercept": float(video_lr.intercept_[0]),
         "video_threshold": float(threshold),
         "frame_features": FRAME_FEATURES,
         "frame_coef": frame_lr.coef_[0].tolist(), "frame_intercept": float(frame_lr.intercept_[0])}
    Path(path).write_text(json.dumps(d, indent=1))


BRANCH_FEATURES = {"voice": ["voice_max", "voice_mean"], "face": ["face_temporal", "face_mean"],
                   "lip": ["lip_max", "lip_mean"]}


def subset_key(branches) -> str:
    return "+".join(b for b in ("voice", "face", "lip") if b in branches)


class FusionModel:
    """Clip-level fusion. When a detector is skipped (no face, no speech, face too small ...) the
    verdict uses a fusion model fitted on exactly the detectors that ran ('subsets' in the json),
    instead of pretending the skipped one said 50%."""

    def __init__(self, path: str | Path):
        self.d = json.loads(Path(path).read_text())

    @staticmethod
    def _apply(m: dict, scores: dict) -> float:
        x = logit([scores[k] for k in m["features"]])
        z = (x - np.array(m["mean"])) / np.array(m["scale"])
        return float(sigmoid(z @ np.array(m["coef"]) + m["intercept"]))

    def decide(self, scores: dict, branches) -> tuple[float, float]:
        """(probability of manipulation, decision threshold) from the detectors in `branches`."""
        key = subset_key(branches)
        sub = self.d.get("subsets", {}).get(key)
        if sub is not None:
            return self._apply(sub, scores), float(sub["threshold"])
        return self.video_prob(scores), self.threshold

    def video_prob(self, scores: dict) -> float:
        x = logit([scores[k] for k in self.d["video_features"]])
        z = (x - np.array(self.d["video_mean"])) / np.array(self.d["video_scale"])
        return float(sigmoid(z @ np.array(self.d["video_coef"]) + self.d["video_intercept"]))

    def frame_prob(self, voice: np.ndarray, face: np.ndarray, lip: np.ndarray) -> np.ndarray:
        x = frame_matrix(voice, face, lip)
        return sigmoid(x @ np.array(self.d["frame_coef"]) + self.d["frame_intercept"])

    @property
    def threshold(self) -> float:
        return self.d["video_threshold"]
