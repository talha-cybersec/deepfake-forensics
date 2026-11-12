"""Face detection, tracking and cropping for the video branch.

What happens to one video
-------------------------
1. Read the frames (OpenCV).
2. Run the YuNet face detector on every `detect_every`-th frame (on a downscaled copy,
   so full-HD DFDC frames stay fast). YuNet also returns 5 landmarks:
   right eye, left eye, nose tip, right mouth corner, left mouth corner.
3. Track ONE face through the clip: at each step keep the detection that overlaps the
   previous box most (IoU). Without this the crop can jump to a different person.
4. Fill frames that had no detection by linear interpolation, then smooth the boxes over
   time. A jittering crop creates flicker, and flicker is exactly what a deepfake detector
   learns to look for, so we must not add it ourselves.
5. Cut square, slightly enlarged crops (forehead to chin plus a margin, because face-swap
   blending artefacts sit at the face boundary).
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import cv2
import numpy as np

YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def ensure_yunet(path: str | Path) -> Path:
    """Download the YuNet model (230 KB) once and verify it is the real file."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != YUNET_SHA256:
        path.unlink()
        raise RuntimeError("YuNet download is corrupted (hash mismatch); run again.")
    return path


class FaceDetector:
    """YuNet wrapper. Returns an (N, 15) array per frame in original-frame pixels:
    x, y, w, h, 5 landmarks as (x, y) pairs, score."""

    def __init__(self, model_path: str | Path, score_threshold: float = 0.6, max_side: int = 640):
        self.max_side = max_side
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320),
                                             score_threshold, 0.3, 50)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        img = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        self.det.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self.det.detect(img)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.astype(np.float32)
        faces[:, :14] /= s
        return faces


def iter_frames(path: str | Path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def video_fps(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 1 else 25.0


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-6)


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average along axis 0 (edges padded by repetition)."""
    if window <= 1 or len(x) < 3:
        return x
    window = min(window, len(x) - (1 - len(x) % 2))
    pad = window // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    kernel = np.ones(window) / window
    return np.stack([np.convolve(xp[:, c], kernel, mode="valid") for c in range(x.shape[1])], 1)


def track_main_face(dets: dict[int, np.ndarray], n_frames: int, fps: float,
                    min_iou: float = 0.2, smooth_window: int = 5):
    """Follow one face through the clip.

    dets: frame index -> (N, 15) detections (only for frames the detector ran on).
    Returns (boxes (n,4) xyxy, landmarks (n,5,2), detected (n,) bool) or None if no face.
    """
    boxes = np.full((n_frames, 4), np.nan, np.float32)
    lms = np.full((n_frames, 5, 2), np.nan, np.float32)
    prev, last_hit = None, -10**9
    reinit_after = max(1, int(fps))  # if the face is lost for ~1 s, pick the main face again
    for i in sorted(dets):
        d = dets[i]
        if i >= n_frames or len(d) == 0:
            continue
        xyxy = np.c_[d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]]
        if prev is None or i - last_hit > reinit_after:
            k = int(np.argmax(d[:, 2] * d[:, 3] * d[:, 14]))  # biggest, most confident face
        else:
            ious = _iou(prev, xyxy)
            k = int(np.argmax(ious))
            if ious[k] < min_iou:
                continue  # probably someone else; treat this frame as missed
        boxes[i], lms[i] = xyxy[k], d[k, 4:14].reshape(5, 2)
        prev, last_hit = xyxy[k], i

    detected = ~np.isnan(boxes[:, 0])
    if not detected.any():
        return None
    idx, good = np.arange(n_frames), np.where(detected)[0]
    for c in range(4):
        boxes[:, c] = np.interp(idx, good, boxes[good, c])
    flat = lms.reshape(n_frames, 10)
    for c in range(10):
        flat[:, c] = np.interp(idx, good, flat[good, c])
    lms = flat.reshape(n_frames, 5, 2)

    # smooth centre and size (not corners) so the crop glides instead of shaking
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    cxyw = _smooth(np.stack([cx, cy, size], 1), smooth_window)
    half = cxyw[:, 2:3] / 2
    boxes = np.concatenate([cxyw[:, :2] - half, cxyw[:, :2] + half], 1).astype(np.float32)
    lms = _smooth(lms.reshape(n_frames, 10), smooth_window).reshape(n_frames, 5, 2).astype(np.float32)
    return boxes, lms, detected


def crop_transform(box: np.ndarray, scale: float, size: int) -> np.ndarray:
    """2x3 affine matrix that maps the enlarged square around `box` to a size x size image."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1]) * scale
    s = size / side
    return np.float32([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]])


def square_crop(frame: np.ndarray, box: np.ndarray, scale: float = 1.3, size: int = 224):
    """Returns (crop, M). Parts outside the frame are filled black."""
    M = crop_transform(box, scale, size)
    interp = cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_LINEAR
    crop = cv2.warpAffine(frame, M, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT)
    return crop, M


def choose_frames(n_frames: int, fps: float, k: int, fake_periods: list, video_fake: int) -> np.ndarray:
    """Pick k frame indices to keep as training crops.

    For a video whose face was manipulated only in short segments (LAV-DF), half the
    picks come from inside the fake segments and half from outside. Plain even spacing
    would usually miss a 0.5 s fake segment and teach the model nothing about it.
    """
    if n_frames <= k:
        return np.arange(n_frames)
    even = lambda idx, m: idx[np.unique(np.linspace(0, len(idx) - 1, m).round().astype(int))]
    if video_fake == 1 and fake_periods:
        t = (np.arange(n_frames) + 0.5) / fps
        inside = np.zeros(n_frames, bool)
        for s, e in fake_periods:
            inside |= (t >= s) & (t < e)
        ins, outs = np.where(inside)[0], np.where(~inside)[0]
        if len(ins) and len(outs):
            k_in = min(len(ins), k // 2)
            return np.sort(np.concatenate([even(ins, k_in), even(outs, k - k_in)]))
    return even(np.arange(n_frames), k)


def frame_labels(idx: np.ndarray, fps: float, fake_periods: list, video_fake: int, label: int) -> np.ndarray:
    """Per-frame visual label for the chosen frames.

    video_fake == 1 with periods (LAV-DF): 1 only inside a fake segment.
    video_fake == 0 (LAV-DF audio-only fake or real): 0, the face is genuine.
    video_fake == -1 (DFDC): the dataset only gives a clip label, so use it.
    """
    if video_fake == -1:
        return np.full(len(idx), label, np.int8)
    if video_fake == 0 or not fake_periods:
        return np.full(len(idx), video_fake, np.int8)
    t = (idx + 0.5) / fps
    out = np.zeros(len(idx), np.int8)
    for s, e in fake_periods:
        out |= ((t >= s) & (t < e)).astype(np.int8)
    return out


def process_video(path: str | Path, detector: FaceDetector, *, n_crops: int = 16, size: int = 224,
                  scale: float = 1.3, detect_every: int = 2, jpeg_quality: int = 92,
                  fake_periods: list | None = None, video_fake: int = -1, label: int = 0) -> dict | None:
    """Detect + track + crop one video. Returns arrays ready for np.savez, or None if no face."""
    fake_periods = fake_periods or []
    fps = video_fps(path)

    # pass 1: detection (streamed, so a 1080p clip never sits fully in memory)
    dets, n = {}, 0
    for n, frame in enumerate(iter_frames(path)):
        if n % detect_every == 0:
            dets[n] = detector(frame)
    n_frames = n + 1 if dets else 0
    if n_frames == 0:
        return None
    tracked = track_main_face(dets, n_frames, fps)
    if tracked is None:
        return None
    boxes, lms, detected = tracked

    # pass 2: cut the chosen crops
    idx = choose_frames(n_frames, fps, n_crops, fake_periods, video_fake)
    want = set(idx.tolist())
    jpgs, crop_lms = {}, {}
    for i, frame in enumerate(iter_frames(path)):
        if i in want:
            crop, M = square_crop(frame, boxes[i], scale, size)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            jpgs[i] = buf.reshape(-1)
            crop_lms[i] = lms[i] @ M[:, :2].T + M[:, 2]
        if i >= idx[-1]:
            break
    idx = np.array([i for i in idx if i in jpgs])
    if len(idx) == 0:
        return None
    blobs = [jpgs[i] for i in idx]
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in blobs])]).astype(np.int64)

    ran = np.zeros(n_frames, bool); ran[::detect_every] = True
    return {
        "fps": np.float32(fps), "n_frames": np.int32(n_frames),
        "boxes": boxes, "landmarks": lms, "detected": detected,
        "det_rate": np.float32(detected[ran].mean()),
        "frame_idx": idx.astype(np.int32),
        "frame_label": frame_labels(idx, fps, fake_periods, video_fake, label),
        "crop_landmarks": np.stack([crop_lms[i] for i in idx]).astype(np.float32),
        "crops_jpg": np.concatenate(blobs).astype(np.uint8), "crops_offsets": offsets,
    }


def load_crops(npz) -> list[np.ndarray]:
    """Decode the stored JPEG crops of one video (BGR uint8 arrays)."""
    buf, off = npz["crops_jpg"], npz["crops_offsets"]
    return [cv2.imdecode(buf[off[i]:off[i + 1]], cv2.IMREAD_COLOR) for i in range(len(off) - 1)]
