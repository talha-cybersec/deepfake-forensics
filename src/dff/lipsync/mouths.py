"""Cut a grayscale mouth crop for every video frame, using the face track saved in Step 5.

The crop is centred between the two mouth corners (YuNet landmarks 4 and 5) and sized from
the face box, so it covers lips, teeth and chin at the same scale in every video.
"""
from __future__ import annotations

import cv2
import numpy as np


def mouth_transform(box: np.ndarray, lms: np.ndarray, size: int) -> np.ndarray:
    cx, cy = (lms[3] + lms[4]) / 2
    face = max(box[2] - box[0], box[3] - box[1])
    side = max(0.55 * face, 2.2 * np.linalg.norm(lms[3] - lms[4]), 8.0)
    s = size / side
    return np.float32([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]])


def mouth_crops(video_path: str, boxes: np.ndarray, landmarks: np.ndarray, size: int = 64) -> np.ndarray:
    """Returns uint8 (T, size, size). T = frames actually decoded (<= len(boxes))."""
    cap = cv2.VideoCapture(str(video_path))
    out = []
    try:
        i = 0
        while i < len(boxes):
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            M = mouth_transform(boxes[i], landmarks[i], size)
            out.append(cv2.warpAffine(gray, M, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
            i += 1
    finally:
        cap.release()
    return np.stack(out) if out else np.zeros((0, size, size), np.uint8)
