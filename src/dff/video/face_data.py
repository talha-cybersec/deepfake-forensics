"""Face-crop data for training: an index of every stored crop, and a PyTorch dataset.

Each Step-5 .npz holds 16 crops of one video plus a per-crop label (1 = this frame's face
was manipulated). Training samples single crops; the temporal stage uses all 16 per video.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dff.video.face_model import IMAGENET_MEAN, IMAGENET_STD


def build_index(faces_split_dir: str | Path, lavdf_csv: str | Path | None = None,
                cache: str | Path | None = None) -> pd.DataFrame:
    """One row per stored crop: npz, crop number, frame label, video-level face label."""
    if cache and Path(cache).exists():
        return pd.read_csv(cache)
    rows = []
    for f in sorted(Path(faces_split_dir).glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        lab, idx, fps = z["frame_label"], z["frame_idx"], float(z["fps"])
        for i in range(len(lab)):
            rows.append((str(f), f.stem, i, int(lab[i]), float(idx[i]) / fps))
    df = pd.DataFrame(rows, columns=["npz", "sample_id", "crop", "label", "t"])
    if lavdf_csv:
        cols = pd.read_csv(lavdf_csv, nrows=0).columns
        use = ["sample_id", "video_fake", "label"] + (["fake_periods"] if "fake_periods" in cols else [])
        m = pd.read_csv(lavdf_csv, usecols=use).rename(columns={"label": "clip_label"})
        df = df.merge(m, on="sample_id", how="left")
        # Without fake segments (e.g. MAVOS-DD) every crop takes the video's FACE label, so a
        # voice-only fake (real face) is a real example for the face model.
        if "fake_periods" in df:
            whole = (df["fake_periods"].fillna("[]") == "[]") & (df["video_fake"] >= 0)
            df.loc[whole, "label"] = df.loc[whole, "video_fake"].astype(int)
            df = df.drop(columns=["fake_periods"])
    if cache:
        df.to_csv(cache, index=False)
    return df


def load_crop(npz_path: str, i: int) -> np.ndarray:
    z = np.load(npz_path)
    off = z["crops_offsets"]
    return cv2.imdecode(z["crops_jpg"][off[i]:off[i + 1]], cv2.IMREAD_COLOR)


def to_tensor(img_bgr: np.ndarray, size: int) -> torch.Tensor:
    if img_bgr.shape[0] != size:
        img_bgr = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    x = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float()


def sample_rng(seed: int, i: int) -> np.random.Generator:
    """A fresh random stream per sample. torch.initial_seed() differs per DataLoader worker
    and per epoch, so every worker and every epoch draws different augmentations."""
    return np.random.default_rng([seed, i, torch.initial_seed() % 2**32])


class Augment:
    """Robustness augmentations: real videos get re-compressed, blurred and resized when shared
    online, so the model must not rely on pristine pixels."""

    def __call__(self, img: np.ndarray, r: np.random.Generator) -> np.ndarray:
        h = img.shape[0]
        if r.random() < 0.5:
            img = img[:, ::-1]
        if r.random() < 0.5:                                    # random zoom / shift
            s = r.uniform(0.85, 1.0); c = int(h * s)
            y0, x0 = r.integers(0, h - c + 1, 2)
            img = cv2.resize(img[y0:y0 + c, x0:x0 + c], (h, h))
        if r.random() < 0.3:                                    # brightness / contrast
            img = np.clip(img.astype(np.float32) * r.uniform(0.8, 1.2) + r.uniform(-20, 20), 0, 255).astype(np.uint8)
        if r.random() < 0.2:                                    # blur
            img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.5, 1.5))
        if r.random() < 0.2:                                    # low resolution
            s = int(h * r.uniform(0.4, 0.8))
            img = cv2.resize(cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA), (h, h))
        if r.random() < 0.5:                                    # JPEG re-compression
            ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(35, 96))])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(img)


class FaceFrames(Dataset):
    def __init__(self, index: pd.DataFrame, size: int = 224, augment: bool = False, seed: int = 0):
        self.t = index.reset_index(drop=True)
        self.size = size
        self.seed = seed
        self.aug = Augment() if augment else None

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i: int):
        r = self.t.iloc[i]
        img = load_crop(r["npz"], int(r["crop"]))
        if self.aug is not None:
            img = self.aug(img, sample_rng(self.seed, i))
        return to_tensor(img, self.size), torch.tensor(float(r["label"]))
