"""Audio training/evaluation data: one table for all voice datasets, plus PyTorch datasets.

Labels for the VOICE model
--------------------------
* ASVspoof 2019 LA, In-the-Wild: a spoof clip is synthetic from start to end -> every frame fake.
* LAV-DF: the voice is fake only if audio_fake == 1, and then only inside fake_periods.
  A LAV-DF video whose FACE was changed but whose voice was not is a REAL example here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dff.audio.io import SR, load_audio
from dff.audio.model import frame_times
from dff.data import manifests as M

TABLE_COLUMNS = ["dataset", "sample_id", "file", "split", "label", "fake_periods", "group", "source_attack"]


def build_table(lavdf_csv: str | Path | None = None, lavdf_audio: str | Path | None = None,
                asvspoof_root: str | Path | None = None, itw_root: str | Path | None = None) -> pd.DataFrame:
    parts = []
    if lavdf_csv and lavdf_audio:
        df = pd.read_csv(lavdf_csv)
        audio = Path(lavdf_audio)
        df["file"] = [str(audio / s / f"{i}.flac") for s, i in zip(df["split"], df["sample_id"])]
        df = df[[Path(f).exists() for f in df["file"]]].copy()
        df["label"] = (df["audio_fake"] == 1).astype(int)
        df["fake_periods"] = np.where(df["label"] == 1, df["fake_periods"], "[]")
        parts.append(df)
    if asvspoof_root:
        df = M.parse_asvspoof19la(Path(asvspoof_root))
        df["file"] = [str(Path(asvspoof_root) / p) for p in df["path"]]
        parts.append(df)
    if itw_root:
        df = M.parse_itw(Path(itw_root))
        df["file"] = [str(Path(itw_root) / p) for p in df["path"]]
        parts.append(df)
    if not parts:
        raise ValueError("no audio dataset given")
    table = pd.concat([p.reindex(columns=TABLE_COLUMNS) for p in parts], ignore_index=True)
    table["fake_periods"] = table["fake_periods"].fillna("[]")
    table["source_attack"] = table["source_attack"].fillna("")
    return table


def frame_labels(label: int, periods: list, positions: np.ndarray) -> np.ndarray:
    """Fake/real for each model frame. positions = source time (s) of each frame centre."""
    if label == 0:
        return np.zeros(len(positions), np.float32)
    if not periods:                     # fully synthetic clip
        return np.ones(len(positions), np.float32)
    out = np.zeros(len(positions), np.float32)
    for s, e in periods:
        out[(positions >= s) & (positions < e)] = 1
    return out


class TrainAudio(Dataset):
    """Random fixed-length crops with augmentation.

    For LAV-DF fakes the crop is placed over a fake segment 80% of the time; a random crop
    of a 9 s clip with a 0.5 s fake word would often contain no fake speech at all.
    """

    def __init__(self, table: pd.DataFrame, crop_s: float = 4.0, augment: bool = True, seed: int = 0):
        self.t = table.reset_index(drop=True)
        self.crop = int(crop_s * SR)
        self.augment = augment
        self.periods = [json.loads(p) for p in self.t["fake_periods"]]
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.t)

    def _augment(self, x: np.ndarray) -> np.ndarray:
        r = self.rng
        x = x * 10 ** (r.uniform(-6, 6) / 20)                        # louder / quieter
        if r.random() < 0.3:                                           # background hiss
            snr = r.uniform(10, 40)
            p = np.mean(x ** 2) + 1e-9
            x = x + r.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(x)).astype(np.float32)
        if r.random() < 0.2:                                           # band-limited, phone-like
            from scipy.signal import butter, sosfilt
            sos = butter(6, r.uniform(3000, 7000), "low", fs=SR, output="sos")
            x = sosfilt(sos, x).astype(np.float32)
        return np.clip(x, -1, 1).astype(np.float32)

    def __getitem__(self, i: int):
        # fresh random stream per sample: differs per DataLoader worker and per epoch
        self.rng = np.random.default_rng([self.seed, i, torch.initial_seed() % 2**32])
        row = self.t.iloc[i]
        x = load_audio(row["file"])
        n, periods, label = len(x), self.periods[i], int(row["label"])
        if n == 0:
            x, n = np.zeros(SR, np.float32), SR

        if n >= self.crop:
            if label == 1 and periods and self.rng.random() < 0.8:
                s, e = periods[self.rng.integers(len(periods))]
                mid = int((s + e) / 2 * SR)
                lo, hi = max(0, mid - self.crop + SR // 4), min(n - self.crop, mid - SR // 4)
                start = int(self.rng.integers(lo, hi + 1)) if hi >= lo else int(np.clip(mid - self.crop // 2, 0, n - self.crop))
            else:
                start = int(self.rng.integers(0, n - self.crop + 1))
            pos = np.arange(start, start + self.crop)
        else:                                  # short clip: repeat it (labels repeat with it)
            start = int(self.rng.integers(0, n))
            pos = (start + np.arange(self.crop)) % n
        wav = x[pos]
        centres = np.minimum((frame_times(self.crop) * SR).astype(int), self.crop - 1)
        flab = frame_labels(label, periods, pos[centres] / SR)
        if self.augment:
            wav = self._augment(wav)
        return torch.from_numpy(wav), torch.tensor(float(label)), torch.from_numpy(flab)


def balanced_weights(table: pd.DataFrame) -> np.ndarray:
    """Sampling weights so each (dataset, real/fake) cell is drawn equally often.

    Without this ASVspoof (90% fake) would dominate and the model would learn
    "ASVspoof-sounding = fake" instead of what makes a voice synthetic.
    """
    key = table["dataset"] + ":" + table["label"].astype(str)
    return (1.0 / key.map(key.value_counts())).to_numpy()
