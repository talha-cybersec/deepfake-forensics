"""Reading audio the same way for every dataset: mono, 16 kHz, float32 in [-1, 1].

16 kHz is what the speech models we use (wav2vec 2.0 / XLS-R) were trained on.
WAV/FLAC are read directly; video files (mp4) go through ffmpeg.
"""
from __future__ import annotations

import shutil
import subprocess
from math import gcd
from pathlib import Path

import numpy as np

SR = 16000


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    from scipy.signal import resample_poly
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def decode_with_ffmpeg(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decode any audio/video file to mono float32 at `sr` using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found; install it (Kaggle has it, Windows: winget install Gyan.FFmpeg)")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        msg = res.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"ffmpeg: {msg[-1] if msg else 'failed'}")
    return np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        import soundfile as sf
        x, sr_in = sf.read(str(path), dtype="float32", always_2d=True)
        return _resample(x.mean(1), sr_in, sr)
    return decode_with_ffmpeg(path, sr)
