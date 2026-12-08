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


def ffmpeg_exe() -> str:
    """System ffmpeg if installed, otherwise the copy bundled with the imageio-ffmpeg package."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg not found: run  pip install imageio-ffmpeg  (or Windows: winget install Gyan.FFmpeg)")


def decode_with_ffmpeg(path: str | Path, sr: int = SR) -> np.ndarray:
    """Decode any audio/video file to mono float32 at `sr` using ffmpeg."""
    cmd = [ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-i", str(path),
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


def speech_activity(x: np.ndarray, sr: int = SR) -> dict:
    """Rough voice-activity check: how much of the clip contains speech-like sound.

    A 25 ms frame counts as speech when its 300-3400 Hz (speech band) energy is at least
    12 dB above the clip's noise floor, the speech band holds most of the frame's energy
    (wind and engine rumble sit below 300 Hz) and it is not near-silence.
    """
    win, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < win:
        return {"speech_fraction": 0.0, "speech_seconds": 0.0}
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(win)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1 / sr)
    band = spec[:, (f >= 300) & (f <= 3400)].sum(1)
    total = spec.sum(1) + 1e-12
    floor = np.percentile(band, 10) + 1e-12
    level_db = 10 * np.log10(band / win + 1e-12)
    speech = (band > floor * 10 ** 1.2) & (band / total > 0.45) & (level_db > -70)
    return {"speech_fraction": float(speech.mean()), "speech_seconds": float(speech.sum() * hop / sr)}
