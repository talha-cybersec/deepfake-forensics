"""Score a whole video with the lip-sync model (shared by training/evaluation and the app)."""
from __future__ import annotations

import numpy as np
import torch

from dff.lipsync.model import FPS, SR

SPF = SR // FPS  # audio samples per video frame (640)


def audio_window(wav: np.ndarray, start_frame: int, n: int) -> np.ndarray:
    a0, length = start_frame * SPF, n * SPF
    seg = wav[max(a0, 0): max(a0, 0) + length]
    if a0 < 0:
        seg = np.concatenate([np.zeros(-a0, np.float32), seg])[:length]
    if len(seg) < length:
        seg = np.pad(seg, (0, length - len(seg)))
    return seg.astype(np.float32)


@torch.no_grad()
def score_video(model, mouths: np.ndarray, wav: np.ndarray, device, win: int = 50, hop: int = 25,
                max_batch: int = 32) -> dict:
    """Overlapping 2 s windows; per-frame probabilities and sync similarity averaged over overlaps."""
    n = len(mouths)
    if n < win:
        mouths, starts = mouths[np.minimum(np.arange(win), n - 1)], [0]
    else:
        starts = list(range(0, n - win + 1, hop))
        if starts[-1] + win < n:
            starts.append(n - win)
    cs, fs, ss = [], [], []
    for b in range(0, len(starts), max_batch):
        part = starts[b:b + max_batch]
        M = torch.from_numpy(np.stack([mouths[s:s + win] for s in part])).to(device)
        A = torch.from_numpy(np.stack([audio_window(wav, s, win) for s in part])).to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16,
                            enabled=torch.device(device).type == "cuda"):
            c, f, sim = model(M, A)
        cs.append(torch.sigmoid(c.float()).cpu().numpy()); fs.append(torch.sigmoid(f.float()).cpu().numpy())
        ss.append(sim.float().cpu().numpy())
    c, f, sim = np.concatenate(cs), np.concatenate(fs), np.concatenate(ss)
    L = max(n, win)
    acc, accs, cnt = np.zeros(L), np.zeros(L), np.zeros(L)
    for k, s in enumerate(starts):
        acc[s:s + win] += f[k]; accs[s:s + win] += sim[k]; cnt[s:s + win] += 1
    cnt = np.maximum(cnt, 1)
    return {"clip_max": float(c.max()), "clip_mean": float(c.mean()), "windows": list(zip(starts, np.ravel(c).tolist())),
            "frame_prob": (acc / cnt)[:n].astype(np.float32), "sync": (accs / cnt)[:n].astype(np.float32)}
