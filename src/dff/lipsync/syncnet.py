"""Lip-reading sync model (SyncNet-style): do these lips produce this sound, right now?

Why a second lip-sync model
---------------------------
The first lip-sync network (model.py) was trained on LAV-DF fake/real labels. It reached a very
high AUC, but a check showed it gives the same answer for real mouths, black images, noise or
another person's mouth: it had learned to spot edits in the SOUND (shortcut learning) and never
looked at the lips. It therefore could not say who is speaking, and it can raise false alarms
on real videos with unusual sound.

This model cannot take that shortcut. It is trained on REAL videos only: the task is to find
which time offset of the sound (-0.6 s ... +0.6 s) belongs to the lips. Every candidate is the
same real sound, only shifted, so the sound alone carries no answer: the model must read lips.

Outputs, per video frame (25 fps):
  conf   sync confidence  = similarity at the true offset minus the typical similarity at
         other offsets (SyncNet's confidence). High: this face is saying these words.
         Near 0: this face is silent / the voice belongs to someone else / lips do not match.
  offset best audio offset in frames (0 = in sync).
  motion how much the lip features change (is the mouth moving at all?).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from dff.lipsync.model import FPS, HOP, N_MELS, SR, conv_bn, mel_filterbank

SPF = SR // FPS          # audio samples per video frame (640)
MAX_SHIFT = 15           # +-15 frames = +-0.6 s


class SyncNet(nn.Module):
    def __init__(self, d: int = 256, emb: int = 128):
        super().__init__()
        self.v3d = nn.Sequential(nn.Conv3d(1, 32, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
                                 nn.BatchNorm3d(32), nn.ReLU(inplace=True),
                                 nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.v2d = nn.Sequential(conv_bn(32, 64, 2), conv_bn(64, 128, 2), conv_bn(128, d, 2),
                                 nn.AdaptiveAvgPool2d(1))
        self.vt = nn.Sequential(nn.Conv1d(d, d, 5, 1, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
                                nn.Conv1d(d, emb, 1))
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.register_buffer("melfb", mel_filterbank(), persistent=False)
        self.a = nn.Sequential(nn.Conv1d(N_MELS, 128, 5, 1, 2, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                               nn.Conv1d(128, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
                               nn.Conv1d(d, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
                               nn.Conv1d(d, d, 5, 1, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
                               nn.Conv1d(d, emb, 1))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def visual(self, mouths: torch.Tensor) -> torch.Tensor:
        """(B, T, 64, 64) uint8 -> (B, T, emb), unit length."""
        B, T = mouths.shape[:2]
        v = (mouths.float() / 255.0 - 0.45) / 0.25
        v = self.v3d(v.unsqueeze(1))
        C, h, w = v.shape[1], v.shape[3], v.shape[4]
        v = self.v2d(v.transpose(1, 2).reshape(B * T, C, h, w)).reshape(B, T, -1)
        v = self.vt(v.transpose(1, 2)).transpose(1, 2)
        return Fn.normalize(v, dim=-1)

    def audio(self, wav: torch.Tensor, n_frames: int) -> torch.Tensor:
        """(B, samples) 16 kHz -> (B, n_frames, emb) at 25 fps, unit length."""
        spec = torch.stft(wav.float(), 512, HOP, 400, self.window, center=True, return_complex=True).abs() ** 2
        m = torch.log(self.melfb @ spec + 1e-6)
        m = (m - m.mean(-1, keepdim=True)) / (m.std(-1, keepdim=True) + 1e-5)
        a = self.a(m)
        a = Fn.interpolate(a, size=n_frames, mode="linear", align_corners=False).transpose(1, 2)
        return Fn.normalize(a, dim=-1)


def offset_sims(v: torch.Tensor, a_long: torch.Tensor, shift: int = MAX_SHIFT) -> torch.Tensor:
    """v (B, W, e) lips; a_long (B, W + 2*shift, e) sound starting `shift` frames earlier.
    Returns (B, 2*shift+1) mean cosine similarity per offset (index `shift` = in sync)."""
    W = v.shape[1]
    return torch.stack([(v * a_long[:, s:s + W]).sum(-1).mean(1) for s in range(2 * shift + 1)], 1)


def audio_span(wav: np.ndarray, start_frame: int, n: int) -> np.ndarray:
    """Sound for video frames [start_frame, start_frame + n), zero-padded outside the clip."""
    a0, length = start_frame * SPF, n * SPF
    seg = wav[max(a0, 0): max(a0 + length, 0)]
    if a0 < 0:
        seg = np.concatenate([np.zeros(min(-a0, length), np.float32), seg])
    seg = seg[:length]
    if len(seg) < length:
        seg = np.pad(seg, (0, length - len(seg)))
    return seg.astype(np.float32)


@torch.no_grad()
def sync_features(model: SyncNet, mouths: np.ndarray, wav: np.ndarray, device, chunk: int = 250, start_frame: int = 0):
    """Lip features for every frame (chunked, with context) and sound features for every frame
    plus MAX_SHIFT frames of margin on both sides."""
    T, ctx = len(mouths), 4
    vs = []
    for s in range(0, T, chunk):
        a, b = max(0, s - ctx), min(T, s + chunk + ctx)
        m = torch.from_numpy(np.ascontiguousarray(mouths[a:b]))[None].to(device)
        vs.append(model.visual(m)[0, s - a: s - a + min(chunk, T - s)].float().cpu())
    v = torch.cat(vs)
    S = MAX_SHIFT
    wa = torch.from_numpy(audio_span(wav, start_frame - S, T + 2 * S))[None].to(device)
    a = model.audio(wa, T + 2 * S)[0].float().cpu()
    return v, a


@torch.no_grad()
def score_sync(model: SyncNet, mouths: np.ndarray, wav: np.ndarray, device, win: int = 25, hop: int = 5,
               start_frame: int = 0) -> dict:
    """Per-frame sync confidence, best offset and lip motion for one face.
    mouths cover video frames [start_frame, start_frame + len(mouths)) of the clip whose sound is wav."""
    model.eval()
    T, S = len(mouths), MAX_SHIFT
    v, a = sync_features(model, mouths, wav, device, start_frame=start_frame)
    starts = list(range(0, max(1, T - win + 1), hop))
    if starts[-1] + win < T:
        starts.append(max(0, T - win))
    conf_acc, off_acc, cnt = np.zeros(T), np.zeros(T), np.zeros(T)
    for st in starts:
        w = min(win, T - st)
        vv = v[st:st + w][None]
        aa = a[st:st + w + 2 * S][None]
        sims = offset_sims(vv, aa, S)[0].numpy()
        c = float(sims[S] - np.median(sims))
        conf_acc[st:st + w] += c
        off_acc[st:st + w] += int(np.argmax(sims)) - S
        cnt[st:st + w] += 1
    cnt = np.maximum(cnt, 1)
    dv = torch.cat([torch.zeros(1), (v[1:] - v[:-1]).norm(dim=-1)]).numpy()
    k = FPS
    motion = np.convolve(np.pad(dv, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return {"conf": (conf_acc / cnt).astype(np.float32), "offset": (off_acc / cnt).astype(np.float32),
            "motion": motion.astype(np.float32)}


def conf_to_prob(conf: np.ndarray, calib: dict) -> np.ndarray:
    """Sync confidence -> probability that the lips do NOT match the sound (fitted on validation
    windows: real in sync = 0, same video with the sound shifted = 1)."""
    return (1.0 / (1.0 + np.exp(-(calib["a"] * np.asarray(conf) + calib["b"])))).astype(np.float32)


def clip_scores(frame_prob: np.ndarray, speech: np.ndarray, win: int = 25, hop: int = 12) -> dict:
    """Video-level lip-sync features from the per-frame probability, using only 1 s windows that
    are mostly speech (silence says nothing about lip-sync)."""
    T = len(frame_prob)
    vals = []
    for st in range(0, max(1, T - win + 1), hop):
        sl = slice(st, min(T, st + win))
        if speech[sl].mean() >= 0.5 and np.isfinite(frame_prob[sl]).any():
            vals.append(float(np.nanmean(frame_prob[sl])))
    if not vals:
        return {"clip_max": 0.5, "clip_mean": 0.5, "n_windows": 0}
    return {"clip_max": float(np.max(vals)), "clip_mean": float(np.mean(vals)), "n_windows": len(vals)}


def load_syncnet(path, device) -> tuple[SyncNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SyncNet(**ck.get("arch", {}))
    m.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    return m.to(device).eval(), ck
