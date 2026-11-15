"""Lip-sync branch: do the lip movements match the speech, frame by frame?

Visual stream : grayscale mouth crops (25 fps) -> 3D conv (motion over 5 frames) -> 2D CNN.
Audio stream  : log-mel spectrogram (100 frames/s) -> 1D CNN that downsamples to 25 fps.
Both streams are projected into a shared space; their cosine similarity per frame is an
explicit "are these in sync?" signal. A BiGRU over [visual, audio, similarity] outputs a
manipulation probability per video frame plus one for the whole window.

This catches what the face and voice models alone can miss: real lips with a cloned word
dubbed over them, or lips re-animated to new words.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

SR = 16000
FPS = 25
HOP = 160          # 10 ms -> 100 mel frames per second = 4 per video frame
N_MELS = 80


def mel_filterbank(n_fft: int = 512, n_mels: int = N_MELS, sr: int = SR, fmin: float = 0.0,
                   fmax: float | None = None) -> torch.Tensor:
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return torch.from_numpy(fb)


def conv_bn(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class LipSyncNet(nn.Module):
    def __init__(self, d: int = 256, mouth: int = 64):
        super().__init__()
        self.v3d = nn.Sequential(nn.Conv3d(1, 32, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
                                 nn.BatchNorm3d(32), nn.ReLU(inplace=True),
                                 nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.v2d = nn.Sequential(conv_bn(32, 64, 2), conv_bn(64, 128, 2), conv_bn(128, d, 2),
                                 nn.AdaptiveAvgPool2d(1))
        self.register_buffer("window", torch.hann_window(400), persistent=False)
        self.register_buffer("melfb", mel_filterbank(), persistent=False)
        self.a = nn.Sequential(nn.Conv1d(N_MELS, 128, 5, 1, 2, bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                               nn.Conv1d(128, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True),
                               nn.Conv1d(d, d, 5, 2, 2, bias=False), nn.BatchNorm1d(d), nn.ReLU(inplace=True))
        self.pv, self.pa = nn.Linear(d, 128), nn.Linear(d, 128)
        self.gru = nn.GRU(2 * d + 1, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.frame_head = nn.Linear(d, 1)
        self.clip_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(d, 1))

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wav.float(), 512, HOP, 400, self.window, center=True, return_complex=True).abs() ** 2
        return torch.log(self.melfb @ spec + 1e-6)                     # (B, n_mels, frames)

    def forward(self, mouths: torch.Tensor, wav: torch.Tensor):
        """mouths (B, T, H, W) uint8 at 25 fps; wav (B, samples) 16 kHz covering the same T frames.
        Returns clip logits (B,), frame logits (B,T), sync similarity (B,T)."""
        B, T = mouths.shape[:2]
        v = (mouths.float() / 255.0 - 0.45) / 0.25
        v = self.v3d(v.unsqueeze(1))                                   # (B, C, T, h, w)
        C, h, w = v.shape[1], v.shape[3], v.shape[4]
        v = v.transpose(1, 2).reshape(B * T, C, h, w)
        v = self.v2d(v).reshape(B, T, -1)                               # (B, T, d)

        m = self.log_mel(wav)
        m = (m - m.mean(-1, keepdim=True)) / (m.std(-1, keepdim=True) + 1e-5)
        a = self.a(m)                                                   # (B, d, ~T)
        a = Fn.interpolate(a, size=T, mode="linear", align_corners=False).transpose(1, 2)

        sim = Fn.cosine_similarity(self.pv(v), self.pa(a), dim=-1)      # (B, T): lip-speech agreement
        x, _ = self.gru(torch.cat([v, a, sim.unsqueeze(-1)], -1))
        frame_logits = self.frame_head(x).squeeze(-1)
        clip_logits = self.clip_head(torch.cat([x.mean(1), x.max(1).values], -1)).squeeze(-1)
        return clip_logits, frame_logits, sim
