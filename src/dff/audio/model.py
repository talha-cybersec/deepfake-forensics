"""Voice-deepfake detector: a pretrained speech model (wav2vec 2.0 XLS-R) + a small head.

Why this design
---------------
* XLS-R was pre-trained on 436k hours of real speech in 128 languages. Its internal layers
  already describe pitch, timbre, breathing and phonetics in fine detail, so a cloned voice
  "does not fit" that picture. Detectors built on it generalise to unseen voice-cloning tools
  far better than ones trained from scratch, which is what the In-the-Wild test measures.
* Different layers carry different clues (low layers: acoustics; high layers: phonetics),
  so the head learns a weighted mix of ALL layers instead of using only the last one.
* Two outputs:
    frame logits, one per 20 ms -> WHERE in the clip the voice is fake (timeline / LAV-DF)
    utterance logit             -> is this clip fake overall
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

SR = 16000
CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)
HOP = int(np.prod(CONV_STRIDES))  # 320 samples = 20 ms per output frame


def n_frames(n_samples: int) -> int:
    """Number of wav2vec 2.0 output frames for an input of n_samples."""
    n = n_samples
    for k, s in zip(CONV_KERNELS, CONV_STRIDES):
        n = (n - k) // s + 1
    return max(int(n), 0)


def frame_times(n_samples: int) -> np.ndarray:
    """Centre time (s) of every output frame, relative to the start of the input."""
    return (np.arange(n_frames(n_samples)) * HOP + 200) / SR


class SSLSpoofDetector(nn.Module):
    def __init__(self, ssl_name: str = "facebook/wav2vec2-xls-r-300m", head_dim: int = 256,
                 ssl_config=None, gradient_checkpointing: bool = True):
        super().__init__()
        from transformers import Wav2Vec2Model
        if ssl_config is not None:            # used by the offline tests (tiny random model)
            self.ssl = Wav2Vec2Model(ssl_config)
        else:
            self.ssl = Wav2Vec2Model.from_pretrained(ssl_name, layerdrop=0.0, mask_time_prob=0.05)
        self.ssl.freeze_feature_encoder()     # the CNN on raw samples stays as pre-trained
        if gradient_checkpointing:
            self.ssl.gradient_checkpointing_enable()
        hidden = self.ssl.config.hidden_size
        # Count the hidden-state outputs instead of assuming num_layers + 1: the count
        # differs between model variants and transformers versions (XLS-R gives 26 on Kaggle).
        was_training = self.ssl.training
        self.ssl.eval()
        with torch.no_grad():
            n_layers = len(self.ssl(torch.zeros(1, SR), output_hidden_states=True).hidden_states)
        self.ssl.train(was_training)

        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, head_dim), nn.GELU(), nn.Dropout(0.1))
        self.temporal = nn.GRU(head_dim, head_dim // 2, batch_first=True, bidirectional=True)
        self.frame_head = nn.Linear(head_dim, 1)
        self.attention = nn.Sequential(nn.Linear(head_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.utt_head = nn.Sequential(nn.Linear(2 * head_dim, head_dim), nn.GELU(),
                                      nn.Dropout(0.2), nn.Linear(head_dim, 1))

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("ssl.")]

    def ssl_parameters(self):
        return [p for p in self.ssl.parameters() if p.requires_grad]

    def forward(self, wav: torch.Tensor):
        """wav: (B, samples) at 16 kHz. Returns (utterance logits (B,), frame logits (B, T))."""
        wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-5)
        hidden = self.ssl(wav, output_hidden_states=True).hidden_states   # tuple of (B, T, H)
        w = torch.softmax(self.layer_weights, 0)
        x = sum(w[i] * h for i, h in enumerate(hidden))
        x = self.proj(x)
        x, _ = self.temporal(x.float())
        frame_logits = self.frame_head(x).squeeze(-1)

        a = torch.softmax(self.attention(x).squeeze(-1), 1).unsqueeze(-1)  # where to listen
        mean = (a * x).sum(1)
        std = torch.sqrt(((a * (x - mean.unsqueeze(1)) ** 2).sum(1)).clamp_min(1e-6))
        utt_logits = self.utt_head(torch.cat([mean, std], -1)).squeeze(-1)
        return utt_logits, frame_logits


@torch.no_grad()
def score_clip(model: nn.Module, wav: np.ndarray, device, window_s: float = 4.0, hop_s: float = 2.0,
               max_batch: int = 16) -> dict:
    """Score a clip of any length with overlapping windows.

    Returns: window probabilities, clip score as max and mean over windows, and a per-frame
    fake probability over the whole clip (overlaps averaged) for the timeline.
    """
    win, hop = int(window_s * SR), int(hop_s * SR)
    orig_len = len(wav)
    if len(wav) < win:  # short clip: repeat it to fill one window
        wav = np.pad(wav, (0, win - len(wav)), mode="wrap")
    starts = list(range(0, max(len(wav) - win, 0) + 1, hop))
    if starts[-1] + win < len(wav):
        starts.append(len(wav) - win)
    chunks = np.stack([wav[s:s + win] for s in starts]).astype(np.float32)

    utt, frames = [], []
    for i in range(0, len(chunks), max_batch):
        x = torch.from_numpy(chunks[i:i + max_batch]).to(device)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.float16,
                            enabled=torch.device(device).type == "cuda"):
            u, f = model(x)
        utt.append(torch.sigmoid(u.float()).cpu().numpy())
        frames.append(torch.sigmoid(f.float()).cpu().numpy())
    utt, frames = np.concatenate(utt), np.concatenate(frames)

    n_total = n_frames(len(wav)) + 1
    acc, cnt = np.zeros(n_total), np.zeros(n_total)
    for s, fp in zip(starts, frames):
        o = s // HOP
        acc[o:o + len(fp)] += fp[: n_total - o]
        cnt[o:o + len(fp)] += 1
    frame_prob = (acc / np.maximum(cnt, 1))[: n_frames(orig_len)]
    return {"window_prob": utt, "score_max": float(utt.max()), "score_mean": float(utt.mean()),
            "frame_prob": frame_prob.astype(np.float32), "frame_hz": SR / HOP}
