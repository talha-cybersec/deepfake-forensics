"""Face branch models.

FrameDetector  : looks at ONE face crop and says how likely it is manipulated.
                 Backbone: EfficientNet-B4 (Noisy-Student weights), the backbone used by the
                 winning DFDC solution; strong on the fine texture/blending artefacts of fakes.
TemporalHead   : looks at the SEQUENCE of frame embeddings of a video. Manipulations flicker,
                 drift or appear only in some frames; a model over time catches what a single
                 frame cannot, and also outputs a per-frame score for the timeline.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FrameDetector(nn.Module):
    def __init__(self, backbone: str = "tf_efficientnet_b4.ns_jft_in1k", pretrained: bool = True,
                 drop: float = 0.3):
        super().__init__()
        import timm
        self.backbone_name = backbone
        self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_rate=drop)
        self.dim = self.net.num_features
        self.head = nn.Linear(self.dim, 1)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        emb = self.net(x)
        logit = self.head(emb).squeeze(-1)
        return (logit, emb) if return_embedding else logit


def time_encoding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal encoding of timestamps in seconds: (B, T) -> (B, T, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    ang = t.unsqueeze(-1) * freqs * 2 * math.pi
    return torch.cat([ang.sin(), ang.cos()], -1)


class TemporalHead(nn.Module):
    def __init__(self, in_dim: int, d: int = 256, layers: int = 2, heads: int = 4, drop: float = 0.1):
        super().__init__()
        self.d = d
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(drop), nn.Linear(in_dim, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.video_head = nn.Linear(d, 1)
        self.frame_head = nn.Linear(d, 1)

    def forward(self, emb: torch.Tensor, t: torch.Tensor, pad_mask: torch.Tensor | None = None):
        """emb (B,T,D) frame embeddings, t (B,T) seconds, pad_mask (B,T) True = padding.
        Returns video logits (B,) and frame logits (B,T)."""
        x = self.inp(emb) + time_encoding(t, self.d)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        if pad_mask is not None:
            pad_mask = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool, device=x.device), pad_mask], 1)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.video_head(x[:, 0]).squeeze(-1), self.frame_head(x[:, 1:]).squeeze(-1)
