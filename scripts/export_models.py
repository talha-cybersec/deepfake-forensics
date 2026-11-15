"""Pack the trained models into one folder for the app (half-precision weights, no optimizer state).

    python scripts/export_models.py --voice .../voice/best.pt --face .../face/best.pt \
        --face-temporal .../face/temporal/temporal_head.pt --lipsync .../lipsync/best.pt \
        --fusion .../fusion/fusion_model.json --out /kaggle/working/models
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff.video.faces import ensure_yunet  # noqa: E402


def half(sd: dict) -> dict:
    return {k: (v.half() if torch.is_floating_point(v) else v) for k, v in sd.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True); ap.add_argument("--face", required=True)
    ap.add_argument("--face-temporal", required=True); ap.add_argument("--lipsync", required=True)
    ap.add_argument("--fusion", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)

    v = load(a.voice)
    from dff.audio.model import SSLSpoofDetector
    if v["args"].get("tiny"):
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                             conv_dim=(32,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
        head_dim = 32
    else:
        from transformers import Wav2Vec2Config
        # same settings as training (masking is only active in training mode, but the masking
        # parameter must exist so the trained weights load exactly)
        cfg = Wav2Vec2Config.from_pretrained(v["args"]["ssl"], layerdrop=0.0, mask_time_prob=0.05)
        head_dim = 256
    torch.save({"model": half(v["model"]), "ssl": v["args"]["ssl"], "ssl_config": cfg.to_dict(),
                "head_dim": head_dim, "val": v.get("val")}, out / "voice.pt")

    f = load(a.face)
    torch.save({"model": half(f["model"]), "args": {k: f["args"][k] for k in ("backbone", "size")},
                "val": f.get("val")}, out / "face.pt")
    t = load(a.face_temporal)
    torch.save({"head": half(t["head"]), "in_dim": t["in_dim"]}, out / "face_temporal.pt")
    l = load(a.lipsync)
    torch.save({"model": half(l["model"]), "val": l.get("val")}, out / "lipsync.pt")
    shutil.copy(a.fusion, out / "fusion_model.json")
    ensure_yunet(out / "yunet.onnx")
    for p in sorted(out.iterdir()):
        print(f"{p.stat().st_size / 1e6:8.1f} MB  {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
