"""Step 6.3: test the voice detector on the held-out test sets.

Writes, in --out:
  scores_<dataset>.csv     one row per clip: label, score_max, score_mean
  frames_lavdf.npz         per-20 ms fake probability for every LAV-DF test clip (for the timeline/fusion)
  results.json             EER / AUC per dataset, both clip-score rules, and LAV-DF frame-level AUC

    python scripts/eval_audio.py --ckpt /kaggle/working/voice/best.pt --table /kaggle/working/voice/audio_table.csv \
        --out /kaggle/working/voice/test --sets itw,lavdf,asvspoof19la
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402
from dff.audio.data import frame_labels  # noqa: E402
from dff.audio.io import load_audio  # noqa: E402
from dff.audio.model import SSLSpoofDetector, frame_times, score_clip  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--table", required=True, help="audio_table.csv written by train_audio.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="itw,lavdf,asvspoof19la")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="clips per dataset (0 = all)")
    ap.add_argument("--max-s", type=float, default=30.0)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    if targs.get("tiny"):
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                             conv_dim=(32,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
        model = SSLSpoofDetector(ssl_config=cfg, head_dim=32, gradient_checkpointing=False)
    else:
        model = SSLSpoofDetector(targs["ssl"], gradient_checkpointing=False)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    print(f"loaded {a.ckpt} (epoch {ck['epoch']}, trained on {targs['train_sets']})")

    table = pd.read_csv(a.table)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results = {"checkpoint": a.ckpt, "train_sets": targs["train_sets"]}
    from tqdm import tqdm

    for name in a.sets.split(","):
        g = table[(table["dataset"] == name) & (table["split"] == a.split)]
        if a.limit:
            g = pd.concat([x.sample(min(len(x), a.limit // 2), random_state=0) for _, x in g.groupby("label")])
        if g.empty:
            print(f"{name}: no {a.split} clips, skipped"); continue
        rows, frame_store, f_lab, f_prob = [], {}, [], []
        for r in tqdm(g.itertuples(index=False), total=len(g), desc=name, mininterval=30):
            x = load_audio(r.file)[: int(a.max_s * 16000)]
            res = score_clip(model, x, device)
            rows.append({"sample_id": r.sample_id, "label": r.label, "score_max": res["score_max"],
                         "score_mean": res["score_mean"], "source_attack": r.source_attack})
            if name == "lavdf":
                fp = res["frame_prob"]
                frame_store[r.sample_id] = fp.astype(np.float16)
                fl = frame_labels(int(r.label), json.loads(r.fake_periods), frame_times(len(x))[: len(fp)])
                f_lab.append(fl[: len(fp)]); f_prob.append(fp[: len(fl)])
        s = pd.DataFrame(rows)
        s.to_csv(out / f"scores_{name}.csv", index=False)
        results[name] = {"clip_max": metrics.summary(s["label"], s["score_max"]),
                         "clip_mean": metrics.summary(s["label"], s["score_mean"])}
        if name == "asvspoof19la":   # EER for each attack type vs. all real clips: shows which tools are hard
            real = s[s["label"] == 0]
            results[name]["per_attack_eer"] = {
                atk: metrics.eer(np.r_[real["label"], grp["label"]], np.r_[real["score_max"], grp["score_max"]])
                for atk, grp in s[s["label"] == 1].groupby("source_attack")}
        if name == "lavdf":
            np.savez_compressed(out / "frames_lavdf.npz", **frame_store)
            results[name]["frame_level"] = metrics.summary(np.concatenate(f_lab), np.concatenate(f_prob))
        print(name, json.dumps(results[name], indent=1))

    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"saved {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
