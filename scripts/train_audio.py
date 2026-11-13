"""Step 6.2: train the voice-deepfake detector (GPU).

    python scripts/train_audio.py --lavdf-csv .../lavdf.csv --lavdf-audio .../audio/lavdf \
        --asvspoof .../raw/LA --itw /tmp/itw/release_in_the_wild --out /kaggle/working/voice

--train-sets picks which datasets the model learns from:
  asvspoof19la,lavdf,itw   main model (In-the-Wild train speakers only; test speakers unseen)
  asvspoof19la,lavdf       "never heard In-the-Wild" model, for the cross-dataset result

Saves last.pt every epoch (resume with --resume) and best.pt by mean validation EER.
Stops cleanly before --max-hours so a Kaggle session (12 h limit) never loses the work.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402
from dff.audio.data import TrainAudio, balanced_weights, build_table  # noqa: E402
from dff.audio.io import load_audio  # noqa: E402
from dff.audio.model import SSLSpoofDetector, score_clip  # noqa: E402


def validate(model, table: pd.DataFrame, device, max_s: float) -> dict:
    model.eval()
    core = model.module if isinstance(model, nn.DataParallel) else model
    out = {}
    for name, g in table.groupby("dataset"):
        scores = []
        for f in g["file"]:
            x = load_audio(f)[: int(max_s * 16000)]
            scores.append(score_clip(core, x, device)["score_max"])
        out[name] = metrics.summary(g["label"].to_numpy(), np.array(scores))
    model.train()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lavdf-csv"); ap.add_argument("--lavdf-audio")
    ap.add_argument("--asvspoof"); ap.add_argument("--itw")
    ap.add_argument("--train-sets", default="asvspoof19la,lavdf,itw")
    ap.add_argument("--out", default=str(ROOT / "outputs/voice"))
    ap.add_argument("--ssl", default="facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=float, default=4.0)
    ap.add_argument("--lr-ssl", type=float, default=5e-6)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--frame-loss-weight", type=float, default=0.5)
    ap.add_argument("--val-per-dataset", type=int, default=600)
    ap.add_argument("--val-max-s", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="tiny random model, for testing the code on CPU")
    a = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    table = build_table(a.lavdf_csv, a.lavdf_audio, a.asvspoof, a.itw)
    use = set(a.train_sets.split(","))
    train = table[(table["split"] == "train") & table["dataset"].isin(use)]
    val = pd.concat([g.sample(min(len(g), a.val_per_dataset // 2), random_state=0)
                     for _, g in table[table["split"] == "val"].groupby(["dataset", "label"])])
    print("train clips:\n" + train.groupby(["dataset", "label"]).size().to_string())
    print("val clips:\n" + val.groupby(["dataset", "label"]).size().to_string())
    table.to_csv(out / "audio_table.csv", index=False)

    ds = TrainAudio(train, crop_s=a.crop, seed=a.seed)
    sampler = WeightedRandomSampler(balanced_weights(train), a.steps_per_epoch * a.batch, replacement=True)
    loader = DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                        drop_last=True, pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)

    if a.tiny:
        from transformers import Wav2Vec2Config
        cfg = Wav2Vec2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128,
                             conv_dim=(32,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
        model = SSLSpoofDetector(ssl_config=cfg, head_dim=32, gradient_checkpointing=False)
    else:
        model = SSLSpoofDetector(a.ssl)
    model.to(device)

    opt = torch.optim.AdamW([{"params": model.ssl_parameters(), "lr": a.lr_ssl},
                             {"params": model.head_parameters(), "lr": a.lr_head}], weight_decay=1e-4)
    total = a.epochs * a.steps_per_epoch
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start_epoch, best = 0, float("inf")
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start_epoch}, best val EER {best:.4f}")

    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    if isinstance(net, nn.DataParallel):
        print(f"using {torch.cuda.device_count()} GPUs")
    log = out / "log.csv"

    for epoch in range(start_epoch, a.epochs):
        net.train()
        t0, run = time.time(), {"loss": 0.0, "utt": 0.0, "frame": 0.0, "n": 0}
        for step, (wav, y, fy) in enumerate(loader):
            wav, y, fy = wav.to(device, non_blocking=True), y.to(device), fy.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                u, f = net(wav)
            u, f = u.float(), f.float()
            T = min(f.shape[1], fy.shape[1])
            l_utt = Fn.binary_cross_entropy_with_logits(u, y)
            l_frame = Fn.binary_cross_entropy_with_logits(f[:, :T], fy[:, :T])
            loss = l_utt + a.frame_loss_weight * l_frame
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            for k, v in (("loss", loss), ("utt", l_utt), ("frame", l_frame)):
                run[k] += v.item()
            run["n"] += 1
            if step % 100 == 0:
                el = time.time() - t0
                print(f"epoch {epoch} step {step}/{a.steps_per_epoch}  loss {run['loss'] / run['n']:.4f} "
                      f"(utt {run['utt'] / run['n']:.4f}, frame {run['frame'] / run['n']:.4f})  "
                      f"{(step + 1) / max(el, 1e-6):.2f} it/s", flush=True)
            if (time.time() - t_start) / 3600 > a.max_hours:
                print("time limit reached, saving and stopping"); break

        val_res = validate(net, val, device, a.val_max_s)
        mean_eer = float(np.nanmean([v["eer"] for v in val_res.values()]))
        row = {"epoch": epoch, "train_loss": run["loss"] / max(run["n"], 1), "val_mean_eer": mean_eer,
               **{f"val_eer_{k}": v["eer"] for k, v in val_res.items()},
               **{f"val_auc_{k}": v["auc"] for k, v in val_res.items()},
               "minutes": (time.time() - t0) / 60}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(json.dumps(row, indent=1))

        state = {"model": model.state_dict(), "args": vars(a), "epoch": epoch, "val": val_res}
        if mean_eer < best:
            best = mean_eer
            torch.save(state, out / "best.pt")
            print(f"new best mean val EER {best:.4f} -> best.pt")
        torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best": best}, out / "last.pt")
        if (time.time() - t_start) / 3600 > a.max_hours:
            break
    print(f"finished. best mean val EER {best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
