"""Step 7.1: train the frame-level face detector (GPU).

Learns from the Step-5 face crops with PER-FRAME labels (a LAV-DF frame counts as fake only
inside a manipulated segment). Validation reports frame-level AUC and video-level AUC
(video score = mean of its frames' probabilities; target = was the face manipulated at all).

    python scripts/train_face.py --faces /tmp/faces/lavdf --lavdf-csv .../lavdf.csv --out /kaggle/working/face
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
from dff.video.face_data import FaceFrames, build_index  # noqa: E402
from dff.video.face_model import FrameDetector  # noqa: E402


@torch.no_grad()
def predict(net, index: pd.DataFrame, size: int, batch: int, workers: int, device) -> np.ndarray:
    net.eval()
    loader = DataLoader(FaceFrames(index, size), batch_size=batch, num_workers=workers)
    out = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(torch.sigmoid(net(x.to(device)).float()).cpu().numpy())
    net.train()
    return np.concatenate(out)


def evaluate(index: pd.DataFrame, prob: np.ndarray) -> dict:
    df = index.assign(prob=prob)
    vid = df.groupby("sample_id").agg(prob=("prob", "mean"), video_fake=("video_fake", "first"))
    return {"frame": metrics.summary(df["label"], df["prob"]),
            "video": metrics.summary(vid["video_fake"], vid["prob"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True, nargs="+", help="one or more folders holding train/ val/ of .npz")
    ap.add_argument("--lavdf-csv", "--manifests", dest="manifests", required=True, nargs="+",
                    help="manifest CSV(s) with sample_id, video_fake, label")
    ap.add_argument("--init", default=None, help="start from this checkpoint (fine-tuning)")
    ap.add_argument("--out", default=str(ROOT / "outputs/face"))
    ap.add_argument("--backbone", default="tf_efficientnet_b4.ns_jft_in1k")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the training crops")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-videos", type=int, default=2000)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = out / "manifest_all.csv"
    pd.concat([pd.read_csv(m, usecols=lambda c: c in ("sample_id", "video_fake", "label", "fake_periods"))
               for m in a.manifests]).to_csv(manifest, index=False)
    trains, vals = [], []
    for i, fdir in enumerate(map(Path, a.faces)):
        tr = build_index(fdir / "train", manifest, out / f"index_train_{i}.csv").assign(source=i)
        va = build_index(fdir / "val", manifest, out / f"index_val_{i}.csv").assign(source=i)
        keep = pd.Series(va["sample_id"].unique()).sample(min(a.val_videos, va["sample_id"].nunique()), random_state=0)
        trains.append(tr); vals.append(va[va["sample_id"].isin(keep)])
        print(f"source {i} ({fdir}): {len(tr):,} train crops, {va['sample_id'].nunique():,} val videos")
    train, val = pd.concat(trains, ignore_index=True), pd.concat(vals, ignore_index=True)
    print(f"train crops {len(train):,} (fake {train['label'].mean():.1%}) from {train['sample_id'].nunique():,} videos")
    print(f"val crops {len(val):,} from {val['sample_id'].nunique():,} videos")

    steps = a.steps_per_epoch or len(train) // a.batch
    cell = train["source"].astype(str) + ":" + train["label"].astype(str)
    w = 1.0 / cell.map(cell.value_counts()).to_numpy()  # every (dataset, real/fake) cell equally often
    sampler = WeightedRandomSampler(w, steps * a.batch, replacement=True)
    loader = DataLoader(FaceFrames(train, a.size, augment=True, seed=a.seed), batch_size=a.batch, sampler=sampler,
                        num_workers=a.workers, drop_last=True, pin_memory=device.type == "cuda",
                        persistent_workers=a.workers > 0)

    model = FrameDetector(a.backbone, pretrained=not a.no_pretrained and not a.init).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"fine-tuning from {a.init}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total, warm = a.epochs * steps, max(1, int(0.03 * a.epochs * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start_epoch, best = 0, -1.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {start_epoch}")
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    log = out / "log.csv"

    for epoch in range(start_epoch, a.epochs):
        t0, run, n = time.time(), 0.0, 0
        net.train()
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logit = net(x)
            loss = Fn.binary_cross_entropy_with_logits(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); n += 1
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {run / n:.4f} "
                      f"{(step + 1) / max(time.time() - t0, 1e-6):.2f} it/s", flush=True)
            if (time.time() - t_start) / 3600 > a.max_hours:
                print("time limit reached"); break

        prob = predict(net, val, a.size, a.batch * 2, a.workers, device)
        per = {i: evaluate(val[val["source"] == i], prob[(val["source"] == i).to_numpy()]) for i in sorted(val["source"].unique())}
        res = per[0] if len(per) == 1 else {"frame": {"auc": float(np.mean([r["frame"]["auc"] for r in per.values()])),
                                                      "eer": float(np.mean([r["frame"]["eer"] for r in per.values()]))},
                                            "video": {"auc": float(np.mean([r["video"]["auc"] for r in per.values()])),
                                                      "eer": float(np.mean([r["video"]["eer"] for r in per.values()]))},
                                            "per_source": per}
        score = (res["frame"]["auc"] + res["video"]["auc"]) / 2
        row = {"epoch": epoch, "train_loss": run / max(n, 1), "val_frame_auc": res["frame"]["auc"],
               "val_frame_eer": res["frame"]["eer"], "val_video_auc": res["video"]["auc"],
               "val_video_eer": res["video"]["eer"], "minutes": (time.time() - t0) / 60}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(json.dumps(row, indent=1))
        state = {"model": model.state_dict(), "args": vars(a), "epoch": epoch, "val": res}
        if score > best:
            best = score
            torch.save(state, out / "best.pt")
            print(f"new best val (frame+video AUC)/2 = {best:.4f} -> best.pt")
        torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "best": best}, out / "last.pt")
        if (time.time() - t_start) / 3600 > a.max_hours:
            break
    print(f"finished. best {best:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
