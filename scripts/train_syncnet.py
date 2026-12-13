"""Train the lip-reading sync model (SyncNet-style) and score LAV-DF val/test for the fusion.

Training data: REAL speech only - LAV-DF real videos, plus the untouched parts of fake videos
(at least 1 s away from any fake segment). For each 1 s window the model must pick, among 31
time offsets of the SAME real sound (-0.6 s ... +0.6 s) and the sound of other videos in the
batch, the one that belongs to the lips. The sound alone cannot answer that, so the model has to
read the lips (the first lip-sync model learned sound artefacts instead; see lipsync/syncnet.py).

Checks written to results.json:
  offset_acc        top-1 offset accuracy on validation windows (+-1 frame)
  sync_auc          in-sync vs shifted-sound windows, from the sync confidence
  sync_auc_no_lips  the same with black mouth images: must be ~0.5, proves the lips are used
Then every val/test video is scored (same .npz format as the first lip-sync model), so
run_fusion.py and fit_fusion_subsets.py can refit the fusion on the new lip-sync scores.

    python scripts/train_syncnet.py --mouths /tmp/mouths --audio /tmp/d03/audio/lavdf \
        --lavdf-csv .../lavdf.csv --out /kaggle/working/syncnet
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402
from dff.lipsync.model import FPS  # noqa: E402
from dff.lipsync.speakers import speech_mask  # noqa: E402
from dff.lipsync.syncnet import (MAX_SHIFT, SyncNet, audio_span, clip_scores, conf_to_prob,  # noqa: E402
                                 offset_sims, score_sync)

W, S = 25, MAX_SHIFT


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return x.mean(1)


def table(mouths: Path, audio: Path, lavdf_csv: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(lavdf_csv)
    df = df[df["split"] == split].copy()
    df["mouth"] = [str(mouths / split / f"{s}.npy") for s in df["sample_id"]]
    df["audio"] = [str(audio / split / f"{s}.flac") for s in df["sample_id"]]
    ok = [Path(m).exists() and Path(a).exists() for m, a in zip(df["mouth"], df["audio"])]
    return df[ok].reset_index(drop=True)


def clean_starts(n: int, periods: list, margin_s: float = 1.0) -> np.ndarray:
    """Window starts whose 1 s window (+ the +-0.6 s of shifted sound) is real speech."""
    starts = np.arange(S, max(S + 1, n - W - S + 1))
    if not periods:
        return starts
    ok = np.ones(len(starts), bool)
    for s, e in periods:
        a, b = (s - margin_s) * FPS, (e + margin_s) * FPS
        ok &= (starts + W + S <= a) | (starts - S >= b)
    return starts[ok]


class SyncWindows(Dataset):
    def __init__(self, t: pd.DataFrame, seed: int = 0):
        self.t, self.seed = t, seed
        self.periods = [json.loads(p) if isinstance(p, str) else [] for p in t["fake_periods"]]

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = np.random.default_rng([self.seed, i, torch.initial_seed() % 2**32])
        row = self.t.iloc[i]
        m = np.load(row["mouth"], mmap_mode="r")
        st = clean_starts(len(m), self.periods[i] if int(row["label"]) == 1 else [])
        start = int(r.choice(st)) if len(st) else 0
        idx = np.minimum(np.arange(start, start + W), len(m) - 1)
        mouths = np.array(m[idx]).astype(np.float32)
        wav = audio_span(load_wav(row["audio"]), start - S, W + 2 * S)
        # augmentation: mirror, light, small crop jitter (as from a shaky face tracker), sound level/noise
        if r.random() < 0.5:
            mouths = mouths[:, :, ::-1]
        if r.random() < 0.5:
            mouths = mouths * r.uniform(0.75, 1.25) + r.uniform(-20, 20)
        if r.random() < 0.5:
            dx, dy = r.integers(-3, 4, size=2)
            mouths = np.roll(mouths, (int(dy), int(dx)), axis=(1, 2))
        wav = wav * 10 ** (r.uniform(-6, 6) / 20)
        if r.random() < 0.4:
            snr = r.uniform(15, 40)
            wav = wav + r.standard_normal(len(wav)).astype(np.float32) * np.sqrt((wav ** 2).mean() / 10 ** (snr / 10) + 1e-10)
        return (torch.from_numpy(np.clip(mouths, 0, 255).astype(np.uint8).copy()),
                torch.from_numpy(wav.astype(np.float32)))


def sync_loss(model, m, wav):
    v = model.visual(m)                                   # (B, W, e)
    a = model.audio(wav, W + 2 * S)                      # (B, W+2S, e)
    sims = offset_sims(v, a, S).float()                   # (B, 2S+1); float32: the masks below overflow fp16
    near = torch.zeros(2 * S + 1, dtype=torch.bool, device=sims.device)
    near[S - 1] = near[S + 1] = True                      # +-1 frame is nearly in sync: not a negative
    sims = sims.masked_fill(near, -1e4)
    a0 = a[:, S:S + W]
    x = torch.einsum("bte,cte->bc", v.float(), a0.float()) / W   # lips vs other videos' sound, in sync
    x = x.masked_fill(torch.eye(len(x), dtype=torch.bool, device=x.device), -1e4)
    logits = model.logit_scale.float().exp().clamp(max=100) * torch.cat([sims, x], 1)
    target = torch.full((len(v),), S, dtype=torch.long, device=v.device)
    return Fn.cross_entropy(logits, target), (sims.argmax(1) == S).float().mean()


@torch.no_grad()
def validate(model, val: pd.DataFrame, device, n_windows: int = 3, no_lips: bool = False, seed: int = 123) -> dict:
    """Deterministic windows from validation videos: in-sync vs. shifted sound."""
    model.eval()
    r = np.random.default_rng(seed)
    confs, labels, hits = [], [], []
    for row in val.itertuples(index=False):
        m = np.load(row.mouth)
        wav = load_wav(row.audio)
        periods = json.loads(row.fake_periods) if int(row.label) == 1 and isinstance(row.fake_periods, str) else []
        st = clean_starts(len(m), periods)
        if not len(st):
            continue
        for start in r.choice(st, min(n_windows, len(st)), replace=False):
            mm = np.zeros((W, 64, 64), np.uint8) if no_lips else m[start:start + W]
            vv = model.visual(torch.from_numpy(np.ascontiguousarray(mm))[None].to(device))
            aa = model.audio(torch.from_numpy(audio_span(wav, start - S, W + 2 * S))[None].to(device), W + 2 * S)
            sims = offset_sims(vv, aa, S)[0].float().cpu().numpy()
            hits.append(abs(int(np.argmax(sims)) - S) <= 1)
            confs.append(sims[S] - np.median(sims)); labels.append(0)
            k = int(r.choice([-1, 1]) * r.integers(5, S + 1))          # the same sound, shifted 0.2-0.6 s
            confs.append(sims[S + k] - np.median(sims)); labels.append(1)
    model.train()
    confs, labels = np.array(confs), np.array(labels)
    return {"offset_acc": float(np.mean(hits)), "sync_auc": metrics.auc(labels, -confs),
            "n_windows": int(len(hits)), "confs": confs, "labels": labels}


def calibrate(confs: np.ndarray, labels: np.ndarray) -> dict:
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=2000).fit(confs[:, None], labels)
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


class Videos(Dataset):
    def __init__(self, t: pd.DataFrame):
        self.t = t

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        row = self.t.iloc[i]
        return row["sample_id"], np.load(row["mouth"]), load_wav(row["audio"])


def score_split(model, t: pd.DataFrame, calib: dict, device, workers: int) -> dict:
    loader = DataLoader(Videos(t), batch_size=1, num_workers=workers, collate_fn=lambda b: b[0])
    res = {}
    for k, (sid, m, wav) in enumerate(loader):
        s = score_sync(model, m, wav, device)
        sp = speech_mask(wav, len(m))
        p = conf_to_prob(s["conf"], calib)
        p_speech = np.where(sp, p, np.nan).astype(np.float32)
        res[sid] = {**clip_scores(p, sp), "frame_prob": p_speech, "sync": s["conf"], "motion": s["motion"],
                    "speech": sp}
        if k % 2000 == 0:
            print(f"  scored {k}/{len(t)}", flush=True)
    return res


def save_preds(path: Path, res: dict):
    ids = list(res)
    width = max(len(res[s]["frame_prob"]) for s in ids)
    fp = np.full((len(ids), width), np.nan, np.float16); sy = np.full((len(ids), width), np.nan, np.float16)
    for i, s in enumerate(ids):
        fp[i, :len(res[s]["frame_prob"])] = res[s]["frame_prob"]; sy[i, :len(res[s]["sync"])] = res[s]["sync"]
    np.savez_compressed(path, ids=np.array(ids), clip_max=np.array([res[s]["clip_max"] for s in ids]),
                        clip_mean=np.array([res[s]["clip_mean"] for s in ids]), frame_prob=fp, sync=sy, fps=FPS,
                        n_frames=np.array([len(res[s]["frame_prob"]) for s in ids]))


def summarize(t: pd.DataFrame, res: dict) -> dict:
    t = t[t["sample_id"].isin(res)]
    y = t["label"].to_numpy()
    out = {"video_max": metrics.summary(y, [res[s]["clip_max"] for s in t["sample_id"]])}
    for kind, q in (("video_only", "video_fake==1 and audio_fake==0"), ("audio_only", "video_fake==0 and audio_fake==1"),
                    ("both", "video_fake==1 and audio_fake==1")):
        sub = pd.concat([t[t["label"] == 0], t.query(q)])
        out[f"auc_{kind}"] = metrics.auc(sub["label"], [res[s]["clip_max"] for s in sub["sample_id"]])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouths", required=True); ap.add_argument("--audio", required=True)
    ap.add_argument("--lavdf-csv", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-videos", type=int, default=600)
    ap.add_argument("--score", nargs="*", default=["val", "test"], help="splits to score after training")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mouths, audio = Path(a.mouths), Path(a.audio)
    train = table(mouths, audio, a.lavdf_csv, "train")
    val_all = table(mouths, audio, a.lavdf_csv, "val")
    val = val_all.sample(min(a.val_videos, len(val_all)), random_state=0)
    print(f"videos: train {len(train)} (real {int((train['label'] == 0).sum())}), val {len(val_all)}", flush=True)

    from torch.utils.data import RandomSampler
    loader = DataLoader(SyncWindows(train, a.seed), batch_size=a.batch, num_workers=a.workers, drop_last=True,
                        sampler=RandomSampler(train, replacement=True, num_samples=a.steps_per_epoch * a.batch),
                        pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    model = SyncNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, log = -1.0, out / "log.csv"
    for epoch in range(a.epochs):
        t0, run, acc, n = time.time(), 0.0, 0.0, 0
        for step, (m, wav) in enumerate(loader):
            m, wav = m.to(device, non_blocking=True), wav.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss, hit = sync_loss(model, m, wav)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); acc += hit.item(); n += 1
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{a.steps_per_epoch} loss {run / n:.3f} train offset-acc {acc / n:.3f} "
                      f"{(step + 1) / max(time.time() - t0, 1e-6):.1f} it/s", flush=True)
        v = validate(model, val, device)
        row = {"epoch": epoch, "loss": run / n, "train_offset_acc": acc / n, "val_offset_acc": v["offset_acc"],
               "val_sync_auc": v["sync_auc"], "minutes": (time.time() - t0) / 60}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(json.dumps(row), flush=True)
        if v["sync_auc"] > best:
            best = v["sync_auc"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "arch": {}}, out / "best.pt")

    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    v = validate(model, val_all.sample(min(2000, len(val_all)), random_state=1), device)
    nolips = validate(model, val, device, no_lips=True)
    calib = calibrate(v["confs"], v["labels"])
    # mouth-motion level of real speech (used to tell a moving mouth from a still one)
    motions = []
    for row in val.head(200).itertuples(index=False):
        s = score_sync(model, np.load(row.mouth), load_wav(row.audio), device)
        sp = speech_mask(load_wav(row.audio), len(s["motion"]))
        if sp.any():
            motions.append(float(np.median(s["motion"][sp])))
    calib["motion_speaking_median"] = float(np.median(motions)) if motions else None
    results = {"epoch": ck["epoch"], "offset_acc": v["offset_acc"], "sync_auc": v["sync_auc"],
               "sync_auc_no_lips": nolips["sync_auc"], "calibration": calib, "val_windows": v["n_windows"]}
    print(json.dumps(results, indent=1), flush=True)
    if abs(nolips["sync_auc"] - 0.5) > 0.1:
        print("WARNING: the model still separates in-sync from shifted sound without lips - check the data!")
    half = {k: (t.half() if torch.is_floating_point(t) else t) for k, t in model.state_dict().items()}
    torch.save({"model": half, "arch": {}, "calib": calib, "val": results}, out / "syncnet.pt")

    for name in a.score:
        t = {"val": val_all, "test": table(mouths, audio, a.lavdf_csv, "test")}[name]
        print(f"scoring all {len(t)} {name} videos ...", flush=True)
        res = score_split(model, t, calib, device, a.workers)
        save_preds(out / f"predictions_{name}.npz", res)
        if name == "test":
            results["test"] = summarize(t, res)
            print(json.dumps(results["test"], indent=1), flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
