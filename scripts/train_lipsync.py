"""Step 8.2: train the lip-sync branch, then score every val/test video (GPU).

Training windows are 2 s (50 frames). Labels: a frame is "manipulated" inside any LAV-DF fake
segment (face, voice or both changed). Extra negatives: for 30% of REAL windows the audio is
shifted 0.2-0.6 s against the lips, so the model must learn real audio-visual synchrony and
not just artefacts of one generator.

Outputs in --out: best.pt, log.csv, results.json (test), predictions_val.npz, predictions_test.npz

    python scripts/train_lipsync.py --mouths /tmp/mouths --audio /tmp/d03/audio/lavdf \
        --lavdf-csv .../lavdf.csv --out /kaggle/working/lipsync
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402
from dff.lipsync.model import FPS, SR, LipSyncNet  # noqa: E402

SPF = SR // FPS  # audio samples per video frame (640)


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


def frame_fake(periods: list, t: np.ndarray) -> np.ndarray:
    out = np.zeros(len(t), np.float32)
    for s, e in periods:
        out[(t >= s) & (t < e)] = 1
    return out


def audio_window(wav: np.ndarray, start_frame: int, n: int) -> np.ndarray:
    a0, length = start_frame * SPF, n * SPF
    seg = wav[max(a0, 0): max(a0, 0) + length]
    if a0 < 0:
        seg = np.concatenate([np.zeros(-a0, np.float32), seg])[:length]
    if len(seg) < length:
        seg = np.pad(seg, (0, length - len(seg)))
    return seg.astype(np.float32)


class Windows(Dataset):
    def __init__(self, t: pd.DataFrame, win: int = 50, shift_p: float = 0.3, seed: int = 0):
        self.t, self.win, self.shift_p, self.seed = t, win, shift_p, seed
        self.periods = [json.loads(p) for p in t["fake_periods"]]

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        r = np.random.default_rng([self.seed, i, torch.initial_seed() % 2**32])
        row, periods = self.t.iloc[i], self.periods[i]
        m = np.load(row["mouth"], mmap_mode="r")
        wav = load_wav(row["audio"])
        n, W = len(m), self.win
        label = int(row["label"])
        if n >= W:
            if label == 1 and periods and r.random() < 0.8:
                s_, e_ = periods[r.integers(len(periods))]
                mid = int((s_ + e_) / 2 * FPS)
                start = int(np.clip(mid - r.integers(W // 4, 3 * W // 4), 0, n - W))
            else:
                start = int(r.integers(0, n - W + 1))
            idx = np.arange(start, start + W)
        else:
            start, idx = 0, np.minimum(np.arange(W), n - 1)
        mouths = np.array(m[idx])
        t = (idx + 0.5) / FPS
        fl = frame_fake(periods, t) if label == 1 else np.zeros(W, np.float32)
        a_start = start
        if label == 0 and r.random() < self.shift_p:          # out-of-sync negative
            a_start = start + int(r.choice([-1, 1]) * r.integers(5, 16))
            fl, label = np.ones(W, np.float32), 1
        wav_seg = audio_window(wav, a_start, W)
        if r.random() < 0.5:
            mouths = mouths[:, :, ::-1]
        if r.random() < 0.3:
            mouths = np.clip(mouths.astype(np.float32) * r.uniform(0.8, 1.2) + r.uniform(-15, 15), 0, 255)
        return (torch.from_numpy(np.ascontiguousarray(mouths).astype(np.uint8)), torch.from_numpy(wav_seg),
                torch.tensor(float(label)), torch.from_numpy(fl))


class Videos(Dataset):
    def __init__(self, t: pd.DataFrame):
        self.t = t

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        row = self.t.iloc[i]
        return row["sample_id"], np.load(row["mouth"]), load_wav(row["audio"])


@torch.no_grad()
def score_video(model, mouths: np.ndarray, wav: np.ndarray, device, win: int = 50, hop: int = 25) -> dict:
    n = len(mouths)
    if n < win:
        idx = np.minimum(np.arange(win), n - 1)
        mouths, starts = mouths[idx], [0]
    else:
        starts = list(range(0, n - win + 1, hop))
        if starts[-1] + win < n:
            starts.append(n - win)
    M = torch.from_numpy(np.stack([mouths[s:s + win] for s in starts])).to(device)
    A = torch.from_numpy(np.stack([audio_window(wav, s, win) for s in starts])).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        c, f, sim = model(M, A)
    c, f, sim = torch.sigmoid(c.float()).cpu().numpy(), torch.sigmoid(f.float()).cpu().numpy(), sim.float().cpu().numpy()
    acc, accs, cnt = np.zeros(max(n, win)), np.zeros(max(n, win)), np.zeros(max(n, win))
    for k, s in enumerate(starts):
        acc[s:s + win] += f[k]; accs[s:s + win] += sim[k]; cnt[s:s + win] += 1
    cnt = np.maximum(cnt, 1)
    return {"clip_max": float(c.max()), "clip_mean": float(c.mean()),
            "frame_prob": (acc / cnt)[:n].astype(np.float32), "sync": (accs / cnt)[:n].astype(np.float32)}


def predict_split(model, t: pd.DataFrame, device, workers: int) -> dict:
    model.eval()
    loader = DataLoader(Videos(t), batch_size=1, num_workers=workers, collate_fn=lambda b: b[0])
    res = {}
    for k, (sid, m, w) in enumerate(loader):
        res[sid] = score_video(model, m, w, device)
        if k % 2000 == 0:
            print(f"  scored {k}/{len(t)}", flush=True)
    model.train()
    return res


def summarize(t: pd.DataFrame, res: dict) -> dict:
    t = t[t["sample_id"].isin(res)]
    y = t["label"].to_numpy()
    out = {"video_max": metrics.summary(y, [res[s]["clip_max"] for s in t["sample_id"]]),
           "video_mean": metrics.summary(y, [res[s]["clip_mean"] for s in t["sample_id"]])}
    fl, fp = [], []
    for s, p, lab in zip(t["sample_id"], t["fake_periods"], t["label"]):
        pr = res[s]["frame_prob"]
        tt = (np.arange(len(pr)) + 0.5) / FPS
        fl.append(frame_fake(json.loads(p), tt) if lab else np.zeros(len(pr))); fp.append(pr)
    out["frame"] = metrics.summary(np.concatenate(fl), np.concatenate(fp))
    for kind, q in (("video_only", "video_fake==1 and audio_fake==0"), ("audio_only", "video_fake==0 and audio_fake==1"),
                    ("both", "video_fake==1 and audio_fake==1")):
        sub = pd.concat([t[t["label"] == 0], t.query(q)])
        out[f"auc_{kind}"] = metrics.auc(sub["label"], [res[s]["clip_max"] for s in sub["sample_id"]])
    return out


def save_preds(path: Path, res: dict):
    ids = list(res)
    width = max(len(res[s]["frame_prob"]) for s in ids)
    fp = np.full((len(ids), width), np.nan, np.float16); sy = np.full((len(ids), width), np.nan, np.float16)
    for i, s in enumerate(ids):
        fp[i, :len(res[s]["frame_prob"])] = res[s]["frame_prob"]; sy[i, :len(res[s]["sync"])] = res[s]["sync"]
    np.savez_compressed(path, ids=np.array(ids), clip_max=np.array([res[s]["clip_max"] for s in ids]),
                        clip_mean=np.array([res[s]["clip_mean"] for s in ids]), frame_prob=fp, sync=sy, fps=FPS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouths", required=True); ap.add_argument("--audio", required=True)
    ap.add_argument("--lavdf-csv", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-videos", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mouths, audio = Path(a.mouths), Path(a.audio)
    train = table(mouths, audio, a.lavdf_csv, "train")
    val_all = table(mouths, audio, a.lavdf_csv, "val")
    test = table(mouths, audio, a.lavdf_csv, "test")
    val = val_all.sample(min(a.val_videos, len(val_all)), random_state=0)
    print(f"videos: train {len(train)}, val {len(val_all)} (epoch checks on {len(val)}), test {len(test)}")

    w = 1.0 / train["label"].map(train["label"].value_counts()).to_numpy()
    loader = DataLoader(Windows(train, seed=a.seed), batch_size=a.batch, num_workers=a.workers, drop_last=True,
                        sampler=WeightedRandomSampler(w, a.steps_per_epoch * a.batch, replacement=True),
                        pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    model = LipSyncNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, log = -1.0, out / "log.csv"

    for epoch in range(a.epochs):
        t0, run, n = time.time(), 0.0, 0
        for step, (m, wav, y, fy) in enumerate(loader):
            m, wav, y, fy = m.to(device), wav.to(device), y.to(device), fy.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                c, f, _ = model(m, wav)
            loss = Fn.binary_cross_entropy_with_logits(c.float(), y) + Fn.binary_cross_entropy_with_logits(f.float(), fy)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); n += 1
            if step % 300 == 0:
                print(f"epoch {epoch} step {step}/{a.steps_per_epoch} loss {run / n:.4f} "
                      f"{(step + 1) / max(time.time() - t0, 1e-6):.1f} it/s", flush=True)
        res = summarize(val, predict_split(model, val, device, a.workers))
        score = (res["video_max"]["auc"] + res["frame"]["auc"]) / 2
        row = {"epoch": epoch, "loss": run / n, "val_video_auc": res["video_max"]["auc"],
               "val_frame_auc": res["frame"]["auc"], "minutes": (time.time() - t0) / 60}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(json.dumps(row), flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": res}, out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=False)["model"])
    for name, t in (("val", val_all), ("test", test)):
        print(f"scoring all {name} videos ...", flush=True)
        res = predict_split(model, t, device, a.workers)
        save_preds(out / f"predictions_{name}.npz", res)
        if name == "test":
            results = summarize(t, res)
            (out / "results.json").write_text(json.dumps(results, indent=1))
            print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
