"""Step 7.2: temporal face model + final face-branch test (GPU).

1. Runs the trained frame detector over all stored crops of train/val/test videos and keeps,
   per frame, its embedding and fake probability (test-time: original + mirrored crop averaged).
2. Trains the TemporalHead on the train embeddings (best epoch chosen on val).
3. Tests on the full LAV-DF test split and compares
       frame model alone (video score = mean frame probability)   vs.   temporal model
   at both video level and frame level. This comparison goes into the report as an ablation.

Outputs in --out: results.json, test_predictions.npz (per-video and per-frame scores, for fusion).

    python scripts/face_temporal.py --faces /tmp/faces/lavdf --lavdf-csv .../lavdf.csv \
        --ckpt /kaggle/working/face/best.pt --out /kaggle/working/face/temporal
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import metrics  # noqa: E402
from dff.video.face_data import load_crop, to_tensor  # noqa: E402
from dff.video.face_model import FrameDetector, TemporalHead  # noqa: E402


@torch.no_grad()
def embed_split(model, split_dir: Path, lavdf: pd.DataFrame, size: int, device, batch_videos: int = 16) -> dict:
    files = sorted(f for f in split_dir.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    vf = lavdf.set_index("sample_id")["video_fake"]
    # videos without fake segments: every frame takes the video's face label (see face_data.build_index)
    whole = set(lavdf.loc[(lavdf["fake_periods"].fillna("[]") == "[]") & (lavdf["video_fake"] >= 0), "sample_id"]) \
        if "fake_periods" in lavdf else set()
    ids, embs, probs, times, labels, vlabels = [], [], [], [], [], []
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(8)

    def load(f):
        z = np.load(f)
        n = len(z["frame_label"])
        imgs = [to_tensor(load_crop(str(f), i), size) for i in range(n)]
        lab = z["frame_label"]
        if f.stem in whole:
            lab = np.full(len(lab), int(vf[f.stem]), np.int8)
        return f.stem, torch.stack(imgs), z["frame_idx"] / float(z["fps"]), lab

    t0 = time.time()
    for b in range(0, len(files), batch_videos):
        items = list(pool.map(load, files[b:b + batch_videos]))
        x = torch.cat([it[1] for it in items]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logit, emb = model(x, return_embedding=True)
            logit_flip = model(torch.flip(x, dims=[3]))
        p = ((torch.sigmoid(logit.float()) + torch.sigmoid(logit_flip.float())) / 2).cpu().numpy()
        emb = emb.float().cpu().numpy().astype(np.float16)
        k = 0
        for sid, imgs, t, lab in items:
            n = len(imgs)
            ids.append(sid); embs.append(emb[k:k + n]); probs.append(p[k:k + n])
            times.append(t.astype(np.float32)); labels.append(lab.astype(np.int8))
            vlabels.append(int(vf.get(sid, int(lab.max()))))
            k += n
        if b % (batch_videos * 200) == 0:
            print(f"  {split_dir.name}: {b + len(items)}/{len(files)} videos, {time.time() - t0:.0f}s", flush=True)
    return {"ids": ids, "emb": embs, "prob": probs, "t": times, "label": labels, "vlabel": np.array(vlabels)}


def pad(seqs: list, width: int, fill=0.0) -> np.ndarray:
    shape = (len(seqs), width) + seqs[0].shape[1:]
    out = np.full(shape, fill, dtype=np.float32)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


def to_tensors(d: dict, width: int, device):
    mask = np.ones((len(d["ids"]), width), bool)
    for i, s in enumerate(d["t"]):
        mask[i, :len(s)] = False
    return (torch.from_numpy(pad(d["emb"], width)).to(device), torch.from_numpy(pad(d["t"], width)).to(device),
            torch.from_numpy(mask).to(device), torch.from_numpy(pad(d["label"], width)).to(device),
            torch.from_numpy(d["vlabel"].astype(np.float32)).to(device))


@torch.no_grad()
def run_head(head, tensors, batch: int = 512):
    head.eval()
    E, T, M = tensors[:3]
    v, f = [], []
    for i in range(0, len(E), batch):
        vl, fl = head(E[i:i + batch], T[i:i + batch], M[i:i + batch])
        v.append(torch.sigmoid(vl).cpu()); f.append(torch.sigmoid(fl).cpu())
    head.train()
    return torch.cat(v).numpy(), torch.cat(f).numpy()


def frame_metrics(d: dict, frame_probs) -> dict:
    lab = np.concatenate(d["label"])
    prob = np.concatenate([fp[:len(l)] for fp, l in zip(frame_probs, d["label"])])
    return metrics.summary(lab, prob)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", required=True, nargs="+", help="first folder must hold the LAV-DF test split")
    ap.add_argument("--lavdf-csv", "--manifests", dest="manifests", required=True, nargs="+")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    model = FrameDetector(targs["backbone"], pretrained=False)
    model.load_state_dict(ck["model"]); model.to(device).eval()
    lavdf = pd.concat([pd.read_csv(m, usecols=lambda c: c in ("sample_id", "video_fake", "fake_periods"))
                       for m in a.manifests])
    dirs = [Path(f) for f in a.faces]

    def merge(parts):
        return {k: (np.concatenate([p[k] for p in parts]) if k == "vlabel" else sum((p[k] for p in parts), []))
                for k in parts[0]}
    data = {}
    for split in ("train", "val", "test"):
        print(f"embedding {split} ...", flush=True)
        srcs = dirs if split != "test" else dirs[:1]
        data[split] = merge([embed_split(model, d / split, lavdf, targs["size"], device)
                             for d in srcs if (d / split).exists()])
    del model; torch.cuda.empty_cache()

    width = max(len(t) for d in data.values() for t in d["t"])
    tens = {k: to_tensors(v, width, device) for k, v in data.items()}
    head = TemporalHead(tens["train"][0].shape[-1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-2)
    E, T, M, FL, VL = tens["train"]
    pos = VL.mean().clamp(0.05, 0.95)
    best, best_state = -1.0, None
    for epoch in range(a.epochs):
        perm = torch.randperm(len(E), device=device)
        for i in range(0, len(E), a.batch):
            idx = perm[i:i + a.batch]
            vl, fl = head(E[idx], T[idx], M[idx])
            w = torch.where(VL[idx] > 0, 0.5 / pos, 0.5 / (1 - pos))      # balance face-fake vs real videos
            l_video = (Fn.binary_cross_entropy_with_logits(vl, VL[idx], reduction="none") * w).mean()
            valid = ~M[idx]
            l_frame = Fn.binary_cross_entropy_with_logits(fl[valid], FL[idx][valid])
            loss = l_video + 0.5 * l_frame
            opt.zero_grad(); loss.backward(); opt.step()
        v, f = run_head(head, tens["val"])
        auc = metrics.auc(data["val"]["vlabel"], v)
        if auc > best:
            best, best_state = auc, {k: x.detach().clone() for k, x in head.state_dict().items()}
        if epoch % 5 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch} loss {loss.item():.4f} val video AUC {auc:.4f} (best {best:.4f})", flush=True)
    head.load_state_dict(best_state)
    torch.save({"head": best_state, "in_dim": int(E.shape[-1]), "frame_ckpt": a.ckpt}, out / "temporal_head.pt")

    test = data["test"]
    v_temporal, f_temporal = run_head(head, tens["test"])
    v_mean = np.array([p.mean() for p in test["prob"]])
    results = {
        "test_videos": len(test["ids"]),
        "video_level": {"frame_model_mean": metrics.summary(test["vlabel"], v_mean),
                        "temporal_model": metrics.summary(test["vlabel"], v_temporal)},
        "frame_level": {"frame_model": frame_metrics(test, test["prob"]),
                        "temporal_model": frame_metrics(test, list(f_temporal))},
        "val_video_auc_best": best,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(out / "test_predictions.npz", ids=np.array(test["ids"]), video_prob=v_temporal,
                        video_prob_mean=v_mean, video_label=test["vlabel"],
                        frame_prob=pad(list(f_temporal), width), frame_prob_model=pad(test["prob"], width),
                        frame_t=pad(test["t"], width, fill=-1), frame_label=pad(test["label"], width, fill=-1))
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
