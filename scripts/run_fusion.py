"""Step 9: fuse the three branches on the LAV-DF test set, measure everything, draw the figures.

Honest evaluation: the fusion weights are learned with 5-fold cross-validation grouped by
source video (GroupKFold), so every test video is scored by a fusion model that never saw it
or any fake made from the same original. The final model (fit on all) is saved for the app.

Reports (results.json + figures/):
  * video level   - AUC / EER / accuracy / F1 of each branch alone and of the fusion
  * by fake type  - AUC on face-only, voice-only and both-changed fakes (shows why multimodal)
  * timeline      - frame-level AUC, and temporal localisation AP@0.5/0.75/0.9/0.95, AR@N
                    (the LAV-DF benchmark metrics)

    python scripts/run_fusion.py --lavdf-csv .../lavdf.csv --voice-dir .../voice/test \
        --face-pred .../face/temporal/test_predictions.npz --lip-pred .../lipsync/predictions_test.npz --out fusion
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import fusion as FU  # noqa: E402
from dff import metrics  # noqa: E402

SERIES = {"Voice": "#2a78d6", "Face": "#eb6834", "Lip-sync": "#1baf7a", "Fusion": "#eda100"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TYPES = {"face_only": "video_fake==1 and audio_fake==0", "voice_only": "video_fake==0 and audio_fake==1",
         "both": "video_fake==1 and audio_fake==1"}


class LipFrames(dict):
    """sample_id -> per-frame lip-sync probability. exact: arrays have the true video length
    (NaN inside = no speech there); otherwise they are padded with NaN at the end."""
    exact = False


def load(a):
    lav = pd.read_csv(a.lavdf_csv)
    lav = lav[lav["split"] == "test"].set_index("sample_id")
    v = pd.read_csv(Path(a.voice_dir) / "scores_lavdf.csv").set_index("sample_id")
    vframes = np.load(Path(a.voice_dir) / "frames_lavdf.npz")
    f = np.load(a.face_pred)
    face = pd.DataFrame({"face_temporal": f["video_prob"], "face_mean": f["video_prob_mean"]}, index=f["ids"])
    l = np.load(a.lip_pred)
    lip = pd.DataFrame({"lip_max": l["clip_max"], "lip_mean": l["clip_mean"]}, index=l["ids"])
    df = lav.join(v[["score_max", "score_mean"]].rename(columns={"score_max": "voice_max", "score_mean": "voice_mean"}),
                  how="inner").join(face, how="inner").join(lip, how="inner")
    print(f"test videos with all three branches: {len(df):,} (of {len(lav):,})")
    # read each array ONCE (indexing an NpzFile re-reads the whole array every time, and keeping
    # a row of each fresh copy would hold one full copy per video in memory)
    f_t, f_p, l_p = f["frame_t"], f["frame_prob"], l["frame_prob"]
    face_frames = {sid: (f_t[i], f_p[i]) for i, sid in enumerate(f["ids"])}
    lip_frames = LipFrames()
    if "n_frames" in l.files:        # sync model: exact length stored, NaN = no speech on that frame
        lip_frames.exact = True
        l_n = l["n_frames"]
        lip_frames.update({sid: l_p[i][: int(l_n[i])] for i, sid in enumerate(l["ids"])})
    else:
        lip_frames.update({sid: l_p[i] for i, sid in enumerate(l["ids"])})
    return df, vframes, face_frames, lip_frames


def video_level(df: pd.DataFrame, folds: int, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    X, y = FU.logit(df[FU.VIDEO_FEATURES].to_numpy()), df["label"].to_numpy()
    groups = df["group"].to_numpy()
    prob, pred = np.zeros(len(df)), np.zeros(len(df), int)
    for tr, te in GroupKFold(folds).split(X, y, groups):
        sc = StandardScaler().fit(X[tr]); lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        ptr = lr.predict_proba(sc.transform(X[tr]))[:, 1]
        th = best_threshold(y[tr], ptr)
        prob[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]
        pred[te] = prob[te] >= th
    sc = StandardScaler().fit(X); lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    th = best_threshold(y, lr.predict_proba(sc.transform(X))[:, 1])
    return prob, pred, (lr, sc, th)


def best_threshold(y, p) -> float:
    """Threshold maximising balanced accuracy (fair when real/fake counts differ)."""
    best, bt = -1, 0.5
    for t in np.unique(np.round(p, 3)):
        yp = p >= t
        ba = 0.5 * ((yp[y == 1]).mean() + (~yp[y == 0]).mean())
        if ba > best:
            best, bt = ba, float(t)
    return bt


def classification(y, pred) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"accuracy": (tp + tn) / len(y), "balanced_accuracy": 0.5 * (rec + tn / max(tn + fp, 1)),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


def frame_level(df, vframes, face_frames, lip_frames, folds: int, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    vids, X, Y, owner = [], [], [], []
    for k, (sid, r) in enumerate(df.iterrows()):
        lp = lip_frames[sid].astype(np.float64)
        n = (len(lp) if lip_frames.exact else int(np.isfinite(lp).sum())) or int(round(r["duration"] * FU.FPS))
        t = (np.arange(n) + 0.5) / FU.FPS
        voice = FU.voice_on_grid(vframes[sid], t) if sid in vframes.files else np.full(n, np.nan)
        face = FU.face_on_grid(*face_frames[sid], t)
        x = FU.frame_matrix(voice, face, lp[:n])
        periods = json.loads(r["fake_periods"]) if r["label"] == 1 else []
        yy = np.zeros(n, int)
        for s, e in periods:
            yy[(t >= s) & (t < e)] = 1
        vids.append(sid); X.append(x); Y.append(yy); owner.append(np.full(n, k))
    Xa, Ya, Oa = np.concatenate(X), np.concatenate(Y), np.concatenate(owner)
    groups = df["group"].to_numpy()[Oa]
    fused = np.zeros(len(Xa))
    rng = np.random.default_rng(seed)
    for tr, te in GroupKFold(folds).split(Xa, Ya, groups):
        sub = rng.choice(tr, min(len(tr), 400_000), replace=False)
        fused[te] = LogisticRegression(max_iter=2000).fit(Xa[sub], Ya[sub]).predict_proba(Xa[te])[:, 1]
    sub = rng.choice(len(Xa), min(len(Xa), 400_000), replace=False)
    final = LogisticRegression(max_iter=2000).fit(Xa[sub], Ya[sub])

    res = {"frame_auc": {name: metrics.auc(Ya, FU.sigmoid(Xa[:, j])) for j, name in enumerate(["voice", "face", "lip"])}}
    res["frame_auc"]["fusion"] = metrics.auc(Ya, fused)
    per_video = np.split(fused, np.cumsum([len(y) for y in Y])[:-1])
    props = {sid: FU.segments_from_scores(p) for sid, p in zip(vids, per_video)}
    gts = {sid: json.loads(df.loc[sid, "fake_periods"]) if df.loc[sid, "label"] == 1 else [] for sid in vids}
    res["AP"] = {f"AP@{th}": FU.temporal_ap(props, gts, th) for th in (0.5, 0.75, 0.9, 0.95)}
    res["AR"] = {f"AR@{n}": FU.average_recall(props, gts, n) for n in (50, 20, 10, 5)}
    timelines = {sid: (p, x) for sid, p, x in zip(vids, per_video, X)}
    return res, final, timelines


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def figures(out: Path, df, y, branch_scores: dict, type_auc: dict, timelines, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    figs = out / "figures"; figs.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor=SURFACE); style(ax)
    for name, s in branch_scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        auc = metrics.auc(y, s)
        ax.plot(fpr, tpr, color=SERIES[name], linewidth=2 if name != "Fusion" else 2.6, label=f"{name}  AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1, linestyle="--")
    ax.set_xlabel("False positive rate (real videos flagged as fake)", color=INK2)
    ax.set_ylabel("True positive rate (fakes caught)", color=INK2)
    ax.set_title("LAV-DF test: each branch vs. fusion", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    fig.tight_layout(); fig.savefig(figs / "roc_branches_vs_fusion.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor=SURFACE); style(ax)
    rows = list(TYPES)
    labels = {"face_only": "Only the face changed", "voice_only": "Only the voice changed", "both": "Face and voice changed"}
    offs = np.linspace(-0.24, 0.24, len(SERIES))
    for k, name in enumerate(SERIES):
        xs = [type_auc[r][name] for r in rows]
        ax.scatter(xs, np.arange(len(rows)) + offs[k], s=64, color=SERIES[name], edgecolor=SURFACE, linewidth=2,
                   label=name, zorder=3)
        for x, yy in zip(xs, np.arange(len(rows)) + offs[k]):
            ax.annotate(f"{x:.3f}", (x, yy), xytext=(7, -3), textcoords="offset points", fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([labels[r] for r in rows], color=INK)
    ax.set_xlim(0.45, 1.04); ax.invert_yaxis()
    ax.set_xlabel("AUC (real videos vs. this kind of fake)", color=INK2)
    ax.set_title("Which branch catches which fake", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.42), labelcolor=INK)
    fig.tight_layout(); fig.savefig(figs / "auc_by_fake_type.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(len(examples), 1, figsize=(8, 2.1 * len(examples)), facecolor=SURFACE, sharex=False)
    for ax, (sid, title) in zip(np.atleast_1d(axes), examples):
        style(ax)
        p, x = timelines[sid]
        t = (np.arange(len(p)) + 0.5) / FU.FPS
        if df.loc[sid, "label"] == 1:
            for s, e in json.loads(df.loc[sid, "fake_periods"]):
                ax.axvspan(s, e, color="#e34948", alpha=0.12, linewidth=0)
        for j, name in enumerate(["Voice", "Face", "Lip-sync"]):
            ax.plot(t, FU.sigmoid(x[:, j]), color=SERIES[name], linewidth=1.4, label=name)
        ax.plot(t, p, color=SERIES["Fusion"], linewidth=2.4, label="Fusion")
        ax.set_ylim(-0.03, 1.03); ax.set_ylabel("P(fake)", color=INK2)
        ax.set_title(f"{sid} - {title} (red band = true fake segment)", color=INK, loc="left", fontsize=10)
    np.atleast_1d(axes)[-1].set_xlabel("time (s)", color=INK2)
    np.atleast_1d(axes)[0].legend(frameon=False, ncol=4, loc="upper right", fontsize=8, labelcolor=INK)
    fig.tight_layout(); fig.savefig(figs / "example_timelines.png", dpi=180); plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lavdf-csv", required=True); ap.add_argument("--voice-dir", required=True)
    ap.add_argument("--face-pred", required=True); ap.add_argument("--lip-pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df, vframes, face_frames, lip_frames = load(a)
    y = df["label"].to_numpy()
    prob, pred, (vlr, vsc, vth) = video_level(df, a.folds, a.seed)
    branch = {"Voice": df["voice_max"].to_numpy(), "Face": df["face_temporal"].to_numpy(),
              "Lip-sync": df["lip_max"].to_numpy(), "Fusion": prob}
    results = {"test_videos": len(df), "video_level": {}, "by_fake_type_auc": {}}
    for name, s in branch.items():
        th = best_threshold(y, s) if name != "Fusion" else None
        results["video_level"][name] = {**metrics.summary(y, s),
                                        **classification(y, pred if name == "Fusion" else (s >= th).astype(int))}
    type_auc = {}
    for kind, q in TYPES.items():
        sub = pd.concat([df[df["label"] == 0], df.query(q)])
        idx = df.index.get_indexer(sub.index)
        type_auc[kind] = {name: metrics.auc(y[idx], s[idx]) for name, s in branch.items()}
    results["by_fake_type_auc"] = type_auc
    print(json.dumps({"video_level_auc": {k: v["auc"] for k, v in results["video_level"].items()},
                      "by_fake_type_auc": type_auc}, indent=1), flush=True)

    fres, flr, timelines = frame_level(df, vframes, face_frames, lip_frames, a.folds, a.seed)
    results["timeline"] = fres
    FU.save_model(out / "fusion_model.json", vlr, vsc, vth, flr)
    results["fusion_weights"] = json.loads((out / "fusion_model.json").read_text())
    (out / "results.json").write_text(json.dumps(results, indent=1))
    pd.DataFrame({"sample_id": df.index, "label": y, "fusion_prob": prob, "fusion_pred": pred,
                  **{k: df[k] for k in FU.VIDEO_FEATURES}}).to_csv(out / "test_scores.csv", index=False)

    pick = lambda q: df.query(q).sort_values("duration", ascending=False).index[0]
    examples = [(pick("video_fake==0 and audio_fake==1"), "voice changed"),
                (pick("video_fake==1 and audio_fake==0"), "face changed"),
                (pick("video_fake==1 and audio_fake==1"), "both changed"),
                (pick("label==0"), "real video")]
    figures(out, df, y, branch, type_auc, timelines, examples)
    print(json.dumps(fres, indent=1))
    print(f"saved results, model and figures in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
