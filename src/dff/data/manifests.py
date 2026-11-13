"""Turn each raw dataset into one shared manifest format (a CSV, one row per media file).

Every later step (face extraction, audio features, training, evaluation) reads these
manifests, never the raw dataset folders, so all datasets look the same to the model code.

Columns
-------
dataset        lavdf | dfdc | itw | asvspoof19la
sample_id      unique within its dataset
path           file path relative to that dataset's root folder
modality       av (video with audio track) | audio
split          train | val | test | smoke  (smoke = tiny Kaggle sample, only for pipeline tests)
label          0 = real, 1 = fake (whole file, any manipulation)
video_fake     1/0 if the dataset says whether the *visual* track was manipulated, else -1
audio_fake     1/0 if the dataset says whether the *audio* track was manipulated, else -1
fake_periods   JSON list of [start_sec, end_sec] manipulated segments ("[]" = none or unknown)
group          leakage key: rows sharing a group must sit in the same split
               (a fake and the real video it was made from; or one speaker's clips)
duration       seconds, NaN when the dataset does not give it
source_attack  generator / attack id when the dataset gives one, else ""
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path

import pandas as pd

COLUMNS = [
    "dataset", "sample_id", "path", "modality", "split", "label",
    "video_fake", "audio_fake", "fake_periods", "group", "duration", "source_attack",
]


def _row(**kw) -> dict:
    row = {
        "video_fake": -1, "audio_fake": -1, "fake_periods": "[]",
        "duration": math.nan, "source_attack": "",
    }
    row.update(kw)
    return row


def _find(root: Path, name: str) -> Path | None:
    """Find a file by name at root or a few levels below (zips often add an extra folder)."""
    direct = root / name
    if direct.exists():
        return direct
    hits = sorted(root.glob(f"**/{name}"), key=lambda p: len(p.parts))
    return hits[0] if hits else None


def hash_split(key: str, val: float = 0.15, test: float = 0.15, seed: str = "dff") -> str:
    """Deterministic split from a group key: the same group always lands in the same split."""
    u = int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if u < test:
        return "test"
    if u < test + val:
        return "val"
    return "train"


# --------------------------------------------------------------------------------------
# LAV-DF  (audio-visual, segment-level labels, official identity-disjoint splits)
# --------------------------------------------------------------------------------------
def parse_lavdf(root: Path) -> pd.DataFrame:
    meta = _find(root, "metadata.json")
    if meta is None:
        raise FileNotFoundError(f"LAV-DF metadata.json not found under {root}")
    base = meta.parent
    items = json.loads(meta.read_text())
    rows = []
    for it in items:
        file = it["file"]
        periods = it.get("fake_periods") or []
        n_fakes = it.get("n_fakes", len(periods))
        split = it.get("split") or file.split("/")[0]
        split = {"dev": "val"}.get(split, split)
        rows.append(_row(
            dataset="lavdf",
            sample_id=re.sub(r"\.\w+$", "", file).replace("/", "_"),
            path=str((base / file).relative_to(root)),
            modality="av",
            split=split,
            label=int(n_fakes > 0),
            video_fake=int(bool(it["modify_video"])) if "modify_video" in it else -1,
            audio_fake=int(bool(it["modify_audio"])) if "modify_audio" in it else -1,
            fake_periods=json.dumps(periods),
            group=it.get("original") or file,
            duration=float(it["duration"]) if it.get("duration") is not None else math.nan,
        ))
    return pd.DataFrame(rows, columns=COLUMNS)


# --------------------------------------------------------------------------------------
# DFDC  (video-level FAKE/REAL labels, 50 training parts, each with its own metadata.json)
# --------------------------------------------------------------------------------------
_PART_RE = re.compile(r"dfdc_train_part_(\d+)$")


def parse_dfdc(root: Path, val_parts: int = 1, test_parts: int = 1) -> pd.DataFrame:
    """Hold out whole parts for val/test (the last downloaded parts).

    Holding out whole parts is the usual DFDC practice: it keeps a fake and its source
    real video together and reduces actor overlap between splits. With fewer than
    val_parts + test_parts + 1 parts we fall back to a group-hash split instead.
    """
    meta_files = sorted(root.glob("**/metadata.json"))
    if not meta_files:
        raise FileNotFoundError(f"No DFDC metadata.json found under {root}")

    parts, smoke = [], []
    for m in meta_files:
        match = _PART_RE.search(m.parent.name)
        (parts if match else smoke).append((int(match.group(1)) if match else -1, m))
    parts.sort()

    use_part_split = len(parts) >= val_parts + test_parts + 1
    part_split: dict[int, str] = {}
    if use_part_split:
        nums = [n for n, _ in parts]
        for n in nums[len(nums) - test_parts:]:
            part_split[n] = "test"
        for n in nums[len(nums) - test_parts - val_parts: len(nums) - test_parts]:
            part_split[n] = "val"

    rows = []
    for num, m in parts + smoke:
        meta = json.loads(m.read_text())
        for fname, info in meta.items():
            label = int(str(info.get("label", "")).upper() == "FAKE")
            group = info.get("original") or fname
            if num == -1:
                split = "smoke"
            elif use_part_split:
                split = part_split.get(num, "train")
            else:
                split = hash_split(f"dfdc:{group}")
            rows.append(_row(
                dataset="dfdc",
                sample_id=f"p{num}_{Path(fname).stem}" if num >= 0 else f"smoke_{Path(fname).stem}",
                path=str((m.parent / fname).relative_to(root)),
                modality="av",
                split=split,
                label=label,
                # DFDC only says FAKE/REAL for the whole clip; some fakes are audio-only swaps,
                # so we do not claim which track was manipulated.
                group=f"p{num}:{group}",
            ))
    return pd.DataFrame(rows, columns=COLUMNS)


# --------------------------------------------------------------------------------------
# In-the-Wild  (audio, 58 public figures, real + deepfake clips per speaker)
# --------------------------------------------------------------------------------------
def parse_itw(root: Path, val: float = 0.15, test: float = 0.15, seed: int = 42,
              probe_durations: bool = False) -> pd.DataFrame:
    """Speaker-disjoint split. A random file-level split would put the same voice in
    train and test, and the model would learn speakers instead of fakes."""
    meta = _find(root, "meta.csv")
    if meta is None:
        raise FileNotFoundError(f"In-the-Wild meta.csv not found under {root}")
    df = pd.read_csv(meta)
    df.columns = [c.strip().lower() for c in df.columns]
    base = meta.parent

    speakers = sorted(df["speaker"].unique())
    random.Random(seed).shuffle(speakers)
    counts = df["speaker"].value_counts()
    total = len(df)
    spk_split, n_test, n_val = {}, 0, 0
    for s in speakers:
        if n_test < test * total:
            spk_split[s], n_test = "test", n_test + counts[s]
        elif n_val < val * total:
            spk_split[s], n_val = "val", n_val + counts[s]
        else:
            spk_split[s] = "train"

    if probe_durations:
        import soundfile as sf

    rows = []
    for r in df.itertuples(index=False):
        lab = str(r.label).lower()
        label = 1 if "spoof" in lab or "fake" in lab else 0
        dur = math.nan
        if probe_durations:
            try:
                dur = sf.info(str(base / r.file)).duration
            except Exception:
                pass
        rows.append(_row(
            dataset="itw",
            sample_id=Path(r.file).stem,
            path=str((base / r.file).relative_to(root)),
            modality="audio",
            split=spk_split[r.speaker],
            label=label,
            audio_fake=label,
            group=f"spk:{r.speaker}",
            duration=dur,
        ))
    return pd.DataFrame(rows, columns=COLUMNS)


# --------------------------------------------------------------------------------------
# ASVspoof 2019 LA  (audio, 19 known TTS/VC attacks, official train/dev/eval protocols)
# --------------------------------------------------------------------------------------
def parse_asvspoof19la(root: Path) -> pd.DataFrame:
    split_map = {"train": ("train.trn", "train"), "dev": ("dev.trl", "val"), "eval": ("eval.trl", "test")}
    rows = []
    for part, (suffix, split) in split_map.items():
        proto = _find(root, f"ASVspoof2019.LA.cm.{suffix}.txt")
        if proto is None:
            continue
        la_root = proto.parent.parent  # .../LA
        for line in proto.read_text().splitlines():
            f = line.split()
            if len(f) < 5:
                continue
            spk, utt, _, attack, key = f[:5]
            label = int(key != "bonafide")
            audio = la_root / f"ASVspoof2019_LA_{part}" / "flac" / f"{utt}.flac"
            rows.append(_row(
                dataset="asvspoof19la",
                sample_id=utt,
                path=str(audio.relative_to(root)),
                modality="audio",
                split=split,
                label=label,
                audio_fake=label,
                group=f"spk:{spk}",
                source_attack="" if attack == "-" else attack,
            ))
    if not rows:
        raise FileNotFoundError(f"No ASVspoof 2019 LA protocol files found under {root}")
    return pd.DataFrame(rows, columns=COLUMNS)


def balanced_subset(df: pd.DataFrame, per_class: int, seed: int = 0) -> pd.DataFrame:
    """Reproducible subset: up to per_class real + per_class fake rows (0 = keep all).

    Every step that works on "the LAV-DF subset" (faces, audio, training) calls this with
    the same arguments, so they all pick exactly the same videos.
    """
    if per_class <= 0:
        return df
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sort_values("sample_id")


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def leakage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Groups that appear in more than one split (should be empty, except where a dataset's
    official protocol defines the split, e.g. ASVspoof dev/eval speakers)."""
    g = df[df["split"] != "smoke"].groupby("group")["split"].nunique()
    bad = g[g > 1].index
    return df[df["group"].isin(bad)]


def missing_files(df: pd.DataFrame, root: Path) -> list[str]:
    return [p for p in df["path"] if not (root / p).exists()]


def summarize(df: pd.DataFrame) -> str:
    lines = []
    tab = df.pivot_table(index="split", columns="label", values="sample_id",
                         aggfunc="count", fill_value=0)
    tab = tab.rename(columns={0: "real", 1: "fake"})
    tab["total"] = tab.sum(axis=1)
    tab["fake_%"] = (100 * tab.get("fake", 0) / tab["total"]).round(1)
    lines.append(tab.to_string())
    if (df["video_fake"] >= 0).any() or (df["audio_fake"] >= 0).any():
        fakes = df[df["label"] == 1]
        combo = fakes.groupby(["video_fake", "audio_fake"]).size()
        lines.append("fake types (video_fake, audio_fake; -1 = not given):")
        lines.append(combo.to_string())
    if df["duration"].notna().any():
        d = df["duration"].dropna()
        lines.append(f"duration s: mean {d.mean():.2f}  min {d.min():.2f}  max {d.max():.2f}  "
                     f"total {d.sum() / 3600:.1f} h")
    lines.append(f"groups: {df['group'].nunique()}")
    return "\n".join(lines)
