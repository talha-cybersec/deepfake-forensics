"""Download LAV-DF from Hugging Face (resumable) and unzip it into data/raw/LAV-DF.

Before running, once per person:
  1. Log in at huggingface.co, open https://huggingface.co/datasets/ControlNet/LAV-DF
     and accept the terms (access is instant, no waiting).
  2. Create a read token (Settings -> Access Tokens) and run:  hf auth login
     (older versions of huggingface_hub use:  huggingface-cli login)

    python scripts/download_lavdf.py --list      # see the files and sizes first
    python scripts/download_lavdf.py             # download + extract
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "ControlNet/LAV-DF"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/raw/LAV-DF"))
    ap.add_argument("--list", action="store_true", help="only list files and sizes")
    # --keep-zips keeps the downloaded archive (.zip/.tar) after extracting
    ap.add_argument("--keep-zips", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)

    info = HfApi().dataset_info(REPO, files_metadata=True)
    total = 0
    for s in info.siblings:
        size = s.size or 0
        total += size
        print(f"{size / 1e9:8.2f} GB  {s.rfilename}")
    print(f"{total / 1e9:8.2f} GB  total")
    if a.list:
        return

    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, repo_type="dataset", local_dir=str(out), max_workers=4)

    archives = sorted(list(out.rglob("*.zip")) + list(out.rglob("*.tar"))
                      + list(out.rglob("*.tar.gz")) + list(out.rglob("*.tgz")))
    for arc in archives:
        print(f"extracting {arc.name} ({arc.stat().st_size / 1e9:.1f} GB) ...", flush=True)
        if arc.suffix == ".zip":
            with zipfile.ZipFile(arc) as zf:
                zf.extractall(arc.parent)
        elif shutil.which("tar"):
            subprocess.run(["tar", "-xf", str(arc), "-C", str(arc.parent)], check=True)
        else:
            with tarfile.open(arc) as tf:
                tf.extractall(arc.parent, filter="data")
        if not a.keep_zips:
            arc.unlink()
    meta = sorted(out.rglob("metadata.json"), key=lambda m: len(m.parts))
    print(f"metadata.json: {meta[0] if meta else 'NOT FOUND'}")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
