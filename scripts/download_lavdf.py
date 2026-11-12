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
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "ControlNet/LAV-DF"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/raw/LAV-DF"))
    ap.add_argument("--list", action="store_true", help="only list files and sizes")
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

    for z in sorted(out.rglob("*.zip")):
        print(f"extracting {z.name} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent)
        if not a.keep_zips:
            z.unlink()
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
