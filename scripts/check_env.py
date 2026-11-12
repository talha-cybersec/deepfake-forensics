"""Print what this machine can do for the project. Paste the output back in the chat.

    python scripts/check_env.py
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ram_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except ImportError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def main() -> None:
    print(f"OS        : {platform.platform()}")
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor) <= (3, 12)
    print(f"Python    : {platform.python_version()}" + ("" if ok else "   <-- use 3.10, 3.11 or 3.12"))
    print(f"CPU cores : {os.cpu_count()}")
    r = ram_gb()
    print(f"RAM       : {r:.1f} GB" if r else "RAM       : unknown")

    total, used, free = shutil.disk_usage(ROOT)
    print(f"Disk free : {free / 1e9:.0f} GB (on the drive holding this project)")

    ff = shutil.which("ffmpeg")
    if ff:
        first = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()
        print(f"ffmpeg    : {first[0] if first else ff}")
    else:
        print("ffmpeg    : NOT FOUND  <-- needed to pull audio out of videos")

    vram = 0.0
    try:
        import torch
        print(f"torch     : {torch.__version__}  (CUDA build: {torch.version.cuda})")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                vram = max(vram, p.total_memory / 1e9)
                print(f"GPU {i}     : {p.name}  {p.total_memory / 1e9:.1f} GB  "
                      f"compute {p.major}.{p.minor}  bf16={torch.cuda.is_bf16_supported()}")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("GPU       : Apple MPS (works, but training will be slow)")
        else:
            print("GPU       : none visible to PyTorch")
    except ImportError:
        print("torch     : not installed yet")

    print("\nVerdict:")
    if vram >= 16:
        print("  Strong enough to train every model here locally.")
    elif vram >= 8:
        print("  Fine for training with mixed precision and small batches; "
              "large backbones may need Kaggle/Colab.")
    elif vram > 0:
        print("  Small GPU: use it for preprocessing and the demo app; train on Kaggle/Colab.")
    else:
        print("  No usable GPU: preprocess here if the disk is big, train on Kaggle/Colab.")
    if free / 1e9 < 150:
        print("  Disk under 150 GB: download DFDC one part at a time and delete each zip "
              "after face extraction.")


if __name__ == "__main__":
    main()
