"""Rebuild models/voice.pt from models/voice_parts/ (GitHub does not accept files over 100 MB)."""
from __future__ import annotations

import hashlib
from pathlib import Path


def expected_sha256(model_dir: Path, name: str) -> str | None:
    sums = model_dir / "SHA256SUMS.txt"
    if sums.exists():
        for line in sums.read_text().splitlines():
            digest, _, fname = line.partition("  ")
            if fname.strip() == name:
                return digest.strip()
    return None


def ensure_voice(model_dir: str | Path) -> Path:
    d = Path(model_dir)
    target = d / "voice.pt"
    parts = sorted((d / "voice_parts").glob("voice.pt.*"))
    if target.exists() or not parts:
        return target
    print(f"first start: joining {len(parts)} parts into {target} ...")
    tmp = d / "voice.pt.tmp"
    digest = hashlib.sha256()
    with open(tmp, "wb") as out:
        for part in parts:
            with open(part, "rb") as f:
                while chunk := f.read(1 << 24):
                    digest.update(chunk)
                    out.write(chunk)
    want = expected_sha256(d, "voice.pt")
    if want and digest.hexdigest() != want:
        tmp.unlink()
        raise RuntimeError("models/voice_parts is incomplete or damaged; download the project again")
    tmp.replace(target)
    return target
