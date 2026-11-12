"""Build data/manifests/<dataset>.csv for every dataset that is present, and print a summary.

    python scripts/build_manifests.py                    # all datasets found
    python scripts/build_manifests.py --only itw lavdf   # some of them
    python scripts/build_manifests.py --check-files      # also confirm every file exists
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff.data import manifests as M  # noqa: E402

PARSERS = {
    "lavdf": lambda root, a: M.parse_lavdf(root),
    "dfdc": lambda root, a: M.parse_dfdc(root, a.dfdc_val_parts, a.dfdc_test_parts),
    "itw": lambda root, a: M.parse_itw(root, probe_durations=a.probe_durations),
    "asvspoof19la": lambda root, a: M.parse_asvspoof19la(root),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/paths.yaml"))
    ap.add_argument("--only", nargs="*", choices=list(PARSERS), help="datasets to build")
    ap.add_argument("--check-files", action="store_true", help="verify every listed file exists")
    ap.add_argument("--probe-durations", action="store_true", help="read audio durations (ITW)")
    ap.add_argument("--dfdc-val-parts", type=int, default=1)
    ap.add_argument("--dfdc-test-parts", type=int, default=1)
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    out_dir = ROOT / cfg["manifests"]
    out_dir.mkdir(parents=True, exist_ok=True)

    status = 0
    for name in a.only or PARSERS:
        root = ROOT / cfg["datasets"][name]
        print(f"\n=== {name}  ({root})")
        if not root.exists():
            print("  not downloaded yet, skipping")
            continue
        try:
            df = PARSERS[name](root, a)
        except FileNotFoundError as e:
            print(f"  ERROR: {e}")
            status = 1
            continue

        out = out_dir / f"{name}.csv"
        df.to_csv(out, index=False)
        print(f"  wrote {len(df):,} rows -> {out.relative_to(ROOT)}")
        print("  " + M.summarize(df).replace("\n", "\n  "))

        leak = M.leakage_report(df)
        if len(leak) and name != "asvspoof19la":
            print(f"  WARNING: {leak['group'].nunique()} groups span more than one split")
            status = 1
        else:
            print("  leakage check: OK (no group crosses splits)")

        if a.check_files:
            miss = M.missing_files(df, root)
            print(f"  missing files: {len(miss)}" + (f"  e.g. {miss[:3]}" if miss else ""))
            status |= int(bool(miss))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
