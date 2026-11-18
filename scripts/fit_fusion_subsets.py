"""Fit a clip-level fusion model for every combination of detectors (voice, face, lip-sync).

When the app skips a detector (no face, face too small, no speech ...) it must not pretend
that detector said 50%; it uses the model fitted on exactly the detectors that ran.
Fitted on the LAV-DF test scores written by run_fusion.py (test_scores.csv); the reported
AUC/EER per subset are 5-fold cross-validated.

    python scripts/fit_fusion_subsets.py --scores models/test_scores.csv --fusion models/fusion_model.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dff import fusion as FU  # noqa: E402
from dff import metrics  # noqa: E402


def best_threshold(y, p) -> float:
    best, bt = -1, 0.5
    for t in np.unique(np.round(p, 3)):
        yp = p >= t
        ba = 0.5 * (yp[y == 1].mean() + (~yp[y == 0]).mean())
        if ba > best:
            best, bt = ba, float(t)
    return bt


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--fusion", required=True, help="fusion_model.json to extend (edited in place)")
    a = ap.parse_args()

    df = pd.read_csv(a.scores)
    y = df["label"].to_numpy()
    d = json.loads(Path(a.fusion).read_text())
    d["subsets"] = {}
    for r in (1, 2, 3):
        for combo in itertools.combinations(("voice", "face", "lip"), r):
            feats = sum((FU.BRANCH_FEATURES[b] for b in combo), [])
            X = FU.logit(df[feats].to_numpy())
            cv = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
                sc = StandardScaler().fit(X[tr])
                cv[te] = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
            sc = StandardScaler().fit(X)
            lr = LogisticRegression(max_iter=2000).fit(sc.transform(X), y)
            key = FU.subset_key(combo)
            d["subsets"][key] = {"features": feats, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                                 "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                                 "threshold": best_threshold(y, lr.predict_proba(sc.transform(X))[:, 1]),
                                 "cv": metrics.summary(y, cv)}
            m = d["subsets"][key]["cv"]
            print(f"{key:16s} AUC {m['auc']:.4f}  EER {m['eer']:.4f}  threshold {d['subsets'][key]['threshold']:.3f}")
    Path(a.fusion).write_text(json.dumps(d, indent=1))
    print(f"saved {len(d['subsets'])} subset models into {a.fusion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
