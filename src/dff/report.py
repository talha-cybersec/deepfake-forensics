"""Figures and the downloadable PDF report for one analysed video."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

SERIES = {"Voice": "#2a78d6", "Face": "#eb6834", "Lip-sync": "#1baf7a", "Fusion": "#eda100"}
STATUS = {"FAKE": "#d03b3b", "REAL": "#0ca30c", "INCONCLUSIVE": "#fab219"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BRANCH_INFO = {"Voice": "AI-cloned / synthetic speech", "Face": "manipulated face pixels (swap, re-animation)",
               "Lip-sync": "lips not matching the speech"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)


def draw_timeline(ax, r, legend_below: float = -0.22):
    _style(ax)
    t = r.timeline_t
    for s, e, c in r.segments:
        ax.axvspan(s, e, color=STATUS["FAKE"], alpha=0.13, linewidth=0)
        ax.annotate(f"fake? {c:.0%}", ((s + e) / 2, 1.02), ha="center", fontsize=8, color=INK2,
                    annotation_clip=False)
    for name in ("Voice", "Face", "Lip-sync"):
        y = r.timeline[name]
        if np.isfinite(y).any():
            ax.plot(t, y, color=SERIES[name], linewidth=1.3, label=name)
    ax.plot(t, r.timeline["Fusion"], color=SERIES["Fusion"], linewidth=2.6, label="Combined")
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.set_ylim(-0.02, 1.08); ax.set_xlim(0, max(t[-1] if len(t) else 1, 1e-3))
    ax.set_xlabel("time (seconds)", color=INK2); ax.set_ylabel("probability of manipulation", color=INK2)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0, legend_below), labelcolor=INK)


def timeline_figure(r, figsize=(9, 3.2)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    draw_timeline(ax, r)
    fig.tight_layout()
    return fig


def segment_rows(r) -> list[list]:
    rows = []
    for s, e, c in r.segments:
        m = (r.timeline_t >= s) & (r.timeline_t < e)
        means = {k: float(np.nanmean(r.timeline[k][m])) for k in ("Voice", "Face", "Lip-sync")
                 if m.any() and np.isfinite(r.timeline[k][m]).any()}
        lead = max(means, key=means.get) if means else "-"
        rows.append([f"{s:.2f}", f"{e:.2f}", f"{e - s:.2f}", f"{c:.0%}", lead])
    return rows


def build_pdf(r, video_name: str, path: str | Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    path = Path(path)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")      # A4
        y = 0.95
        def line(text, size=10, color=INK, weight="normal", dy=0.028):
            nonlocal y
            fig.text(0.07, y, text, fontsize=size, color=color, weight=weight, va="top"); y -= dy
        line("Deepfake & AI-Voice Forensics Report", 17, weight="bold", dy=0.04)
        line(f"File: {video_name}", 10, INK2)
        line(f"Analysed: {dt.datetime.now():%Y-%m-%d %H:%M}   ·   duration {r.info.get('duration_s', 0):.1f} s   ·   "
             f"{r.info.get('fps', 0):.0f} fps   ·   analysis time {r.info.get('seconds_taken', 0):.0f} s", 9, INK2, dy=0.045)
        label = {"FAKE": "LIKELY MANIPULATED", "REAL": "NO MANIPULATION DETECTED", "INCONCLUSIVE": "INCONCLUSIVE"}[r.verdict]
        line(f"Verdict: {label}", 15, STATUS[r.verdict], "bold", dy=0.032)
        line(f"Probability of manipulation: {r.fake_probability:.1%}   (decision threshold {r.threshold:.1%})", 11, dy=0.045)
        line("Evidence from each detector", 12, weight="bold", dy=0.03)
        for k, v in r.branch_scores.items():
            line(f"   {k:<9} {('skipped' if v is None else f'{v:.1%}'):>8}    - checks for {BRANCH_INFO[k]}", 10)
        y -= 0.015
        line("Suspicious segments", 12, weight="bold", dy=0.03)
        rows = segment_rows(r)
        if rows:
            for s, e, d, c, lead in rows[:12]:
                line(f"   {s}s - {e}s  ({d}s)   confidence {c}   strongest evidence: {lead}", 10)
        else:
            line("   none found", 10, INK2)
        for n in r.notes:
            line(f"Note: {n}", 9, INK2)
        ax = fig.add_axes([0.09, 0.13, 0.84, 0.25])
        draw_timeline(ax, r, legend_below=-0.25)
        ax.set_title("Timeline (red bands = detected fake segments)", loc="left", fontsize=10, color=INK, pad=14)
        fig.text(0.07, 0.03, "Automated analysis with machine-learning models. Scores are probabilities, not proof; "
                 "review flagged segments manually.", fontsize=8, color=INK2)
        pdf.savefig(fig); plt.close(fig)

        if r.face_frames:
            n = len(r.face_frames)
            fig, axes = plt.subplots(2, n, figsize=(8.27, 4.6), facecolor="white")
            axes = np.atleast_2d(axes).reshape(2, n)
            for j, (t, rgb, heat, p) in enumerate(r.face_frames):
                axes[0, j].imshow(rgb); axes[1, j].imshow(heat)
                axes[0, j].set_title(f"t = {t:.1f}s\nP(fake) {p:.0%}", fontsize=9)
                for a in axes[:, j]:
                    a.axis("off")
            fig.suptitle("Most suspicious face frames (bottom: where the face model looked)", fontsize=11, x=0.07, ha="left")
            fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
    return path
