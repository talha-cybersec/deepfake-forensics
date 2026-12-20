"""Figures and the downloadable PDF report for one analysed video."""
from __future__ import annotations

import datetime as dt
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SERIES = {"Voice": "#2a78d6", "Face": "#eb6834", "Lip-sync": "#1baf7a", "Fusion": "#eda100"}
STATUS = {"FAKE": "#d03b3b", "REAL": "#0ca30c", "INCONCLUSIVE": "#fab219"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BRANCH_INFO = {"Voice": "AI-cloned / synthetic speech", "Face": "manipulated face pixels (swap, re-animation)",
               "Lip-sync": "lips not matching the speech"}
PERSON = ["#6b4bd6", "#c2387d", "#2c9aa6", "#8a6d1f", "#4f7d2a", "#b5532d"]   # Person 1, 2, ... (fixed order)
OFFSCREEN, OVERLAP = "#9a9893", "#d9a441"

_LIGHT = {"INK": INK, "INK2": INK2, "GRID": GRID, "SURFACE": SURFACE, "SERIES": dict(SERIES)}
_DARK = {"INK": "#ececf1", "INK2": "#9b9ba8", "GRID": "#26262e", "SURFACE": "#111116",
         "SERIES": {"Voice": "#4ea1ff", "Face": "#ff8a4c", "Lip-sync": "#3ddc97", "Fusion": "#f5f5f7"}}


@contextmanager
def _palette(dark: bool):
    """Draw with the dark dashboard colours (app) or the light print colours (PDF)."""
    g = globals()
    old = {k: g[k] for k in _LIGHT}
    g.update(_DARK if dark else _LIGHT)
    try:
        yield
    finally:
        g.update(old)


def person_color(label: str) -> str:
    try:
        return PERSON[(int(label.split()[1]) - 1) % len(PERSON)]
    except (IndexError, ValueError):
        return OFFSCREEN


def draw_speakers(ax, r):
    """One lane under the timeline: who is speaking when (from the active-speaker check)."""
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_yticks([]); ax.tick_params(colors=INK2, labelsize=8)
    t_end = max(r.timeline_t[-1] if len(r.timeline_t) else 1, 1e-3)
    ax.set_xlim(0, t_end); ax.set_ylim(0, 1)
    seen = {}
    for s, e, text in r.speakers:
        if text.startswith("Person"):
            who = text.split(":")[0].replace(" speaking", "")
            c, hatch = person_color(who), "////" if "not match" in text else None
            lab = who if "not match" not in text else f"{who} (lips do not match)"
        elif text == "off-screen voice":
            c, hatch, lab = OFFSCREEN, None, "off-screen voice"
        else:
            c, hatch, lab = OVERLAP, None, "talking at once"
        h = ax.axvspan(s, e, 0.15, 0.85, color=c, alpha=0.9, linewidth=0, hatch=hatch)
        seen.setdefault(lab, h)
    ax.text(-0.01, 0.5, "who speaks", transform=ax.transAxes, ha="right", va="center", fontsize=8, color=INK2)
    if seen:
        ax.legend(seen.values(), seen.keys(), frameon=False, ncol=min(5, len(seen)), fontsize=7.5,
                  loc="upper left", bbox_to_anchor=(0, -0.35), labelcolor=INK)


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
    spans = []
    for s, e, c in sorted(r.segments):
        if spans and s <= spans[-1][1]:
            spans[-1] = [spans[-1][0], max(spans[-1][1], e), max(spans[-1][2], c)]
        else:
            spans.append([s, e, c])
    gap = 0.09 * max(t[-1] if len(t) else 1, 1e-3)
    last = -1e9
    for s, e, c in spans:
        ax.axvspan(s, e, color=STATUS["FAKE"], alpha=0.13 if SURFACE == _LIGHT["SURFACE"] else 0.28, linewidth=0)
        if (s + e) / 2 - last >= gap:
            ax.annotate(f"fake? {c:.0%}", ((s + e) / 2, 1.02), ha="center", fontsize=8, color=INK2,
                        annotation_clip=False)
            last = (s + e) / 2
    for name in ("Voice", "Face", "Lip-sync"):
        y = r.timeline[name]
        if np.isfinite(y).any():
            ax.plot(t, y, color=SERIES[name], linewidth=1.3, label=name)
    ax.plot(t, r.timeline["Fusion"], color=SERIES["Fusion"], linewidth=2.6, label="Combined")
    ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.set_ylim(-0.02, 1.08); ax.set_xlim(0, max(t[-1] if len(t) else 1, 1e-3))
    ax.set_xlabel("time (seconds)", color=INK2); ax.set_ylabel("probability of manipulation", color=INK2)
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0, legend_below), labelcolor=INK)


def timeline_figure(r, figsize=(9, 3.2), dark: bool = False):
    with _palette(dark):
        fig = _timeline_figure(r, figsize)
    if dark:
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is not None:
                for txt in leg.get_texts():
                    txt.set_color(_DARK["INK"])
    return fig


def _timeline_figure(r, figsize):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not getattr(r, "speakers", None):
        fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
        draw_timeline(ax, r)
        fig.tight_layout()
        return fig
    fig, (ax, lane) = plt.subplots(2, 1, figsize=(figsize[0], figsize[1] + 1.0), facecolor=SURFACE, sharex=True,
                                   gridspec_kw={"height_ratios": [5, 1], "hspace": 0.75})
    draw_timeline(ax, r, legend_below=-0.28)
    ax.set_xlabel("")
    draw_speakers(lane, r)
    lane.set_xlabel("time (seconds)", color=INK2)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.2)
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
        ax = fig.add_axes([0.09, 0.16, 0.84, 0.22])
        draw_timeline(ax, r, legend_below=-0.3)
        if getattr(r, "speakers", None):
            ax.set_xlabel("")
            draw_speakers(fig.add_axes([0.09, 0.075, 0.84, 0.03]), r)
        ax.set_title("Timeline (red bands = detected fake segments)", loc="left", fontsize=10, color=INK, pad=14)
        fig.text(0.07, 0.015, "Automated analysis with machine-learning models. Scores are probabilities, not proof; "
                 "review flagged segments manually.", fontsize=8, color=INK2)
        pdf.savefig(fig); plt.close(fig)

        people = getattr(r, "persons", [])
        if people:
            fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
            fig.text(0.07, 0.95, "People in the video", fontsize=15, weight="bold", va="top")
            fig.text(0.07, 0.92, "Every face is checked on its own. People are numbered from left to right.",
                     fontsize=9, color=INK2, va="top")
            rows = people[:8]
            for j, q in enumerate(rows):
                y0 = 0.86 - j * 0.1
                if q.get("thumb") is not None:
                    a = fig.add_axes([0.07, y0 - 0.075, 0.075, 0.075 * 8.27 / 11.69 * 1.41])
                    a.imshow(q["thumb"]); a.axis("off")
                face = "not checked (" + q["face_note"] + ")" if q["face_prob"] is None else f"{q['face_prob']:.1%}"
                fig.text(0.17, y0 - 0.005, q["label"], fontsize=12, weight="bold", color=person_color(q["label"]), va="top")
                fig.text(0.17, y0 - 0.03, f"Face manipulation: {face}    ·    face size {q['size_px']:.0f} px", fontsize=9.5, va="top")
                spk = (f"Speaking {q['speaking_s']:.1f} s" + (f", lips not matching {q['mismatch_s']:.1f} s" if q["mismatch_s"] else "")
                       if q["lip_checked"] else "Lips not compared (face too small or lip-sync skipped)")
                fig.text(0.17, y0 - 0.052, f"On screen {q['on_screen_s']:.1f} s ({q['first_s']:.1f}-{q['last_s']:.1f} s)    ·    {spk}",
                         fontsize=9.5, color=INK2, va="top")
            if len(people) > len(rows):
                fig.text(0.07, 0.86 - len(rows) * 0.1, f"... and {len(people) - len(rows)} more", fontsize=9, color=INK2)
            if r.speakers:
                y = min(0.86 - len(rows) * 0.1 - 0.03, 0.5)
                fig.text(0.07, y, "Who is speaking when", fontsize=12, weight="bold", va="top"); y -= 0.03
                for s_, e_, text in r.speakers[:20]:
                    fig.text(0.09, y, f"{s_:5.1f} - {e_:5.1f} s    {text}", fontsize=9.5, va="top", family="monospace"); y -= 0.02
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
