"""Deepfake & AI-Voice Forensics Detector - web app.

    python app/app.py                 # then open http://127.0.0.1:7860
    python app/app.py --models D:/dff-models --share

Upload a video -> verdict, confidence, per-detector evidence, timeline of fake segments,
face heatmaps, and a downloadable PDF report.
"""
from __future__ import annotations

import argparse
import html
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402

from dff.pipeline import Analyzer  # noqa: E402
from dff.report import BRANCH_INFO, SERIES, STATUS, build_pdf, segment_rows, timeline_figure  # noqa: E402

ANALYZER: Analyzer | None = None

CSS = """
.verdict {border-radius: 14px; padding: 18px 22px; color: #fff;}
.verdict h2 {margin: 0 0 4px 0; font-size: 28px; color: inherit;}
.verdict p {margin: 0; font-size: 15px; color: inherit; opacity: .95;}
.branch {display: grid; grid-template-columns: 92px 1fr 64px; gap: 10px; align-items: center; margin: 8px 0;}
.branch .track {background: var(--block-border-color); border-radius: 6px; height: 12px; overflow: hidden;}
.branch .fill {height: 12px; border-radius: 6px;}
.branch small {grid-column: 2 / 4; margin-top: -6px; opacity: .75;}
"""


def verdict_html(r) -> str:
    icon = {"FAKE": "✖", "REAL": "✔", "INCONCLUSIVE": "?"}[r.verdict]
    title = {"FAKE": "Likely MANIPULATED", "REAL": "No manipulation detected", "INCONCLUSIVE": "Inconclusive"}[r.verdict]
    ink = "#0b0b0b" if r.verdict == "INCONCLUSIVE" else "#ffffff"
    segs = f"{len(r.segments)} suspicious segment(s) found" if r.segments else "no suspicious segment found"
    notes = "".join(f"<p>⚠ {html.escape(n)}</p>" for n in r.notes)
    return (f"<div class='verdict' style='background:{STATUS[r.verdict]};color:{ink}'>"
            f"<h2>{icon} {title}</h2><p>Probability of manipulation: <b>{r.fake_probability:.1%}</b> "
            f"(threshold {r.threshold:.0%}) · {segs} · analysed {r.info['duration_s']:.1f} s of video in "
            f"{r.info['seconds_taken']:.0f} s</p>{notes}</div>")


def branches_html(r) -> str:
    rows = []
    for name, v in r.branch_scores.items():
        if v is None:
            bar, val = "", "skipped"
        else:
            bar, val = f"<div class='fill' style='width:{v * 100:.1f}%;background:{SERIES[name]}'></div>", f"{v:.0%}"
        rows.append(f"<div class='branch'><b>{name}</b><div class='track'>{bar}</div><span>{val}</span>"
                    f"<small>checks for {BRANCH_INFO[name]}</small></div>")
    return "<div>" + "".join(rows) + "</div>"


def analyze(video_path, max_seconds, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Please upload a video first.")
    r = ANALYZER.analyze(video_path, progress=lambda f, m: progress(f, desc=m), max_seconds=float(max_seconds))
    fig = timeline_figure(r)
    gallery = []
    for t, rgb, heat, p in r.face_frames:
        gallery += [(rgb, f"t={t:.1f}s · P(fake) {p:.0%}"), (heat, f"t={t:.1f}s · where the model looked")]
    out_pdf = Path(tempfile.mkdtemp()) / f"forensics_report_{Path(video_path).stem}.pdf"
    build_pdf(r, Path(video_path).name, out_pdf)
    rows = segment_rows(r) or [["-", "-", "-", "-", "no suspicious segment"]]
    return verdict_html(r), branches_html(r), fig, rows, gallery, str(out_pdf)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Deepfake & AI-Voice Forensics Detector") as ui:
        gr.Markdown("# Deepfake & AI-Voice Forensics Detector\n"
                    "Upload a video. Three detectors check it — **face** (manipulated pixels), "
                    "**voice** (AI-cloned speech) and **lip-sync** (lips vs. speech) — and their evidence is "
                    "combined into one verdict with a timeline of the suspicious seconds.")
        with gr.Row():
            with gr.Column(scale=4):
                video = gr.Video(label="Video to analyse", sources=["upload"])
                max_seconds = gr.Slider(10, 300, value=60, step=10, label="Seconds to analyse (from the start)",
                                        info="Longer = slower on a laptop CPU (about 1 min per 60 s of video)")
                run = gr.Button("Analyse video", variant="primary", size="lg")
            with gr.Column(scale=6):
                verdict = gr.HTML()
                branches = gr.HTML()
        timeline = gr.Plot(label="Timeline: probability of manipulation over time")
        with gr.Row():
            segments = gr.Dataframe(headers=["start (s)", "end (s)", "length (s)", "confidence", "strongest evidence"],
                                    label="Suspicious segments", interactive=False)
            report = gr.File(label="Download PDF report")
        gallery = gr.Gallery(label="Most suspicious face frames and model heatmaps", columns=4, height=330)
        run.click(analyze, inputs=[video, max_seconds], outputs=[verdict, branches, timeline, segments, gallery, report])
        gr.Markdown("<small>Scores are probabilities from machine-learning models, not proof. "
                    "Models: XLS-R voice detector, EfficientNet-B4 + temporal transformer face detector, "
                    "audio-visual lip-sync network, logistic fusion.</small>")
    return ui


def main():
    global ANALYZER
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get("DFF_MODELS", str(ROOT / "models")))
    ap.add_argument("--device", default=None, help="cpu or cuda (default: automatic)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public link")
    a = ap.parse_args()
    print(f"loading models from {a.models} ...")
    ANALYZER = Analyzer(a.models, device=a.device)
    print("models loaded")
    build_ui().queue().launch(server_port=a.port, share=a.share, inbrowser=True, css=CSS)


if __name__ == "__main__":
    main()
