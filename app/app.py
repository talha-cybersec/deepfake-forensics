"""Deepfake & AI-Voice Forensics Detector - web app.

    python app/app.py                 # then open http://127.0.0.1:7860
    python app/app.py --models D:/dff-models --share

Upload a video -> verdict, confidence, per-detector evidence, timeline of fake segments,
face heatmaps, and a downloadable PDF report.
"""
from __future__ import annotations

import argparse
import base64
import html
import math
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402

from dff.pipeline import Analyzer  # noqa: E402
from dff.report import BRANCH_INFO, build_pdf, person_color, segment_rows, timeline_figure  # noqa: E402

ANALYZER: Analyzer | None = None

THEMES = ["Crimson", "Cyber", "Light"]

DETECTOR = {
    "Face": {"color": "#ff8a4c", "icon": "◉", "what": "Edited or swapped face pixels"},
    "Voice": {"color": "#4ea1ff", "icon": "◖◗", "what": "AI-cloned or synthetic speech"},
    "Lip-sync": {"color": "#3ddc97", "icon": "≋", "what": "Lips that don't match the voice"},
}

LOGO = """<svg viewBox="0 0 64 64" width="46" height="46" aria-hidden="true">
<rect x="2" y="2" width="60" height="60" rx="14" fill="var(--dff-logo-bg)" stroke="var(--dff-accent)" stroke-width="2"/>
<circle cx="28" cy="27" r="14" fill="none" stroke="var(--dff-ink)" stroke-width="4"/>
<line x1="38" y1="37" x2="51" y2="50" stroke="var(--dff-accent)" stroke-width="6" stroke-linecap="round"/>
<polyline points="17,27 21,27 24,20 28,34 32,22 35,30 39,27" fill="none" stroke="var(--dff-accent)"
 stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/></svg>"""

CSS = """
:root, .gradio-container {
  --dff-accent: #e11d2e; --dff-accent-2: #ff4d5e; --dff-accent-soft: rgba(225,29,46,.14);
  --dff-bg: #07070a; --dff-panel: #111116; --dff-panel-2: #17171d; --dff-line: #26262e;
  --dff-ink: #f3f3f6; --dff-ink-2: #a2a2ae; --dff-logo-bg: #120508;
  --dff-real: #22c55e; --dff-fake: #ff2d3d; --dff-unsure: #f5a524;
  --dff-glow: 0 0 0 1px rgba(225,29,46,.35), 0 10px 40px -12px rgba(225,29,46,.45);
}
body[data-dff="cyber"] .gradio-container {
  --dff-accent: #06b6d4; --dff-accent-2: #22d3ee; --dff-accent-soft: rgba(6,182,212,.14);
  --dff-bg: #050a10; --dff-panel: #0c141c; --dff-panel-2: #111c26; --dff-line: #1c2b38;
  --dff-logo-bg: #04121a; --dff-glow: 0 0 0 1px rgba(34,211,238,.35), 0 10px 40px -12px rgba(34,211,238,.4);
  --button-primary-background-fill: linear-gradient(90deg, #0e7490, #06b6d4) !important;
  --button-primary-background-fill-hover: linear-gradient(90deg, #0891b2, #22d3ee) !important;
  --color-accent: #06b6d4 !important; --slider-color: #06b6d4 !important;
  --body-background-fill: #050a10 !important; --block-background-fill: #0c141c !important;
  --block-border-color: #1c2b38 !important; --border-color-primary: #1c2b38 !important;
  --background-fill-secondary: #111c26 !important; --background-fill-primary: #0c141c !important;
}
body[data-dff="light"] .gradio-container {
  --dff-bg: #f6f6f8; --dff-panel: #ffffff; --dff-panel-2: #f3f3f6; --dff-line: #e3e3e8;
  --dff-ink: #111114; --dff-ink-2: #5d5d68; --dff-logo-bg: #fff1f2;
  --dff-glow: 0 0 0 1px rgba(225,29,46,.25), 0 10px 30px -14px rgba(225,29,46,.35);
}
.gradio-container {background: var(--dff-bg) !important; max-width: 1360px !important;}
body {background: var(--dff-bg) !important;}
footer {display: none !important;}

/* header */
.dff-head {display: flex; align-items: center; gap: 16px; padding: 18px 22px; border-radius: 18px;
  background: radial-gradient(1200px 200px at 0% 0%, var(--dff-accent-soft), transparent 60%),
              linear-gradient(180deg, var(--dff-panel-2), var(--dff-panel));
  border: 1px solid var(--dff-line); position: relative; overflow: hidden;}
.dff-head::after {content: ""; position: absolute; inset: 0; pointer-events: none;
  background: repeating-linear-gradient(0deg, transparent 0 3px, rgba(255,255,255,.018) 3px 4px);}
.dff-head h1 {margin: 0; font-family: Bahnschrift, "Segoe UI", system-ui, sans-serif; letter-spacing: .06em;
  font-size: 26px; font-weight: 700; color: var(--dff-ink); text-transform: uppercase;}
.dff-head h1 span {color: var(--dff-accent);}
.dff-head p {margin: 2px 0 0 0; color: var(--dff-ink-2); font-size: 13.5px;}
.dff-chips {margin-left: auto; display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end;}
.dff-chip {font-size: 11.5px; letter-spacing: .04em; padding: 5px 10px; border-radius: 999px;
  border: 1px solid var(--dff-line); color: var(--dff-ink-2); background: var(--dff-panel); white-space: nowrap;}
.dff-chip b {color: var(--dff-accent);}
.dff-dot {display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--dff-real);
  margin-right: 6px; box-shadow: 0 0 8px var(--dff-real); animation: dffpulse 1.8s infinite;}
@keyframes dffpulse {50% {opacity: .35;}}

#dff-theme-col {justify-content: center; background: transparent !important; border: none !important;}
#dff-theme, #dff-theme > div {background: transparent !important; border: none !important; padding: 0 !important;}
#dff-theme label {border-radius: 10px !important; border: 1px solid var(--dff-line) !important;
  background: var(--dff-panel) !important; font-size: 13px !important;}
#dff-theme label.selected, #dff-theme label:has(input:checked) {border-color: var(--dff-accent) !important;
  box-shadow: 0 0 0 1px var(--dff-accent) inset;}
#dff-run {font-family: Bahnschrift, "Segoe UI", sans-serif; letter-spacing: .08em; text-transform: uppercase;
  font-size: 16px !important; min-height: 52px; box-shadow: var(--dff-glow);}

.dff-section {font-family: Bahnschrift, "Segoe UI", sans-serif; text-transform: uppercase; letter-spacing: .12em;
  font-size: 12px; color: var(--dff-ink-2); margin: 4px 0 10px 2px; display: flex; align-items: center; gap: 8px;}
.dff-section::before {content: ""; width: 14px; height: 2px; background: var(--dff-accent); display: inline-block;}

/* verdict */
.dff-verdict {display: grid; grid-template-columns: 150px 1fr; gap: 22px; align-items: center; padding: 20px 22px;
  border-radius: 18px; background: linear-gradient(135deg, var(--dff-panel-2), var(--dff-panel));
  border: 1px solid var(--dff-line); position: relative; overflow: hidden;}
.dff-verdict.fake {border-color: rgba(255,45,61,.55); box-shadow: 0 0 0 1px rgba(255,45,61,.25),
  0 18px 60px -20px rgba(255,45,61,.6);}
.dff-verdict.real {border-color: rgba(34,197,94,.45); box-shadow: 0 18px 60px -24px rgba(34,197,94,.45);}
.dff-verdict.unsure {border-color: rgba(245,165,36,.5);}
.dff-verdict .tag {display: inline-block; font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
  padding: 4px 10px; border-radius: 6px; font-weight: 700; margin-bottom: 6px;}
.dff-verdict h2 {margin: 0; font-family: Bahnschrift, "Segoe UI", sans-serif; font-size: 30px; line-height: 1.1;
  color: var(--dff-ink); letter-spacing: .02em;}
.dff-verdict .sub {margin: 6px 0 12px 0; color: var(--dff-ink-2); font-size: 14px;}
.dff-stats {display: flex; flex-wrap: wrap; gap: 8px;}
.dff-stat {background: var(--dff-bg); border: 1px solid var(--dff-line); border-radius: 10px; padding: 7px 11px;
  font-size: 12px; color: var(--dff-ink-2);}
.dff-stat b {display: block; color: var(--dff-ink); font-size: 16px; font-family: Bahnschrift, "Segoe UI", sans-serif;}
.dff-notes {grid-column: 1 / 3; display: flex; flex-direction: column; gap: 6px; margin-top: 2px;}
.dff-note {font-size: 13px; color: var(--dff-ink); background: var(--dff-bg); border-left: 3px solid var(--dff-unsure);
  padding: 8px 12px; border-radius: 0 8px 8px 0;}
.dff-note.alert {border-left-color: var(--dff-fake);}
.dff-gauge text {font-family: Bahnschrift, "Segoe UI", sans-serif;}

/* idle state */
.dff-idle {padding: 34px 24px; border-radius: 18px; border: 1px dashed var(--dff-line); text-align: center;
  background: linear-gradient(180deg, var(--dff-panel), var(--dff-bg)); color: var(--dff-ink-2); position: relative;
  overflow: hidden;}
.dff-idle h3 {margin: 10px 0 4px 0; color: var(--dff-ink); font-family: Bahnschrift, "Segoe UI", sans-serif;
  letter-spacing: .08em; text-transform: uppercase; font-size: 18px;}
.dff-idle .scan {position: absolute; left: 0; right: 0; height: 2px; top: 0;
  background: linear-gradient(90deg, transparent, var(--dff-accent), transparent); animation: dffscan 2.6s linear infinite;
  box-shadow: 0 0 14px var(--dff-accent);}
@keyframes dffscan {0% {top: 0;} 100% {top: 100%;}}
.dff-steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 18px; text-align: left;}
.dff-steps div {background: var(--dff-panel-2); border: 1px solid var(--dff-line); border-radius: 12px; padding: 10px 12px;
  font-size: 12.5px;}
.dff-steps b {display: block; color: var(--dff-ink); font-size: 13.5px; margin-bottom: 2px;}

/* detector cards */
.dff-dets {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px;}
.dff-det {background: var(--dff-panel); border: 1px solid var(--dff-line); border-radius: 16px; padding: 14px 16px;
  position: relative; overflow: hidden;}
.dff-det::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 3px; background: var(--c);}
.dff-det.hot {border-color: rgba(255,45,61,.55); box-shadow: 0 10px 34px -18px rgba(255,45,61,.7);}
.dff-det .top {display: flex; justify-content: space-between; align-items: baseline;}
.dff-det .name {font-family: Bahnschrift, "Segoe UI", sans-serif; letter-spacing: .1em; text-transform: uppercase;
  font-size: 12.5px; color: var(--dff-ink-2);}
.dff-det .name i {font-style: normal; color: var(--c); margin-right: 6px;}
.dff-det .val {font-family: Bahnschrift, "Segoe UI", sans-serif; font-size: 30px; font-weight: 700; color: var(--dff-ink);}
.dff-det .val.off {font-size: 16px; color: var(--dff-ink-2); font-weight: 400;}
.dff-det .track {height: 8px; border-radius: 99px; background: var(--dff-bg); margin: 8px 0 8px 0; overflow: hidden;
  border: 1px solid var(--dff-line);}
.dff-det .fill {height: 100%; border-radius: 99px; background: linear-gradient(90deg, var(--c), var(--c2));}
.dff-det small {color: var(--dff-ink-2); font-size: 12px;}

/* people */
.dff-people {display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 12px;}
.dff-person {display: grid; grid-template-columns: 76px 1fr; gap: 12px; align-items: center; padding: 12px;
  background: var(--dff-panel); border: 1px solid var(--dff-line); border-radius: 16px;}
.dff-person.flag {border-color: rgba(255,45,61,.55);}
.dff-person img, .dff-person .noimg {width: 76px; height: 76px; border-radius: 12px; object-fit: cover;
  border: 2px solid var(--pc);}
.dff-person .noimg {background: var(--dff-bg); display: flex; align-items: center; justify-content: center;
  font-size: 11px; color: var(--dff-ink-2);}
.dff-person .who {font-family: Bahnschrift, "Segoe UI", sans-serif; font-size: 16px; font-weight: 700; color: var(--pc);}
.dff-person p {margin: 3px 0 0 0; font-size: 12.5px; color: var(--dff-ink-2);}
.dff-person p b {color: var(--dff-ink);}
.dff-badge {display: inline-block; font-size: 10.5px; letter-spacing: .06em; text-transform: uppercase; padding: 2px 7px;
  border-radius: 6px; margin-left: 6px; vertical-align: 2px; font-weight: 700;}
.dff-badge.bad {background: rgba(255,45,61,.16); color: var(--dff-fake);}
.dff-badge.ok {background: rgba(34,197,94,.14); color: var(--dff-real);}
.dff-muted {color: var(--dff-ink-2); font-size: 13px;}

.dff-foot {text-align: center; color: var(--dff-ink-2); font-size: 12px; padding: 14px 0 4px 0;
  border-top: 1px solid var(--dff-line); margin-top: 8px;}
@media (max-width: 900px) {.dff-dets, .dff-steps {grid-template-columns: 1fr;} .dff-verdict {grid-template-columns: 1fr;}}
"""

THEME_JS = """
(t) => {
  const v = (t || 'Crimson').toLowerCase();
  document.body.dataset.dff = v;
  if (v === 'light') { document.body.classList.remove('dark'); }
  else { document.body.classList.add('dark'); }
  try { localStorage.setItem('dff-theme', t); } catch (e) {}
  return [];
}
"""

LOAD_JS = """
() => {
  let t = 'Crimson';
  try { t = localStorage.getItem('dff-theme') || 'Crimson'; } catch (e) {}
  const v = t.toLowerCase();
  document.body.dataset.dff = v;
  if (v === 'light') { document.body.classList.remove('dark'); } else { document.body.classList.add('dark'); }
}
"""


def make_theme():
    return gr.themes.Base(
        primary_hue=gr.themes.colors.red, secondary_hue=gr.themes.colors.red, neutral_hue=gr.themes.colors.zinc,
        font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["Cascadia Code", "Consolas", "monospace"],
        radius_size=gr.themes.sizes.radius_lg,
    ).set(
        body_background_fill="#f6f6f8", body_background_fill_dark="#07070a",
        block_background_fill="#ffffff", block_background_fill_dark="#111116",
        block_border_color="#e3e3e8", block_border_color_dark="#26262e",
        block_label_background_fill_dark="#17171d", block_label_text_color_dark="#a2a2ae",
        block_title_text_color_dark="#a2a2ae", body_text_color_dark="#f3f3f6",
        background_fill_primary_dark="#111116", background_fill_secondary_dark="#17171d",
        border_color_primary_dark="#26262e", input_background_fill_dark="#0b0b0f",
        button_primary_background_fill="linear-gradient(90deg, #b5121b, #e11d2e)",
        button_primary_background_fill_dark="linear-gradient(90deg, #9f0f18, #e11d2e)",
        button_primary_background_fill_hover="linear-gradient(90deg, #c8141f, #ff3344)",
        button_primary_background_fill_hover_dark="linear-gradient(90deg, #c8141f, #ff3344)",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        slider_color="#e11d2e", slider_color_dark="#e11d2e",
        color_accent="#e11d2e", color_accent_soft_dark="rgba(225,29,46,.18)",
        table_even_background_fill_dark="#111116", table_odd_background_fill_dark="#15151b",
        shadow_drop_lg="0 12px 40px -20px rgba(0,0,0,.6)",
    )


def header_html() -> str:
    return (f"<div class='dff-head'>{LOGO}<div><h1>Deepfake <span>Forensics</span> Analyzer</h1>"
            "<p>Face · Voice · Lip-sync — three AI detectors, one verdict, every person checked</p></div>"
            "<div class='dff-chips'><span class='dff-chip'><span class='dff-dot'></span>Models loaded</span>"
            "<span class='dff-chip'><b>3</b> detectors + fusion</span>"
            "<span class='dff-chip'>Multi-person · dub check</span></div></div>")


def idle_html() -> str:
    return ("<div class='dff-idle'><div class='scan'></div>"
            "<div style='font-size:34px;color:var(--dff-accent)'>◎</div>"
            "<h3>Awaiting video</h3><div>Upload a clip on the left and press <b>Analyse video</b>.</div>"
            "<div class='dff-steps'>"
            "<div><b>1 · Face</b>Every face is checked for edited or swapped pixels.</div>"
            "<div><b>2 · Voice</b>The sound is checked every 20 ms for AI cloning.</div>"
            "<div><b>3 · Lips</b>Each voice is matched to the lips that speak it.</div>"
            "</div></div>")


def gauge_svg(p: float, thr: float, color: str) -> str:
    r, c = 58, 2 * 3.14159 * 58
    a = max(0.0, min(1.0, p))
    tx = 75 + r * math.sin(2 * 3.14159 * thr)
    ty = 75 - r * math.cos(2 * 3.14159 * thr)
    return (f"<svg class='dff-gauge' viewBox='0 0 150 150' width='150' height='150'>"
            f"<circle cx='75' cy='75' r='{r}' fill='none' stroke='var(--dff-line)' stroke-width='12'/>"
            f"<circle cx='75' cy='75' r='{r}' fill='none' stroke='{color}' stroke-width='12' stroke-linecap='round'"
            f" stroke-dasharray='{a * c:.1f} {c:.1f}' transform='rotate(-90 75 75)'"
            f" style='filter: drop-shadow(0 0 6px {color})'/>"
            f"<circle cx='{tx:.1f}' cy='{ty:.1f}' r='4' fill='var(--dff-ink)'/>"
            f"<text x='75' y='78' text-anchor='middle' font-size='30' font-weight='700' fill='var(--dff-ink)'>"
            f"{p:.0%}</text><text x='75' y='98' text-anchor='middle' font-size='10.5' letter-spacing='1.5'"
            f" fill='var(--dff-ink-2)'>FAKE SCORE</text></svg>")


def verdict_html(r) -> str:
    kind = {"FAKE": "fake", "REAL": "real", "INCONCLUSIVE": "unsure"}[r.verdict]
    color = {"fake": "var(--dff-fake)", "real": "var(--dff-real)", "unsure": "var(--dff-unsure)"}[kind]
    tag = {"fake": "Manipulation detected", "real": "Authentic", "unsure": "Needs review"}[kind]
    title = {"fake": "Likely FAKE", "real": "Looks REAL", "unsure": "Inconclusive"}[kind]
    sub = {"fake": f"Fake score {r.fake_probability:.0%} is above the {r.threshold:.0%} limit: the detectors "
                   "found evidence that this video was manipulated with AI.",
           "real": f"Fake score {r.fake_probability:.0%} is below the {r.threshold:.0%} limit: no sign of AI "
                   "manipulation in the face, the voice or the lips.",
           "unsure": "The evidence is weak or mixed. Review the flagged parts by hand."}[kind]
    stats = [("Threshold", f"{r.threshold:.0%}"),
             ("Fake segments", str(len(r.segments))), ("People", str(len(getattr(r, "persons", []) or []))),
             ("Video analysed", f"{r.info['duration_s']:.1f} s"), ("Time taken", f"{r.info['seconds_taken']:.0f} s")]
    stats_html = "".join(f"<div class='dff-stat'><b>{v}</b>{k}</div>" for k, v in stats)
    notes = "".join(
        f"<div class='dff-note{' alert' if ('dub' in n or 'does not match' in n) else ''}'>⚠ {html.escape(n)}</div>"
        for n in r.notes)
    notes = f"<div class='dff-notes'>{notes}</div>" if notes else ""
    return (f"<div class='dff-verdict {kind}'>{gauge_svg(r.fake_probability, r.threshold, color)}<div>"
            f"<span class='tag' style='background:color-mix(in srgb, {color} 18%, transparent);color:{color}'>{tag}"
            f"</span><h2>{title}</h2><p class='sub'>{sub}</p><div class='dff-stats'>{stats_html}</div></div>"
            f"{notes}</div>")


def branches_html(r) -> str:
    cards = []
    for name in ("Face", "Voice", "Lip-sync"):
        v = r.branch_scores.get(name)
        d = DETECTOR[name]
        if v is None:
            val, bar, hot = "<div class='val off'>skipped</div>", "", ""
        else:
            val = f"<div class='val'>{v:.0%}</div>"
            bar = f"<div class='fill' style='width:{max(v * 100, 1.5):.1f}%'></div>"
            hot = " hot" if v >= 0.5 else ""
        c2 = "#ff2d3d" if (v or 0) >= 0.5 else d["color"]
        cards.append(f"<div class='dff-det{hot}' style='--c:{d['color']};--c2:{c2}'><div class='top'>"
                     f"<span class='name'><i>{d['icon']}</i>{name}</span>{val}</div><div class='track'>{bar}</div>"
                     f"<small>{html.escape(d['what'])}</small></div>")
    return "<div class='dff-dets'>" + "".join(cards) + "</div>"


def _img64(rgb) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def people_html(r) -> str:
    if not r.persons:
        return "<p class='dff-muted'>No face found in the video, so only the voice was checked.</p>"
    cards = []
    for q in r.persons:
        img = (f"<img src='{_img64(q['thumb'])}'>" if q.get("thumb") is not None
               else "<div class='noimg'>too small</div>")
        flag = False
        if q["face_prob"] is None:
            face = f"Face: not checked ({html.escape(q['face_note'])})"
        else:
            bad = q["face_prob"] >= 0.5
            flag |= bad
            face = (f"Face fake score <b>{q['face_prob']:.0%}</b>"
                    f"<span class='dff-badge {'bad' if bad else 'ok'}'>{'edited' if bad else 'clean'}</span>")
        if q["lip_checked"]:
            spk = f"Speaking <b>{q['speaking_s']:.1f} s</b>"
            if q["mismatch_s"]:
                flag = True
                spk += f"<span class='dff-badge bad'>voice mismatch {q['mismatch_s']:.1f} s</span>"
        else:
            spk = "Lips not compared"
        cards.append(f"<div class='dff-person{' flag' if flag else ''}' style='--pc:{person_color(q['label'])}'>{img}"
                     f"<div><div class='who'>{q['label']}</div><p>{face}</p><p>{spk}</p>"
                     f"<p>On screen {q['on_screen_s']:.1f} s</p></div></div>")
    head = (f"<p class='dff-muted'><b>{len(r.persons)} {'person' if len(r.persons) == 1 else 'people'}</b> found, "
            "numbered left to right. Each one is checked on their own.</p>")
    return head + "<div class='dff-people'>" + "".join(cards) + "</div>"


def analyze(video_path, max_seconds, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("Please upload a video first.")
    r = ANALYZER.analyze(video_path, progress=lambda f, m: progress(f, desc=m), max_seconds=float(max_seconds))
    fig = timeline_figure(r, figsize=(11, 3.4), dark=True)
    gallery = []
    for t, rgb, heat, p in r.face_frames:
        gallery += [(rgb, f"t={t:.1f}s · fake {p:.0%}"), (heat, f"t={t:.1f}s · where the model looked")]
    out_pdf = Path(tempfile.mkdtemp()) / f"forensics_report_{Path(video_path).stem}.pdf"
    build_pdf(r, Path(video_path).name, out_pdf)
    rows = segment_rows(r) or [["-", "-", "-", "-", "no suspicious segment"]]
    spk = [[f"{s:.1f}", f"{e:.1f}", t] for s, e, t in r.speakers] or [["-", "-", "no speech matched to a face"]]
    return verdict_html(r), branches_html(r), people_html(r), fig, rows, spk, gallery, str(out_pdf)


def section(title: str) -> gr.HTML:
    return gr.HTML(f"<div class='dff-section'>{html.escape(title)}</div>")


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Deepfake Forensics Analyzer") as ui:
        with gr.Row(equal_height=True):
            with gr.Column(scale=10):
                gr.HTML(header_html())
            with gr.Column(scale=2, min_width=230, elem_id="dff-theme-col"):
                gr.HTML("<div class='dff-section' style='margin:0 0 6px 2px'>Theme</div>")
                theme = gr.Radio(THEMES, value="Crimson", show_label=False, container=False, elem_id="dff-theme")
        with gr.Row():
            with gr.Column(scale=4):
                section("Evidence")
                video = gr.Video(label="Video to analyse", sources=["upload"], height=300)
                max_seconds = gr.Slider(10, 300, value=60, step=10, label="Seconds to analyse (from the start)",
                                        info="About 1 minute of processing per 60 s of video on a laptop CPU")
                run = gr.Button("▶  Analyse video", variant="primary", size="lg", elem_id="dff-run")
            with gr.Column(scale=7):
                section("Verdict")
                verdict = gr.HTML(idle_html())
                section("Detectors")
                branches = gr.HTML("<div class='dff-muted'>Detector scores appear here after the analysis.</div>")
        section("People in the video")
        people = gr.HTML("<div class='dff-muted'>Every face found will get its own card here.</div>")
        with gr.Tabs():
            with gr.Tab("Timeline"):
                timeline = gr.Plot(label="Fake score over time, red bands = suspicious seconds; lane below = who speaks")
            with gr.Tab("Segments & speakers"):
                with gr.Row():
                    segments = gr.Dataframe(
                        headers=["start (s)", "end (s)", "length (s)", "confidence", "strongest evidence"],
                        label="Suspicious segments", interactive=False)
                    speakers = gr.Dataframe(headers=["from (s)", "to (s)", "who"], label="Who is speaking when",
                                            interactive=False)
            with gr.Tab("Face heatmaps"):
                gallery = gr.Gallery(label="Most suspicious face frames and where the model looked", columns=4,
                                     height=360)
            with gr.Tab("PDF report"):
                report = gr.File(label="Download the full PDF report")
        run.click(analyze, inputs=[video, max_seconds], outputs=[verdict, branches, people, timeline, segments, speakers,
                                                                  gallery, report])
        theme.change(None, inputs=theme, outputs=None, js=THEME_JS)
        gr.HTML("<div class='dff-foot'>CS-344 Artificial Intelligence · Air University, Islamabad · "
                "Muhammad Talha · Haseeb Ahsan · Muhammad Ali<br>Scores come from machine-learning models: "
                "they are strong evidence, not proof. Models: EfficientNet-B4 + temporal Transformer (face), "
                "XLS-R (voice), SyncNet-style lip reader (lip-sync), logistic fusion.</div>")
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
    build_ui().queue().launch(server_port=a.port, share=a.share, inbrowser=True, css=CSS, theme=make_theme(),
                              js=LOAD_JS)


if __name__ == "__main__":
    main()
