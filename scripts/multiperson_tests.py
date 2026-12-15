"""Two-person test videos for multi-person mode, and a check of what the detector says on them.

Built from the single-person demo clips (LAV-DF test videos): two faces side by side, one of
them a silent listener (a still frame with gentle head movement), with the sound chosen to
create each situation:

  A_turn_taking        Person 1 talks 0-4 s, then Person 2 talks 4-8 s        -> REAL
  B_offscreen_voice    both silent, the voice comes from off-screen             -> REAL
  C_face_fake          Person 1 is a face fake, Person 2 listens                -> FAKE
  D_voice_fake         Person 1 has a cloned voice, Person 2 listens            -> FAKE
  E_wrong_audio        Person 1 talks, but the sound is another person's speech -> FAKE (lips do not match)
  G_talk_and_listener  Person 1 talks, Person 2 listens                         -> REAL

    python scripts/multiperson_tests.py --make         (writes demo/two_person_tests)
    python scripts/multiperson_tests.py --run
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EXPECT = {"A_turn_taking": "REAL", "B_offscreen_voice": "REAL", "C_face_fake": "FAKE",
          "D_voice_fake": "FAKE", "E_wrong_audio": "FAKE", "G_talk_and_listener": "REAL",
          "F_two_talk_at_once": "REAL", "I_two_people_four_voices": "REAL",
          "J_two_people_one_dubbed": "FAKE"}
JITTER = "crop=200:200:12+6*sin(2*PI*t/3):12+4*sin(2*PI*t/2.3),scale=224:224,format=yuv420p"


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run(*args):
    subprocess.run([ffmpeg(), "-v", "error", "-y", *map(str, args)], check=True)


def still(src: Path, at: float, dur: float, out: Path, tmp: Path):
    png = tmp / f"{out.stem}.png"
    run("-ss", at, "-i", src, "-frames:v", 1, png)
    run("-loop", 1, "-framerate", 25, "-t", dur, "-i", png, "-vf", JITTER, "-an", out)


def compose(left: Path, right: Path, sound: Path, dur: float, out: Path):
    run("-f", "lavfi", "-i", f"color=c=0x4a5d6b:s=720x400:r=25:d={dur}", "-i", left, "-i", right, "-i", sound,
        "-filter_complex", "[0][1]overlay=90:80:shortest=0[a];[a][2]overlay=406:80[v]", "-map", "[v]", "-map", "3:a",
        "-t", dur, "-c:v", "libx264", "-preset", "veryfast", "-crf", 20, "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-ar", 16000, out)


def make(demo: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    real1, real2 = demo / "01_real.mp4", demo / "02_real.mp4"
    face_fake, voice_fake = demo / "05_face_fake.mp4", demo / "03_voice_fake.mp4"
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        still(real2, 0.5, 9, t / "L2.mp4", t)
        still(real1, 0.5, 9, t / "L1.mp4", t)
        compose(real1, t / "L2.mp4", real1, 6, out / "G_talk_and_listener.mp4")
        compose(t / "L1.mp4", t / "L2.mp4", real1, 6, out / "B_offscreen_voice.mp4")
        compose(face_fake, t / "L2.mp4", face_fake, 8.3, out / "C_face_fake.mp4")
        compose(voice_fake, t / "L2.mp4", voice_fake, 6.1, out / "D_voice_fake.mp4")
        compose(real1, t / "L2.mp4", real2, 6, out / "E_wrong_audio.mp4")
        # turn taking: left talks then freezes, right is frozen then talks; the sound follows
        run("-i", real1, "-t", 4, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, t / "l1.mp4")
        run("-ss", 3.9, "-i", t / "l1.mp4", "-frames:v", 1, t / "lend.png")
        run("-loop", 1, "-framerate", 25, "-t", 4, "-i", t / "lend.png", "-vf", JITTER, t / "l2.mp4")
        run("-ss", 0.5, "-i", real2, "-frames:v", 1, t / "r0.png")
        run("-loop", 1, "-framerate", 25, "-t", 4, "-i", t / "r0.png", "-vf", JITTER, t / "r1.mp4")
        run("-i", real2, "-t", 4, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, t / "r2.mp4")
        for a, b, o in ((t / "l1.mp4", t / "l2.mp4", t / "left.mp4"), (t / "r1.mp4", t / "r2.mp4", t / "right.mp4")):
            run("-i", a, "-i", b, "-filter_complex",
                "[0:v]scale=224:224,setsar=1[a];[1:v]scale=224:224,setsar=1[b];[a][b]concat=n=2:v=1[v]",
                "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, "-pix_fmt", "yuv420p", o)
        run("-t", 4, "-i", real1, "-t", 4, "-i", real2, "-filter_complex",
            "[0:a]atrim=0:4,asetpts=N/SR/TB[a];[1:a]atrim=0:4,asetpts=N/SR/TB[b];[a][b]concat=n=2:v=0:a=1[o]",
            "-map", "[o]", "-ar", 16000, t / "turn.wav")
        compose(t / "left.mp4", t / "right.mp4", t / "turn.wav", 8, out / "A_turn_taking.mp4")
        # same turn taking, but Person 2's turn is dubbed: their lips move, the words come from a different man
        run("-t", 4, "-i", real1, "-t", 4, "-i", face_fake, "-filter_complex",
            "[0:a]atrim=0:4,asetpts=N/SR/TB[a];[1:a]atrim=0:4,asetpts=N/SR/TB[b];[a][b]concat=n=2:v=0:a=1[o]",
            "-map", "[o]", "-ar", 16000, t / "dub.wav")
        compose(t / "left.mp4", t / "right.mp4", t / "dub.wav", 8, out / "J_two_people_one_dubbed.mp4")
    print(f"test videos written to {out}")


def check(out: Path, models: Path):
    from dff.pipeline import Analyzer
    A = Analyzer(models)
    mode = "lip-reading sync model" if A.sync is not None else "first lip-sync model + mouth-movement fallback"
    print(f"lip-sync: {mode}\n")
    ok = 0
    for name, want in EXPECT.items():
        p = out / f"{name}.mp4"
        if not p.exists():
            continue
        r = A.analyze(p, max_seconds=60)
        good = r.verdict == want
        ok += good
        print(f"{'OK ' if good else 'XX '} {name:22s} expected {want:4s} got {r.verdict:4s} "
              f"({r.fake_probability:.0%})  people={len(r.persons)}")
        for s, e, text in r.speakers:
            print(f"        {s:4.1f}-{e:4.1f} s  {text}")
    print(f"\n{ok}/{len(EXPECT)} verdicts as expected")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=str(ROOT / "demo"))
    ap.add_argument("--out", default=str(ROOT / "demo" / "two_person_tests"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    if a.make:
        make(Path(a.demo), Path(a.out))
    if a.run:
        check(Path(a.out), Path(a.models))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
