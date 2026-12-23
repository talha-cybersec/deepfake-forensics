"""End-to-end analysis of one video file: the engine behind the web app and the MAVOS-DD test.

    video -> every face tracked (YuNet) -> per person: 16 face crops -> face model + temporal model
          -> sound track (ffmpeg) -> voice model (whole clip + every 20 ms)
          -> per person: mouth crops (every frame) + sound -> lip-sync model
          -> active-speaker logic (who is talking? off-screen voice? lips not matching?)
          -> fusion -> verdict, confidence, fake segments [start, end], per-branch timelines

Multi-person mode: every face big enough is checked on its own (Person 1, 2, ... numbered left
to right). The voice is matched to whichever face is speaking at that moment, so a second
person or a voice from behind the camera no longer looks like a lip-sync fake. With a single
person the result is the same as the original single-face pipeline.

Every branch is optional: a video without a face or without sound still gets a verdict from
the branches that can run, and the result says which ones were skipped and why.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from dff import fusion as FU
from dff.audio.io import SR, decode_with_ffmpeg, speech_activity
from dff.audio.model import SSLSpoofDetector, score_clip
from dff.lipsync import speakers as SP
from dff.lipsync.infer import score_video
from dff.lipsync.model import LipSyncNet
from dff.lipsync.mouths import mouth_transform
from dff.lipsync.syncnet import MAX_SHIFT, clip_scores, conf_to_prob, load_syncnet, score_sync, sync_features
from dff.video import faces as F
from dff.video.people import runs, track_all_faces
from dff.video.face_data import to_tensor
from dff.video.face_model import FrameDetector, TemporalHead
from dff.weights import ensure_voice


@dataclass
class Result:
    verdict: str                      # "FAKE", "REAL" or "INCONCLUSIVE"
    fake_probability: float
    threshold: float
    branch_scores: dict               # voice / face / lip-sync clip scores
    segments: list                    # [(start_s, end_s, confidence)] fused fake segments
    timeline_t: np.ndarray            # seconds, 25 per second
    timeline: dict                    # name -> per-frame probability (voice, face, lip, fusion)
    face_frames: list = field(default_factory=list)   # [(t, crop_rgb, heatmap_overlay_rgb, prob)]
    notes: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    persons: list = field(default_factory=list)       # one dict per tracked face (see Analyzer._person_rows)
    speakers: list = field(default_factory=list)      # [(start_s, end_s, "Person 1 speaking" / "off-screen voice" ...)]


class GradCAM:
    """Where in the face did the model look? Gradient-weighted activation of the last conv layer."""

    def __init__(self, model: FrameDetector):
        convs = [m for m in model.net.modules() if isinstance(m, torch.nn.Conv2d)]
        self.layer, self.model = convs[-1], model
        self.act = self.grad = None
        self.layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        self.layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = self.model(x.requires_grad_(True))
            logit.sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1)).detach().cpu().numpy()
        cam = cam / (cam.max(axis=(1, 2), keepdims=True) + 1e-6)
        return cam


def overlay(rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Colour only where the model focused (weak attention stays the natural face)."""
    c = cv2.resize(cam, rgb.shape[:2][::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)
    heat = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
    alpha = (0.65 * np.clip((c - 0.25) / 0.75, 0, 1))[..., None]
    return (rgb.astype(np.float32) * (1 - alpha) + heat * alpha).astype(np.uint8)


class Analyzer:
    # reliability limits (pixels = face box side in the original video)
    MIN_FACE_PX = 40          # below this the face model sees mostly blur
    MIN_LIP_FACE_PX = 80      # mouth crop needs ~45+ real pixels to read lip motion
    MIN_LIP_RUN_S = 2.0       # lip-sync needs the face on screen for 2 s at a stretch (one model window)
    DUB_MIN_FACE_PX = 100     # dub check (voice swapped): only clear faces
    DUB_MIN_SPEECH_S = 1.5    # ... that speak for at least 1.5 s in total
    DUB_CONF = 0.10           # whole-speech sync confidence below this = the voice is not this person's
    DUB_MAX_YAW = 0.25        # nose offset from the eyes' centre / eye distance: above = face turned, lips not judged
    MIN_SPEECH_S = 0.5        # voice / lip-sync need some actual speech
    MIN_LIP_SPEECH = 0.15     # ... and lip-sync needs speech in a fair part of the clip
    def __init__(self, model_dir: str | Path, device: str | None = None, load_voice: bool = True):
        d = Path(model_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dev = self.device
        self.detector = F.FaceDetector(F.ensure_yunet(d / "yunet.onnx"))

        fck = torch.load(d / "face.pt", map_location="cpu", weights_only=False)
        self.face_size = fck["args"]["size"]
        self.face = FrameDetector(fck["args"]["backbone"], pretrained=False)
        self.face.load_state_dict({k: v.float() for k, v in fck["model"].items()})
        self.face.to(dev).eval()
        tck = torch.load(d / "face_temporal.pt", map_location="cpu", weights_only=False)
        self.temporal = TemporalHead(tck["in_dim"])
        self.temporal.load_state_dict({k: v.float() for k, v in tck["head"].items()})
        self.temporal.to(dev).eval()
        self.cam = GradCAM(self.face)

        self.voice = None
        if load_voice and ensure_voice(d).exists():
            vck = torch.load(d / "voice.pt", map_location="cpu", weights_only=False)
            cfg = vck.get("ssl_config")
            if cfg is not None:
                from transformers import Wav2Vec2Config
                self.voice = SSLSpoofDetector(ssl_config=Wav2Vec2Config(**cfg), head_dim=vck.get("head_dim", 256),
                                              gradient_checkpointing=False)
            else:
                self.voice = SSLSpoofDetector(vck["ssl"], gradient_checkpointing=False)
            sd = {k: v.float() for k, v in vck["model"].items()}
            own = self.voice.state_dict()
            sd = {k: v for k, v in sd.items() if k in own or not k.endswith("masked_spec_embed")}
            missing = [k for k in own if k not in sd and not k.endswith("masked_spec_embed")]
            if missing:
                raise RuntimeError(f"voice model weights missing: {missing[:5]}")
            self.voice.load_state_dict(sd, strict=False)
            self.voice.to(dev).eval()

        # lip-sync: the lip-reading sync model when installed (syncnet.pt), else the first model
        self.sync, self.sync_calib, self.lip = None, None, None
        if (d / "syncnet.pt").exists():
            self.sync, sck = load_syncnet(d / "syncnet.pt", dev)
            self.sync_calib = sck["calib"]
        else:
            lck = torch.load(d / "lipsync.pt", map_location="cpu", weights_only=False)
            self.lip = LipSyncNet()
            self.lip.load_state_dict({k: v.float() for k, v in lck["model"].items()})
            self.lip.to(dev).eval()
        self.fusion = FU.FusionModel(d / "fusion_model.json")

    # ------------------------------------------------------------------ branches
    def _face_batch(self, crops: dict, idx: np.ndarray, fps: float) -> dict:
        idx = np.array([i for i in idx if i in crops])
        x = torch.stack([to_tensor(crops[i], self.face_size) for i in idx]).to(self.device)
        with torch.no_grad():
            logit, emb = self.face(x, return_embedding=True)
            p_frame = ((torch.sigmoid(logit) + torch.sigmoid(self.face(torch.flip(x, dims=[3])))) / 2).cpu().numpy()
            t = torch.from_numpy((idx / fps).astype(np.float32))[None].to(self.device)
            v, f = self.temporal(emb[None].float(), t)
            v_prob, f_prob = float(torch.sigmoid(v)[0]), torch.sigmoid(f)[0].cpu().numpy()
        top = np.argsort(-f_prob)[:4]
        cams = self.cam(x[top].clone())
        frames = []
        for k, j in enumerate(sorted(top, key=lambda j: idx[j])):
            rgb = crops[idx[j]][:, :, ::-1]
            frames.append((float(idx[j] / fps), rgb, overlay(rgb, cams[list(top).index(j)]), float(f_prob[j])))
        return {"video_prob": v_prob, "mean_prob": float(p_frame.mean()), "t": idx / fps, "frame_prob": f_prob,
                "frames": frames}

    def _faces(self, path, fps, tracks) -> list[dict]:
        """Face model for every person, one decoding pass: 16 crops spread over the frames
        where that person is on screen."""
        want = []
        for tr in tracks:
            vis = np.where(tr.visible)[0]
            want.append(vis[np.unique(np.linspace(0, len(vis) - 1, 16).round().astype(int))])
        last = max(int(w[-1]) for w in want)
        crops = [dict() for _ in tracks]
        sets = [set(w.tolist()) for w in want]
        for i, frame in enumerate(F.iter_frames(path)):
            for k, tr in enumerate(tracks):
                if i in sets[k]:
                    crops[k][i], _ = F.square_crop(frame, tr.boxes[i], 1.3, self.face_size)
            if i >= last:
                break
        res = []
        for k in range(len(tracks)):
            r = self._face_batch(crops[k], want[k], fps)
            mid = sorted(crops[k])[len(crops[k]) // 2]
            r["thumb"] = cv2.resize(crops[k][mid], (96, 96), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            res.append(r)
        return res

    def _voice(self, wav):
        if self.voice is None:
            return None
        return score_clip(self.voice, wav[: 60 * SR], self.device)

    def _mouths(self, path, tracks, n_frames, fps) -> list[np.ndarray]:
        """Grey 64x64 mouth crop of every person on every frame, resampled to 25 fps."""
        out = [[] for _ in tracks]
        for i, frame in enumerate(F.iter_frames(path)):
            if i >= n_frames:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for k, tr in enumerate(tracks):
                out[k].append(cv2.warpAffine(gray, mouth_transform(tr.boxes[i], tr.lms[i], 64), (64, 64),
                                             flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
        res = []
        for m in out:
            m = np.stack(m)
            if abs(fps - 25) > 0.5:                     # the lip-sync model works at 25 fps
                src = np.arange(len(m)) / fps
                n25 = max(1, int(len(m) / fps * 25))
                m = m[np.clip(np.searchsorted(src, np.arange(n25) / 25), 0, len(m) - 1)]
            res.append(m)
        return res

    def _lips(self, path, tracks, n_frames, fps, wav, n25) -> dict:
        """Lip-sync for every lip-readable person, then decide who is speaking when."""
        if self.sync is not None:
            return self._lips_sync(path, tracks, n_frames, fps, wav, n25)
        mouths = self._mouths(path, tracks, n_frames, fps)
        T = n25
        prob = np.full((len(tracks), T), np.nan, np.float32)
        moving = np.zeros((len(tracks), T), np.float32)    # speaking activity per face
        windows = []                                    # (person, start25, end25, window prob)
        min_run = int(self.MIN_LIP_RUN_S * 25)
        for k, (tr, m) in enumerate(zip(tracks, mouths)):
            m = m[:T]
            j = np.minimum((np.arange(len(m)) / 25 * fps).astype(int), n_frames - 1)
            vis25 = tr.visible[j]
            moving[k, :len(m)] = SP.smooth_1s(SP.mouth_motion(m))
            for a, b in runs(vis25, min_run):
                r = score_video(self.lip, m[a:b], wav[a * 640:], self.device)
                prob[k, a:b] = r["frame_prob"][: b - a]
                windows += [(k, a + st, min(b, a + st + 50), c) for st, c in r["windows"]]
        speech = SP.speech_mask(wav, T)
        asg = SP.assign(prob, moving, speech, reads_lips=False)
        used = []
        for k, a, b, c in windows:
            own = SP.window_owner(asg["who"], asg["state"], a, b)
            if own == -2:                               # no speech in this window: the best-matching face
                w = asg["who"][a:b]
                w = w[w >= 0]
                own = int(np.bincount(w).argmax()) if len(w) else -1
            if own == k:
                used.append(c)
        return {"prob": prob, "moving": moving, "speech": speech, **asg, "used": used, "windows": windows}

    def _lips_sync(self, path, tracks, n_frames, fps, wav, n25) -> dict:
        """Lip-reading sync model: every face is compared with the sound; the face whose lips
        fit is the speaker (see speakers.assign_sync)."""
        mouths = self._mouths(path, tracks, n_frames, fps)
        T = n25
        prob = np.full((len(tracks), T), np.nan, np.float32)
        motion = np.zeros((len(tracks), T), np.float32)
        min_run = int(self.MIN_LIP_RUN_S * 25)
        for k, (tr, m) in enumerate(zip(tracks, mouths)):
            m = m[:T]
            j = np.minimum((np.arange(len(m)) / 25 * fps).astype(int), n_frames - 1)
            for a, b in runs(tr.visible[j], min_run):
                r = score_sync(self.sync, m[a:b], wav, self.device, start_frame=a)
                prob[k, a:b] = conf_to_prob(r["conf"], self.sync_calib)
                motion[k, a:b] = r["motion"]
        speech = SP.speech_mask(wav, T)
        ref = self.sync_calib.get("motion_speaking_median") or 0.0
        asg = SP.assign_sync(prob, motion, speech, motion_t=0.5 * ref)
        owned = speech & np.isin(asg["state"], (SP.SPEAKING, SP.MISMATCH))
        cs = clip_scores(np.where(owned, asg["lip"], np.nan), owned)
        used = [cs["clip_max"], cs["clip_mean"]] if cs["n_windows"] else []
        dubs = self._dub_check(tracks, mouths, wav, fps, n_frames, T, asg, speech, motion, 0.5 * ref)
        return {"prob": prob, "moving": motion, "speech": speech, **asg, "used": used, "clip": cs, "dub": dubs}

    def _dub_check(self, tracks, mouths, wav, fps, n_frames, T, asg, speech, motion, motion_t) -> dict:
        """Is the voice really this person's? A one-second look is unreliable on video-sized faces,
        so for each clear face we pool ALL the moments the speech was given to that person and
        compare the lips with the sound shifted by -0.6 s ... +0.6 s over that whole time (as
        SyncNet measures a whole clip). A real speaker's lips line up with the sound near zero
        shift; with a dubbed or swapped voice no shift lines up. A dubbed voice often reaches the
        speaker step as short 'off-screen' bursts, so speech while this face is the clearly moving
        mouth counts too. Returns {face index: (confidence, frames used)}; a confidence under
        DUB_CONF means the voice is not theirs."""
        S, out = MAX_SHIFT, {}
        st = asg["state"]
        mot = np.where(np.isfinite(motion), motion, -np.inf)
        top = np.argmax(mot, axis=0)
        for k, (tr, m) in enumerate(zip(tracks, mouths)):
            if tr.size_px < self.DUB_MIN_FACE_PX:
                continue
            m = m[:T]
            j = np.minimum((np.arange(len(m)) / 25 * fps).astype(int), n_frames - 1)
            # only moments where the face was really found (detection runs every few frames), never the
            # frames the tracker bridged across: there the "mouth" may be a hand, a blur or the background
            near = max(2, int(round(fps / 12)))
            seen = np.convolve(tr.detected.astype(float), np.ones(2 * near + 1), "same") > 0
            lms = tr.lms[j]
            with np.errstate(invalid="ignore", divide="ignore"):
                eye_d = np.abs(lms[:, 0, 0] - lms[:, 1, 0])
                yaw = np.abs(lms[:, 2, 0] - (lms[:, 0, 0] + lms[:, 1, 0]) / 2) / eye_d
            frontal = np.nan_to_num(yaw, nan=9.0) <= self.DUB_MAX_YAW     # lips are only readable face-on
            seen = seen[j] & frontal
            seen = np.pad(seen, (0, max(0, T - len(seen))))[:T]
            mine = speech & seen & (((asg["who"] == k) & np.isin(st, (SP.SPEAKING, SP.MISMATCH)))
                                    | ((st == SP.OFFSCREEN) & (top == k) & (mot[k] >= motion_t)))
            if mine.sum() < self.DUB_MIN_SPEECH_S * 25:
                continue
            acc, cnt = np.zeros(2 * S + 1), 0
            for a, b in runs(tr.visible[j], int(self.MIN_LIP_RUN_S * 25)):
                sel = np.where(mine[a:b])[0]
                if not len(sel):
                    continue
                v, au = sync_features(self.sync, m[a:b], wav, self.device, start_frame=a)
                for o in range(-S, S + 1):
                    acc[o + S] += float((v[sel] * au[sel + S + o]).sum())
                cnt += len(sel)
            if cnt >= self.DUB_MIN_SPEECH_S * 25:
                sims = acc / cnt
                out[k] = (float(sims[S - 2:S + 3].max() - np.median(sims)), mine)   # +-2 frames: A/V delay
        return out

    # ------------------------------------------------------------------ main entry
    def analyze(self, path: str | Path, progress=None, max_seconds: float | None = None,
                detect_every: int = 2) -> Result:
        """max_seconds: analyse only the start of long videos (used to keep large evaluations fast)."""
        path, notes, t0 = str(path), [], time.time()
        say = progress or (lambda frac, msg: None)
        fps = F.video_fps(path)
        max_frames = int(max_seconds * fps) if max_seconds else None

        say(0.05, "Finding and tracking the face")
        dets, n = {}, -1
        for n, frame in enumerate(F.iter_frames(path)):
            if max_frames and n >= max_frames:
                n -= 1
                break
            if n % detect_every == 0:
                dets[n] = self.detector(frame)
        n_frames = n + 1
        if n_frames <= 0:
            raise ValueError("could not read any frames from this file")
        tracks = track_all_faces(dets, n_frames, fps)
        duration = n_frames / fps
        n25 = int(round(duration * 25))
        grid_t = (np.arange(n25) + 0.5) / 25
        labels = [f"Person {k + 1}" for k in range(len(tracks))]

        say(0.2, "Extracting the sound track")
        try:
            wav = decode_with_ffmpeg(path, SR)
            if max_seconds:
                wav = wav[: int(max_seconds * SR)]
            if len(wav) < SR // 4:
                wav = None
        except Exception:
            wav = None
        if wav is None:
            notes.append("No usable sound track: voice and lip-sync checks skipped.")
        speech = speech_activity(wav) if wav is not None else {"speech_fraction": 0.0, "speech_seconds": 0.0}

        # ---- faces: every person big enough gets the face check ----
        face_ok = [k for k, tr in enumerate(tracks) if tr.size_px >= self.MIN_FACE_PX]
        if not tracks:
            notes.append("No face found: face and lip-sync checks skipped.")
        for k, tr in enumerate(tracks):
            if tr.size_px < self.MIN_FACE_PX:
                notes.append(f"{labels[k]}: face too small ({tr.size_px:.0f} px, needs {self.MIN_FACE_PX}+), not checked.")
        per_face = {}
        if face_ok:
            say(0.3, f"Checking {len(face_ok)} face(s) (16 frames each + heatmaps)")
            for k, r in zip(face_ok, self._faces(path, fps, [tracks[k] for k in face_ok])):
                per_face[k] = r
        face = max(per_face.values(), key=lambda r: r["video_prob"]) if per_face else None
        face_who = max(per_face, key=lambda k: per_face[k]["video_prob"]) if per_face else None

        voice = None
        if wav is not None:
            if speech["speech_seconds"] < self.MIN_SPEECH_S:
                notes.append(f"Almost no speech in the sound ({speech['speech_seconds']:.1f} s): voice check skipped.")
            else:
                say(0.5, "Checking the voice")
                voice = self._voice(wav)
                if voice is None:
                    notes.append("Voice model not installed: voice check skipped.")

        # ---- lip-sync with active-speaker logic ----
        lip, lipres = None, None
        lip_ok = [k for k, tr in enumerate(tracks) if tr.size_px >= self.MIN_LIP_FACE_PX]
        if wav is not None and tracks:
            why = []
            if not lip_ok:
                big = max(tr.size_px for tr in tracks)
                why.append(f"faces too small for lip reading ({big:.0f} px, needs {self.MIN_LIP_FACE_PX}+)")
            if speech["speech_fraction"] < self.MIN_LIP_SPEECH or speech["speech_seconds"] < self.MIN_SPEECH_S:
                why.append(f"too little speech ({speech['speech_fraction']:.0%} of the clip)")
            if why:
                notes.append("Lip-sync check skipped: " + "; ".join(why) + ".")
            else:
                for k, tr in enumerate(tracks):
                    if k not in lip_ok and tr.size_px >= self.MIN_FACE_PX:
                        notes.append(f"{labels[k]}: face too small for lip reading ({tr.size_px:.0f} px), "
                                     "lips not compared.")
                say(0.7, "Checking lip-sync and who is speaking")
                lipres = self._lips(path, [tracks[k] for k in lip_ok], n_frames, fps, wav, n25)
                # map lip-track indices back to person indices
                who = lipres["who"].copy()
                for j, k in enumerate(lip_ok):
                    who[lipres["who"] == j] = k
                lipres["who_person"] = who
                if lipres["used"] and "clip" in lipres:
                    lip = {"clip_max": lipres["clip"]["clip_max"], "clip_mean": lipres["clip"]["clip_mean"],
                           "frame_prob": lipres["lip"]}
                elif lipres["used"]:
                    c = np.array(lipres["used"])
                    lip = {"clip_max": float(c.max()), "clip_mean": float(c.mean()), "frame_prob": lipres["lip"]}
                else:
                    st = lipres["state"]
                    if (st == SP.OFFSCREEN).sum() > (st == SP.OVERLAP).sum():
                        notes.append("Lip-sync not used: the speech comes from someone off-screen "
                                     "(no visible mouth was moving), so there were no lips to compare.")
                    else:
                        notes.append("Lip-sync not used: no face was on screen long enough while speaking, "
                                     "or people talked at the same time.")
                n_off = int((lipres["state"] == SP.OFFSCREEN).sum())
                if lip is not None and n_off >= 12:
                    notes.append(f"Speech from off-screen for {n_off / 25:.1f} s: ignored by lip-sync "
                                 "(a voice without a visible speaker is not a lip-sync fake).")
                n_ov = int((lipres["state"] == SP.OVERLAP).sum())
                if n_ov >= 12:
                    notes.append(f"People talked at the same time for {n_ov / 25:.1f} s: lip-sync marked "
                                 "those seconds as uncertain instead of fake.")

        say(0.92, "Combining the evidence")
        scores = {"voice_max": voice["score_max"] if voice else 0.5, "voice_mean": voice["score_mean"] if voice else 0.5,
                  "face_temporal": face["video_prob"] if face else 0.5, "face_mean": face["mean_prob"] if face else 0.5,
                  "lip_max": lip["clip_max"] if lip else 0.5, "lip_mean": lip["clip_mean"] if lip else 0.5}
        ran = [b for b, r in (("voice", voice), ("face", face), ("lip", lip)) if r is not None]
        prob, threshold = self.fusion.decide(scores, ran) if ran else (0.5, self.fusion.threshold)
        nan = np.full(n25, np.nan)
        tl_voice = FU.voice_on_grid(voice["frame_prob"], grid_t) if voice else nan
        tl_face = nan.copy()
        for k, r in per_face.items():
            on = tracks[k].visible[np.minimum((grid_t * fps).astype(int), n_frames - 1)]
            g = np.where(on, FU.face_on_grid(r["t"], r["frame_prob"], grid_t), np.nan)
            tl_face = np.fmax(tl_face, g)
        tl_lip = lip["frame_prob"][:n25].astype(np.float64) if lip else nan
        tl_fused = self.fusion.frame_prob(tl_voice, tl_face, tl_lip)
        segments = [s for s in FU.segments_from_scores(tl_fused, thresholds=(0.5, 0.7, 0.9)) if s[2] >= 0.5]
        verdict = "FAKE" if prob >= threshold else "REAL"
        dubbed = {k: v for k, v in (lipres or {}).get("dub", {}).items() if v[0] < self.DUB_CONF}
        if dubbed:
            for j, (c, spoken) in dubbed.items():
                k = lip_ok[j]
                notes.append(f"{labels[k]}: the voice does not match their lips over {spoken.sum() / 25:.1f} s of "
                             f"speech (sync {c:+.2f}, a real speaker scores about +0.2 or more): "
                             "the voice was likely swapped or dubbed.")
                segments += [(s_, e_, 0.9) for s_, e_ in
                             ((a / 25, b / 25) for a, b in runs(spoken, 5))]
            # the clip-level fusion was fitted on LAV-DF, where voice-swaps keep the lips in sync with
            # the new words; a clear whole-speech mismatch is decisive evidence by itself
            prob, verdict = max(prob, 0.9), "FAKE"
        if verdict == "FAKE" and not segments:
            # the per-second fusion leans on the voice; for a fake the clip-level model caught through
            # another detector (often a face-only fake), mark the seconds that detector flags itself
            lead = max(((n, v) for n, v in (("Face", face and face["video_prob"]), ("Voice", voice and voice["score_max"]))
                        if v is not None), key=lambda x: x[1], default=None)
            tl_lead = {"Face": tl_face, "Voice": tl_voice}.get(lead[0]) if lead else None
            if tl_lead is not None and np.isfinite(tl_lead).any():
                segments = [s for s in FU.segments_from_scores(np.nan_to_num(tl_lead), thresholds=(0.7, 0.9))
                            if s[2] >= 0.7]
                if segments:
                    notes.append(f"Suspicious seconds marked from the {lead[0].lower()} detector's own timeline.")
        if face is None and voice is None and lip is None:
            verdict = "INCONCLUSIVE"
            notes.append("No detector could be used reliably on this video, so no verdict is given.")

        persons = self._person_rows(tracks, labels, per_face, lipres, lip_ok, fps, n_frames)
        spk = SP.to_segments(lipres["state"], lipres["who_person"], labels) if lipres is not None else []
        frames = face["frames"] if face else []
        if self.sync is not None and lipres is not None and lip is not None:
            def fit(x):
                out = np.zeros(n25, bool)
                x = np.asarray(x)[:n25]
                out[:len(x)] = x
                return out
            st = np.asarray(lipres["state"])
            show = np.full(n25, np.nan)
            show[fit(st == SP.SPEAKING)] = 0.0
            bad = fit(st == SP.MISMATCH)
            for _, m in dubbed.values():
                bad |= fit(m)
            show[bad] = 1.0
            tl_lip = show          # chart only: 0 = lips match the voice, 1 = they don't (fusion used the raw score)
        if face is not None and len(per_face) > 1:
            notes.append(f"{len(tracks)} people found. Face heatmaps show {labels[face_who]} "
                         "(the most suspicious face).")
        say(1.0, "Done")
        return Result(
            verdict=verdict, fake_probability=prob, threshold=threshold,
            branch_scores={"Voice": scores["voice_max"] if voice else None,
                           "Face": scores["face_temporal"] if face else None,
                           "Lip-sync": self._lip_display(lip, lipres)},
            segments=segments, timeline_t=grid_t,
            timeline={"Voice": tl_voice, "Face": tl_face, "Lip-sync": tl_lip, "Fusion": tl_fused},
            face_frames=frames, notes=notes, persons=persons, speakers=spk,
            info={"duration_s": duration, "fps": fps, "frames": n_frames, "seconds_taken": time.time() - t0,
                  "people": len(tracks), "face_px": max((tr.size_px for tr in tracks), default=0.0),
                  "speech_fraction": speech["speech_fraction"],
                  "speech_seconds": speech["speech_seconds"], "detectors_used": ran},
        )

    def _lip_display(self, lip, lipres):
        """Lip-sync bar in the app. With the lip-reading model: the share of on-screen speech whose
        lips clearly do not match the sound (0 on a normal video), which reads more plainly than
        the calibrated window score the fusion uses."""
        if lip is None:
            return None
        if self.sync is None or lipres is None:
            return lip["clip_max"]
        st = lipres["state"]
        talk = np.isin(st, (SP.SPEAKING, SP.MISMATCH)).sum()
        if not talk:
            return 0.0
        bad = st == SP.MISMATCH
        talk = np.isin(st, (SP.SPEAKING, SP.MISMATCH))
        for j, (c, mine) in lipres.get("dub", {}).items():
            if c < self.DUB_CONF:
                bad, talk = bad | mine, talk | mine
        return float(bad.sum() / talk.sum())

    def _person_rows(self, tracks, labels, per_face, lipres, lip_ok, fps, n_frames) -> list[dict]:
        rows = []
        for k, tr in enumerate(tracks):
            vis = np.where(tr.visible)[0]
            mid = vis[len(vis) // 2]
            r = per_face.get(k)
            row = {"label": labels[k], "size_px": tr.size_px, "on_screen_s": len(vis) / fps,
                   "first_s": vis[0] / fps, "last_s": (vis[-1] + 1) / fps, "frame": int(mid), "box": tr.boxes[mid],
                   "face_prob": r["video_prob"] if r else None, "thumb": r["thumb"] if r else None,
                   "face_note": None if r else f"too small ({tr.size_px:.0f} px)",
                   "lip_checked": lipres is not None and k in lip_ok,
                   "speaking_s": 0.0, "mismatch_s": 0.0}
            if lipres is not None:
                st, who = lipres["state"], lipres["who_person"]
                row["speaking_s"] = float(((st == SP.SPEAKING) & (who == k)).sum() / 25)
                row["mismatch_s"] = float(((st == SP.MISMATCH) & (who == k)).sum() / 25)
                j = lip_ok.index(k) if k in lip_ok else None
                d = lipres.get("dub", {}).get(j) if j is not None else None
                row["dub_conf"] = d[0] if d else None
                if d and d[0] < self.DUB_CONF:
                    row["mismatch_s"] = float(d[1].sum() / 25)
                    row["speaking_s"] = max(row["speaking_s"], row["mismatch_s"])
            rows.append(row)
        return rows
