"""End-to-end analysis of one video file: the engine behind the web app and the MAVOS-DD test.

    video -> face track (YuNet) -> 16 face crops -> face model + temporal model + Grad-CAM
          -> sound track (ffmpeg) -> voice model (whole clip + every 20 ms)
          -> mouth crops (every frame) + sound -> lip-sync model
          -> fusion -> verdict, confidence, fake segments [start, end], per-branch timelines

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
from dff.lipsync.infer import score_video
from dff.lipsync.model import LipSyncNet
from dff.lipsync.mouths import mouth_transform
from dff.video import faces as F
from dff.video.face_data import to_tensor
from dff.video.face_model import FrameDetector, TemporalHead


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
    MIN_FACE_FOUND = 0.6      # the face must be visible most of the time for lip-sync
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
        if load_voice and (d / "voice.pt").exists():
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

        lck = torch.load(d / "lipsync.pt", map_location="cpu", weights_only=False)
        self.lip = LipSyncNet()
        self.lip.load_state_dict({k: v.float() for k, v in lck["model"].items()})
        self.lip.to(dev).eval()
        self.fusion = FU.FusionModel(d / "fusion_model.json")

    # ------------------------------------------------------------------ branches
    def _face(self, path, n_frames, fps, boxes, lms):
        idx = np.unique(np.linspace(0, n_frames - 1, 16).round().astype(int))
        want, crops = set(idx.tolist()), {}
        for i, frame in enumerate(F.iter_frames(path)):
            if i in want:
                crops[i], _ = F.square_crop(frame, boxes[i], 1.3, self.face_size)
            if i >= idx[-1]:
                break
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

    def _voice(self, wav):
        if self.voice is None:
            return None
        return score_clip(self.voice, wav[: 60 * SR], self.device)

    def _lip_score(self, path, boxes, lms, wav, fps):
        mouths = []
        for i, frame in enumerate(F.iter_frames(path)):
            if i >= len(boxes):
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mouths.append(cv2.warpAffine(gray, mouth_transform(boxes[i], lms[i], 64), (64, 64),
                                         flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))
        mouths = np.stack(mouths)
        if abs(fps - 25) > 0.5:                     # the lip-sync model works at 25 fps
            src = np.arange(len(mouths)) / fps
            n25 = max(1, int(len(mouths) / fps * 25))
            mouths = mouths[np.clip(np.searchsorted(src, np.arange(n25) / 25), 0, len(mouths) - 1)]
        return score_video(self.lip, mouths, wav, self.device)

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
        tracked = F.track_main_face(dets, n_frames, fps)
        duration = n_frames / fps
        grid_t = (np.arange(int(round(duration * 25))) + 0.5) / 25

        say(0.25, "Extracting the sound track")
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

        # ---- reliability checks: a detector only votes where it is in its competence ----
        speech = speech_activity(wav) if wav is not None else {"speech_fraction": 0.0, "speech_seconds": 0.0}
        face_px, found = 0.0, 0.0
        if tracked is not None:
            boxes, lms, detected = tracked
            sides = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            face_px = float(np.median(sides[detected])) if detected.any() else 0.0
            found = float(detected[::detect_every].mean())

        face = None
        if tracked is None:
            notes.append("No face found: face and lip-sync checks skipped.")
        elif face_px < self.MIN_FACE_PX:
            notes.append(f"Face too small ({face_px:.0f} px, needs {self.MIN_FACE_PX}+): face check skipped.")
        else:
            say(0.35, "Checking the face (16 frames + heatmaps)")
            face = self._face(path, n_frames, fps, boxes, lms)

        voice = None
        if wav is not None:
            if speech["speech_seconds"] < self.MIN_SPEECH_S:
                notes.append(f"Almost no speech in the sound ({speech['speech_seconds']:.1f} s): voice check skipped.")
            else:
                say(0.55, "Checking the voice")
                voice = self._voice(wav)
                if voice is None:
                    notes.append("Voice model not installed: voice check skipped.")

        lip = None
        if wav is not None and tracked is not None:
            why = []
            if face_px < self.MIN_LIP_FACE_PX:
                why.append(f"face too small for lip reading ({face_px:.0f} px, needs {self.MIN_LIP_FACE_PX}+)")
            if speech["speech_fraction"] < self.MIN_LIP_SPEECH or speech["speech_seconds"] < self.MIN_SPEECH_S:
                why.append(f"too little speech ({speech['speech_fraction']:.0%} of the clip)")
            if found < self.MIN_FACE_FOUND:
                why.append(f"face visible in only {found:.0%} of frames")
            if why:
                notes.append("Lip-sync check skipped: " + "; ".join(why) + ".")
            else:
                say(0.75, "Checking lip-sync")
                lip = self._lip_score(path, boxes, lms, wav, fps)

        say(0.92, "Combining the evidence")
        scores = {"voice_max": voice["score_max"] if voice else 0.5, "voice_mean": voice["score_mean"] if voice else 0.5,
                  "face_temporal": face["video_prob"] if face else 0.5, "face_mean": face["mean_prob"] if face else 0.5,
                  "lip_max": lip["clip_max"] if lip else 0.5, "lip_mean": lip["clip_mean"] if lip else 0.5}
        ran = [b for b, r in (("voice", voice), ("face", face), ("lip", lip)) if r is not None]
        prob, threshold = self.fusion.decide(scores, ran) if ran else (0.5, self.fusion.threshold)
        nan = np.full(len(grid_t), np.nan)
        tl_voice = FU.voice_on_grid(voice["frame_prob"], grid_t) if voice else nan
        tl_face = FU.face_on_grid(face["t"], face["frame_prob"], grid_t) if face else nan
        tl_lip = np.interp(grid_t, (np.arange(len(lip["frame_prob"])) + 0.5) / 25, lip["frame_prob"]) if lip else nan
        tl_fused = self.fusion.frame_prob(tl_voice, tl_face, tl_lip)
        segments = [s for s in FU.segments_from_scores(tl_fused, thresholds=(0.5, 0.7, 0.9)) if s[2] >= 0.5]
        verdict = "FAKE" if prob >= threshold else "REAL"
        if face is None and voice is None and lip is None:
            verdict = "INCONCLUSIVE"
            notes.append("No detector could be used reliably on this video, so no verdict is given.")
        say(1.0, "Done")
        return Result(
            verdict=verdict, fake_probability=prob, threshold=threshold,
            branch_scores={"Voice": scores["voice_max"] if voice else None,
                           "Face": scores["face_temporal"] if face else None,
                           "Lip-sync": scores["lip_max"] if lip else None},
            segments=segments, timeline_t=grid_t,
            timeline={"Voice": tl_voice, "Face": tl_face, "Lip-sync": tl_lip, "Fusion": tl_fused},
            face_frames=face["frames"] if face else [], notes=notes,
            info={"duration_s": duration, "fps": fps, "frames": n_frames, "seconds_taken": time.time() - t0,
                  "face_found_rate": found, "face_px": face_px, "speech_fraction": speech["speech_fraction"],
                  "speech_seconds": speech["speech_seconds"], "detectors_used": ran},
        )
