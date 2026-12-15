"""Active-speaker logic: who is talking, and do their lips match? (multi-person mode)

The lip-sync model compares ONE mouth with the sound. With several faces (or a voice from
behind the camera) we must first decide which face the speech belongs to. We do it by timing,
on a 25 fps grid:

  speech + a face whose lips match the sound      -> that face is speaking      (real)
  speech + no match, but a mouth is moving        -> lips do not fit the words  (suspicious)
  speech + no match, every mouth is still         -> the voice is off-screen    (ignored)
  speech + several mouths moving, none matching   -> people talking at once     (uncertain)
  no speech                                       -> nobody to match            (no evidence)

Only faces big enough for lip reading take part. Without speech, the lowest lip-sync value
among the visible faces is kept (same as the single-face behaviour), so a lone talking head
gets the old result.

Who is talking is decided from a per-face 'activity' signal: the sync confidence of the
lip-reading model (syncnet.pt) when it is installed, otherwise the amount of mouth movement
(a cautious fallback: it can say who moves their mouth, not whether the lips fit the words).
"""
from __future__ import annotations

import numpy as np

from dff.lipsync.model import FPS, SR

# states on the 25 fps grid
NO_SPEECH, SPEAKING, MISMATCH, OFFSCREEN, OVERLAP = 0, 1, 2, 3, 4
STATE_NAMES = {NO_SPEECH: "no speech", SPEAKING: "speaking (lips match)", MISMATCH: "lips do not match",
               OFFSCREEN: "off-screen voice", OVERLAP: "people talking at once"}

MATCH_T = 0.5      # lip-sync frame probability below this: the lips fit the sound
MOVE_T = 1.15      # 1 s mean mouth motion above this: the mouth is moving (see mouth_motion)


def speech_mask(wav: np.ndarray, n25: int, sr: int = SR) -> np.ndarray:
    """Speech / no speech for each 40 ms video frame (same rule as io.speech_activity)."""
    win, hop = int(0.025 * sr), int(0.010 * sr)
    out = np.zeros(n25, bool)
    if wav is None or len(wav) < win:
        return out
    n = 1 + (len(wav) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(wav[idx] * np.hanning(win)[None, :], axis=1)) ** 2
    f = np.fft.rfftfreq(win, 1 / sr)
    band = spec[:, (f >= 300) & (f <= 3400)].sum(1)
    total = spec.sum(1) + 1e-12
    floor = np.percentile(band, 10) + 1e-12
    level_db = 10 * np.log10(band / win + 1e-12)
    sp = (band > floor * 10 ** 1.2) & (band / total > 0.45) & (level_db > -70)
    t_hop = (np.arange(n) * hop + win / 2) / sr
    j = np.clip((t_hop * FPS).astype(int), 0, n25 - 1)
    np.logical_or.at(out, j, sp)
    # bridge the short pauses between words (0.2 s) so a sentence is one stretch
    k = int(0.2 * FPS)
    on = np.where(out)[0]
    for a, b in zip(on[:-1], on[1:]):
        if 1 < b - a <= k:
            out[a:b] = True
    return out


def mouth_motion(mouths: np.ndarray) -> np.ndarray:
    """How much the mouth moves, per frame (aligned 64x64 grey crops -> unitless score).

    Mean absolute change of the lip area between neighbouring frames, divided by the same
    measure on the upper part of the crop (nose/cheeks). Head motion and camera shake move
    both areas alike; speaking moves mainly the lips. ~1 = no lip-specific motion.
    """
    m = mouths.astype(np.float32)
    if len(m) < 2:
        return np.zeros(len(m), np.float32)
    d = np.abs(np.diff(m, axis=0))
    lips = d[:, 28:52, 14:50].mean((1, 2))
    ref = d[:, 2:14, 8:56].mean((1, 2))
    r = (lips + 0.5) / (ref + 0.5)
    r = np.concatenate([r[:1], r])
    k = 7
    pad = np.pad(r, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid").astype(np.float32)


def smooth_1s(x: np.ndarray) -> np.ndarray:
    k = FPS
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid").astype(np.float32)


def assign(lip_prob: np.ndarray, activity: np.ndarray, speech: np.ndarray, reads_lips: bool,
           match_t: float = MATCH_T, active_t: float = MOVE_T, lead: float = 1.15, min_off_s: float = 1.5) -> dict:
    """Decide, frame by frame, which face (if any) the speech belongs to.

    lip_prob (P, T): lip-sync evidence per face (NaN where the face is not on screen).
    activity (P, T): speaking activity per face. With a lip-reading sync model this is its
        sync confidence (high = these lips produce this sound); otherwise the 1 s mouth-motion
        level (high = the mouth is moving).
    reads_lips: True when lip_prob really depends on the lips (sync model). Only then can a
        visible speaker be marked 'lips do not match'.
    """
    P, T = lip_prob.shape
    lip = np.full(T, np.nan, np.float32)
    state = np.full(T, NO_SPEECH, np.int8)
    who = np.full(T, -1, np.int16)
    cand = np.full(T, -1, np.int16)                    # most active visible face (for short pauses)
    cand_lip = np.full(T, np.nan, np.float32)
    for t in range(T):
        p = lip_prob[:, t]
        vis = np.isfinite(p)
        if not vis.any():
            if speech[t]:
                state[t] = OFFSCREEN
            continue
        act = np.where(vis, activity[:, t], -np.inf)
        order = np.argsort(-act)
        k = int(order[0])
        if not speech[t]:
            best = int(np.argmin(np.where(vis, p, np.inf)))
            lip[t], who[t] = p[best], best
            continue
        if act[k] < active_t:                          # nobody on screen is talking
            state[t], cand[t], cand_lip[t] = OFFSCREEN, k, p[k]
            continue
        second = act[order[1]] if P > 1 and np.isfinite(act[order[1]]) else -np.inf
        if second >= active_t and act[k] < lead * second:
            state[t], lip[t] = OVERLAP, min(float(np.nanmin(p[vis])), match_t)
            continue
        who[t], lip[t] = k, p[k]
        state[t] = MISMATCH if (reads_lips and p[k] >= match_t) else SPEAKING
    if not reads_lips:
        # Mouth movement alone is a weak clue, so only a long stretch of speech with every
        # visible mouth still counts as an off-screen voice; short dips are normal pauses.
        e = np.diff(np.concatenate([[0], (state == OFFSCREEN).astype(np.int8), [0]]))
        for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
            if b - a < min_off_s * FPS:
                fix = np.arange(a, b)[cand[a:b] >= 0]
                state[fix], who[fix], lip[fix] = SPEAKING, cand[fix], cand_lip[fix]
    return {"lip": lip, "state": state, "who": who}


def assign_sync(lip_prob: np.ndarray, motion: np.ndarray, speech: np.ndarray, motion_t: float,
                match_t: float = MATCH_T, mismatch_t: float = 0.85, min_mismatch_s: float = 1.0) -> dict:
    """Who is speaking, with the lip-reading sync model (syncnet.pt).

    lip_prob (P, T): probability that face p's lips do NOT fit the sound (NaN = not on screen).
    motion (P, T): how much each mouth moves (1 s average); motion_t: 'clearly moving' level.
    A face whose lips fit the sound is the speaker. If none fits: a clearly moving mouth whose
    lips clearly miss the sound (probability >= mismatch_t) means the lips do not match the words
    (a dub or a lip-sync fake); a weaker miss is still counted as that person talking; no moving
    mouth means the voice is off-screen.
    Short 'mismatch' moments (< min_mismatch_s) are treated as off-screen: one bad second is noise.
    """
    P, T = lip_prob.shape
    lip = np.full(T, np.nan, np.float32)
    state = np.full(T, NO_SPEECH, np.int8)
    who = np.full(T, -1, np.int16)
    for t in range(T):
        if not speech[t]:
            continue
        p = lip_prob[:, t]
        vis = np.isfinite(p)
        if not vis.any():
            state[t] = OFFSCREEN
            continue
        pv = np.where(vis, p, np.inf)
        order = np.argsort(pv)
        k = int(order[0])
        if pv[k] < match_t:
            if P > 1 and pv[order[1]] < match_t:
                state[t], lip[t] = OVERLAP, pv[k]
            else:
                state[t], who[t], lip[t] = SPEAKING, k, pv[k]
            continue
        mv = vis & (motion[:, t] >= motion_t)
        if mv.any():
            j = int(np.argmax(np.where(mv, motion[:, t], -np.inf)))
            # only a clear miss counts as 'lips do not match'; a weak one is still that person talking
            state[t], who[t], lip[t] = (MISMATCH if p[j] >= mismatch_t else SPEAKING), j, p[j]
        else:
            state[t] = OFFSCREEN
    e = np.diff(np.concatenate([[0], (state == MISMATCH).astype(np.int8), [0]]))
    for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
        if b - a < min_mismatch_s * FPS:
            state[a:b], who[a:b], lip[a:b] = OFFSCREEN, -1, np.nan
    return {"lip": lip, "state": state, "who": who}


def window_owner(who: np.ndarray, state: np.ndarray, a: int, b: int, offscreen_share: float = 0.8) -> int:
    """Which face is responsible for the speech in frames [a, b)?

    -2: no speech in the window (the caller decides), -1: nobody (the speech is mostly
    off-screen, >= offscreen_share of it, or people talk at once), else the face index that
    speaks most of the on-screen speech."""
    st = state[a:b]
    sp = np.isin(st, (SPEAKING, MISMATCH, OFFSCREEN, OVERLAP)).sum()
    if sp == 0:
        return -2
    if (st == OFFSCREEN).sum() >= offscreen_share * sp:
        return -1
    w = who[a:b][np.isin(st, (SPEAKING, MISMATCH))]
    if len(w) == 0:
        return -1
    vals, cnt = np.unique(w, return_counts=True)
    return int(vals[np.argmax(cnt)])


def to_segments(state: np.ndarray, who: np.ndarray, labels: list[str], fps: int = FPS,
                min_s: float = 0.3) -> list[tuple[float, float, str]]:
    """Speaker timeline as [(start_s, end_s, text)] ('Person 1 speaking', 'off-screen voice' ...)."""
    def text(s, w):
        if s == SPEAKING:
            return f"{labels[w]} speaking"
        if s == MISMATCH:
            return f"{labels[w]}: lips do not match the voice"
        if s == OFFSCREEN:
            return "off-screen voice"
        if s == OVERLAP:
            return "people talking at once"
        return None
    out, cur, start = [], None, 0
    for t in range(len(state) + 1):
        lab = text(int(state[t]), int(who[t])) if t < len(state) else None
        if lab != cur:
            if cur is not None and (t - start) / fps >= min_s:
                if out and out[-1][2] == cur and start / fps - out[-1][1] < 0.8:
                    out[-1] = (out[-1][0], t / fps, cur)
                else:
                    out.append((start / fps, t / fps, cur))
            cur, start = lab, t
    return out
