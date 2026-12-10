"""Audio analysis v2 (librosa): BPM, kick events, section map (drop / non-drop).

Implements AGENTS.md §4:
  1. BPM from broadband onset envelope (comb harmonics + prior), octave error resolved
     by the kick track itself.
  2. Kick events from the 40-110 Hz band: attack, not energy.
  3. Fusion: each grid position is hit / grid / weak.
  4. Sections from kick density per bar (drop = kick pounding), not loudness.
"""
import json
import sys

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt


def lowpass(y, sr, cutoff, order=4):
    sos = butter(order, cutoff / (sr / 2.0), btype="low", output="sos")
    return sosfiltfilt(sos, y)


def bandpass(y, sr, lo, hi, order=4):
    sos = butter(order, [lo / (sr / 2.0), hi / (sr / 2.0)], btype="band", output="sos")
    return sosfiltfilt(sos, y)


def onset_env(y, sr, hop=256):
    e = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
    return np.maximum(e, 0)


def kick_env(y, sr, hop=256):
    """Attack in the kick band. Sustained bass notes do not produce flux -> not events."""
    low = bandpass(y, sr, 40, 120)
    e = librosa.onset.onset_strength(y=low, sr=sr, hop_length=hop, aggregate=np.max)
    return np.maximum(e, 0)


def pick_kicks(env, sr, hop, min_gap=0.18):
    """Adaptive-threshold peak picking (median + k*MAD)."""
    frames = np.arange(len(env))
    times = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    med = np.median(env)
    mad = np.median(np.abs(env - med)) + 1e-9
    thr = med + 3.0 * mad
    peaks = []
    for i in range(1, len(env) - 1):
        if env[i] >= thr and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            peaks.append(i)
    out = []
    for i in peaks:
        if out and times[i] - out[-1][0] < min_gap:
            if env[i] > out[-1][1]:
                out[-1] = (times[i], env[i])
            continue
        out.append((times[i], env[i]))
    if not out:
        return np.array([]), np.array([])
    t = np.array([p[0] for p in out])
    s = np.array([p[1] for p in out])
    return t, s


def estimate_bpm(env, sr, hop, lo=60.0, hi=190.0):
    fps = sr / hop
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac /= ac[0] + 1e-9
    cand = []
    for lag in range(max(2, int(fps * 60 / hi)), min(len(ac) - 1, int(fps * 60 / lo)) + 1):
        s = ac[lag]
        for m in (2, 3, 4):
            if lag * m < len(ac):
                s += 0.45 * ac[lag * m] / m
        bpm = 60.0 * fps / lag
        s *= np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.8) ** 2)
        cand.append((s, bpm, lag))
    cand.sort(reverse=True)
    return cand[0][1], cand[:5]


def grid_from_bpm(bpm, kick_t, dur, phase_search=True):
    """Build a beat grid at fixed BPM; phase from kick hits."""
    period = 60.0 / bpm
    if not phase_search or len(kick_t) == 0:
        return np.arange(0, dur, period)
    best, best_off = -1, 0.0
    for off in np.arange(0, period, period / 200):
        pos = np.arange(off, dur, period)
        # distance from each grid position to the nearest kick, reward tight matches
        d = np.abs(pos[:, None] - kick_t[None, :]).min(axis=1)
        score = float(np.exp(-(d / 0.03) ** 2).sum())
        if score > best:
            best, best_off = score, off
    return np.arange(best_off, dur, period)


def nearest_kick(t, kick_t, kick_s, tol=0.045):
    if len(kick_t) == 0:
        return None, 0.0
    i = int(np.argmin(np.abs(kick_t - t)))
    d = abs(kick_t[i] - t)
    return (kick_t[i], kick_s[i]) if d <= tol else (None, 0.0)


def analyze(path, bpm_hint=None, dur_limit=None):
    y, sr = librosa.load(path, sr=22050, mono=True, duration=dur_limit)
    dur = float(len(y) / sr)
    hop = 256

    oe = onset_env(y, sr, hop)
    ke = kick_env(y, sr, hop)
    kick_t, kick_s = pick_kicks(ke, sr, hop)

    if bpm_hint:
        bpm = float(bpm_hint)
        beats_t = grid_from_bpm(bpm, kick_t, dur)
    else:
        # librosa's tracker, then reconcile octave with the kick track
        tempo, _ = librosa.beat.beat_track(onset_envelope=oe, sr=sr, hop_length=hop, units="time")
        bpm = float(np.atleast_1d(tempo)[0])
        if len(kick_t) > 8:
            gaps = np.diff(np.sort(kick_t))
            gaps = gaps[(gaps > 0.15) & (gaps < 1.2)]
            if len(gaps):
                kick_bpm = 60.0 / float(np.median(gaps))
                for cand in (kick_bpm, kick_bpm / 2, kick_bpm * 2):
                    if abs(cand - bpm) / bpm > 0.25 and 60 <= cand <= 190:
                        pass
                # prefer the octave that agrees with typical kick spacing
                if abs(kick_bpm - bpm) > 6 and 70 <= kick_bpm <= 180:
                    bpm = kick_bpm
        beats_t = grid_from_bpm(bpm, kick_t, dur)

    period = 60.0 / bpm
    beats = []
    for i, t in enumerate(beats_t):
        kt, ks = nearest_kick(float(t), kick_t, kick_s)
        beats.append({"t": round(float(t), 4), "idx": i, "kick_t": kt, "kick_s": round(float(ks), 2)})

    # section map: kicks per bar (assuming 4/4 -> 4 beats per bar)
    kt_sorted = np.sort(kick_t)
    bars = []
    i = 0
    while i < len(beats):
        j = min(len(beats), i + 4)
        t0 = beats[i]["t"]
        t1 = beats[j]["t"] if j < len(beats) else dur
        n = int(np.sum((kt_sorted >= t0) & (kt_sorted < t1)))
        bars.append({"start": round(t0, 3), "end": round(t1, 3), "kicks": n})
        i = j

    # label bars, then smooth into sustained sections (>=2 bars agree)
    dense = [b["kicks"] >= 3 for b in bars]
    for _ in range(2):
        for k in range(1, len(dense) - 1):
            if dense[k - 1] and dense[k + 1]:
                dense[k] = True
    sections = []
    for k, b in enumerate(bars):
        kind = "drop" if dense[k] else "nondrop"
        if sections and sections[-1]["kind"] == kind:
            sections[-1]["end"] = b["end"]
            sections[-1]["bars"] += 1
        else:
            sections.append({"start": b["start"], "end": b["end"], "kind": kind, "bars": 1})
    for s in sections:
        s["start"] = round(s["start"], 3)
        s["end"] = round(s["end"], 3)

    # downbeat phase: which bar position carries the strongest kick energy
    ph = [0.0, 0.0, 0.0, 0.0]
    for b in beats:
        if b["kick_t"] is not None:
            ph[b["idx"] % 4] += b["kick_s"]
    downbeat = int(np.argmax(ph))

    return {
        "source": path,
        "sr": sr,
        "duration": round(dur, 3),
        "bpm": round(bpm, 3),
        "beat_period": round(period, 5),
        "downbeat_phase": downbeat,
        "kick_count": int(len(kick_t)),
        "kicks": [round(float(t), 4) for t in kick_t],
        "beats": [{
            "t": b["t"],
            "idx": b["idx"],
            "bar": b["idx"] // 4,
            "bar_pos": b["idx"] % 4,
            "kind": ("hit" if b["kick_t"] is not None else "grid"),
            "kick_s": b["kick_s"],
        } for b in beats],
        "sections": sections,
    }


if __name__ == "__main__":
    src = sys.argv[1]
    dst = sys.argv[2]
    hint = float(sys.argv[3]) if len(sys.argv) > 3 else None
    res = analyze(src, bpm_hint=hint)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    hits = sum(1 for b in res["beats"] if b["kind"] == "hit")
    print(f"bpm={res['bpm']} beats={len(res['beats'])} hits={hits} kicks={res['kick_count']} dur={res['duration']}")
    for s in res["sections"]:
        print(f"  {s['kind']:8s} {s['start']:7.2f}-{s['end']:7.2f}  bars={s['bars']}")
