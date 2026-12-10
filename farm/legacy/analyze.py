"""Audio analysis: tempo, beat grid, downbeats, strength, sections.

Pure numpy (no librosa). Decoding is done upstream by ffmpeg -> mono wav.
Output is a JSON contract consumed by plan.py.
"""
import json
import sys
import wave

import numpy as np

N_FFT = 1024
HOP = 256


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def spectrogram(x):
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad + N_FFT))
    n = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = xp[idx] * np.hanning(N_FFT)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)


def band_flux(mag, sr, lo, hi):
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    sel = (freqs >= lo) & (freqs < hi)
    b = mag[:, sel]
    lb = np.log1p(10.0 * b)
    d = np.diff(lb, axis=0, prepend=lb[:1])
    return np.maximum(d, 0).mean(axis=1)


def smooth(v, k):
    if k <= 1:
        return v
    ker = np.hanning(k + 2)[1:-1]
    ker /= ker.sum()
    return np.convolve(v, ker, mode="same")


def zscore(v):
    s = v.std()
    return (v - v.mean()) / s if s > 1e-9 else v * 0.0


def estimate_tempo(env, fps, lo=60.0, hi=200.0):
    e = zscore(env)
    e = np.maximum(e, 0)
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-9)
    min_lag = max(2, int(round(fps * 60.0 / hi)))
    max_lag = min(len(ac) - 1, int(round(fps * 60.0 / lo)))
    best, best_score, lag_scores = None, -1e9, {}
    for lag in range(min_lag, max_lag + 1):
        # sum autocorr at lag and its 2nd/4th multiples (harmonic support)
        s = ac[lag]
        for m in (2, 3, 4):
            j = lag * m
            if j < len(ac):
                s += 0.5 * ac[j] / m
        bpm = 60.0 * fps / lag
        prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.8) ** 2)
        sc = s * prior
        lag_scores[lag] = sc
        if sc > best_score:
            best_score, best = sc, lag
    if best is None:
        best = int(round(fps * 60.0 / 120.0))
    # parabolic refinement around best lag
    lag = float(best)
    if 1 <= best < len(ac) - 1:
        y0, y1, y2 = lag_scores.get(best - 1, 0), lag_scores[best], lag_scores.get(best + 1, 0)
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            lag = best + 0.5 * (y0 - y2) / den
    return 60.0 * fps / lag, ac


def track_beats(env, period_frames):
    n = len(env)
    p = period_frames
    best_off, best_val = 0, -1e18
    for off_f in np.arange(0.0, p, 0.25):
        pos = np.arange(off_f, n, p)
        if len(pos) < 4:
            continue
        w = np.ones(len(pos))
        val = float(np.dot(env[np.round(pos).astype(int)], w))
        val /= len(pos) ** 0.5
        if val > best_val:
            best_val, best_off = val, off_f
    pos = np.arange(best_off, n, p)
    beats = []
    snap = max(1, int(round(p * 0.08)))
    for q in pos:
        i = int(round(q))
        a, b = max(0, i - snap), min(n, i + snap + 1)
        j = a + int(np.argmax(env[a:b]))
        beats.append(j)
    return beats


def analyze(wav_path, bpm_hint=None):
    x, sr = read_wav(wav_path)
    dur = len(x) / sr
    mag = spectrogram(x)
    fps = sr / HOP

    broadband = band_flux(mag, sr, 30, 11000)
    bass = band_flux(mag, sr, 30, 160)
    mid = band_flux(mag, sr, 300, 4000)
    high = band_flux(mag, sr, 4000, 11000)

    env = zscore(smooth(broadband, 3))
    env = np.maximum(env, 0)

    if bpm_hint:
        bpm = float(bpm_hint)
    else:
        bpm, _ = estimate_tempo(env, fps)
    p = 60.0 * fps / bpm
    if p < 4:
        bpm, p = bpm / 2.0, p * 2

    beat_frames = track_beats(env, p)
    if len(beat_frames) < 2:
        raise RuntimeError("beat tracking failed")

    bass_s = zscore(smooth(bass, 3))
    high_s = zscore(smooth(high, 3))
    ebb = np.array([bass_s[f] for f in beat_frames])
    envb = np.array([env[f] for f in beat_frames])
    score = 0.6 * envb + 0.4 * ebb

    # downbeat phase: which of 4 positions carries the most bass energy
    phase_scores = [float(np.mean(ebb[k::4])) for k in range(4)]
    downphase = int(np.argmax(phase_scores))

    # energy sections (1s RMS)
    win = int(sr)
    rms = np.array([np.sqrt(np.mean(x[i:i + win] ** 2) + 1e-12) for i in range(0, len(x), win)])

    thr_hi = np.quantile(score, 0.72)
    thr_lo = np.quantile(score, 0.35)

    beats = []
    for k, f in enumerate(beat_frames):
        sc = float(score[k])
        kind = "strong" if (sc >= thr_hi or (k % 4) == downphase) else ("medium" if sc >= thr_lo else "weak")
        beats.append({
            "t": round(f * HOP / sr, 4),
            "idx": k,
            "bar_pos": (k - downphase) % 4,
            "score": round(sc, 3),
            "bass": round(float(ebb[k]), 3),
            "high": round(float(high_s[f]), 3),
            "kind": kind,
        })

    sections = []
    if len(rms) > 2:
        base = np.median(rms)
        cur = {"start": 0.0, "energy": float(rms[0])}
        for i in range(1, len(rms)):
            jump = abs(rms[i] - rms[i - 1]) / (base + 1e-9)
            if jump > 0.45 and i > 2:
                cur["end"] = float(i)
                sections.append(cur)
                cur = {"start": float(i), "energy": float(rms[i])}
        cur["end"] = float(len(rms))
        sections.append(cur)

    return {
        "source": wav_path,
        "sr": sr,
        "duration": round(dur, 4),
        "bpm": round(bpm, 2),
        "beat_period": round(p * HOP / sr, 4),
        "downbeat_phase": downphase,
        "beats": beats,
        "sections": sections,
        "rms": [round(float(v), 5) for v in rms],
    }


if __name__ == "__main__":
    res = analyze(sys.argv[1], bpm_hint=sys.argv[3] if len(sys.argv) > 3 else None)
    out = sys.argv[2] if len(sys.argv) > 2 else "-"
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if out == "-":
        print(txt)
    else:
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt)
        strong = sum(1 for b in res["beats"] if b["kind"] == "strong")
        print(f"bpm={res['bpm']} beats={len(res['beats'])} strong={strong} dur={res['duration']}s -> {out}")
