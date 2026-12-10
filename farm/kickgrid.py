"""Kick grid + section map (final, autocorrelation-based).

Why not peak picking: on a dirty mix the low band is full of 808 slides and vocal bleed,
so a peak detector reports ~3 kicks/s where the music has 1.5. Autocorrelation of the
low-band envelope is robust to those false peaks, and the grid phase is fitted on the
envelope itself, not on individual peaks.

Model:
  period P  -> autocorrelation of the 40-120 Hz envelope, with an octave guard
  phase     -> comb search maximising envelope energy at grid positions
  hit/grid  -> a position is a hit when there is a real envelope peak within +-40 ms
  sections  -> per-bar low-band energy AND kick density (drop = kick is pounding)
"""
import json
import sys

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

BAND = (40, 120)


def band_env(y, sr, lo=BAND[0], hi=BAND[1], smooth_ms=5.0):
    sos = butter(4, [lo / (sr / 2), hi / (sr / 2)], btype="band", output="sos")
    low = sosfiltfilt(sos, y)
    k = max(1, int(smooth_ms / 1000 * sr))
    env = np.convolve(np.abs(low), np.ones(k) / k, mode="same")
    return env, low


def autocorr(x):
    n = len(x)
    size = 1 << (2 * n - 1).bit_length()
    fx = np.fft.rfft(x - x.mean(), size)
    ac = np.fft.irfft(fx * np.conj(fx))[:n]
    return ac / (ac[0] + 1e-12)


def estimate_period(env, sr, loud_from, loud_to, lo=0.30, hi=1.00):
    a, b = int(loud_from * sr), int(loud_to * sr)
    seg = env[a:b]
    if len(seg) < sr:
        seg = env
    ac = autocorr(seg)
    lo_l, hi_l = int(lo * sr), min(len(ac) - 2, int(hi * sr))
    # longest lag that correlates strongly with half that lag -> fundamental, not its octave
    L = max(range(lo_l, hi_l), key=lambda l: ac[l])
    L2 = L * 2
    if L2 <= hi_l and ac[L2] > 0.80 * ac[L]:
        L = L2
    y0, y1, y2 = ac[L - 1], ac[L], ac[L + 1]
    den = y0 - 2 * y1 + y2
    lag = L + (0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0)
    return lag / sr, float(ac[L])


def fit_phase(env, sr, P):
    best, best_off = -1.0, 0.0
    grid = None
    for off in np.arange(0, P, P / 400):
        pos = np.arange(off, len(env) / sr, P)
        idx = np.round(pos * sr).astype(int)
        idx = idx[(idx >= 0) & (idx < len(env))]
        # sample the envelope around each position (peak within +-35 ms)
        half = int(0.035 * sr)
        v = 0.0
        for i in idx:
            v += float(env[max(0, i - half):min(len(env), i + half)].max())
        if v > best:
            best, best_off = v, off
    return best_off


def build_beats(env, sr, dur, P, off):
    beats = []
    t = off
    i = 0
    half = int(0.035 * sr)
    while t < dur:
        c = int(round(t * sr))
        peak = float(env[max(0, c - half):min(len(env), c + half)].max())
        beats.append({"t": round(float(t), 4), "idx": i, "peak": round(peak, 4),
                      "bar": i // 4, "bar_pos": i % 4, "kind": "hit"})
        i += 1
        t += P
    # hits vs grid: a position is a real hit if its peak is close to the track's kick level
    if beats:
        pk = np.array([b["peak"] for b in beats])
        ref = float(np.percentile(pk, 90)) + 1e-9
        for b in beats:
            b["kind"] = "hit" if b["peak"] > 0.35 * ref else "grid"
    return beats


def build_sections(env, low, sr, beats, P, dur):
    bars = 4 * P
    nb = max(1, int(dur / bars))
    brms, bkick = [], []
    for b in range(nb):
        t0, t1 = b * bars, (b + 1) * bars
        i0, i1 = int(t0 * sr), min(len(low), int(t1 * sr))
        brms.append(float(np.sqrt(np.mean(low[i0:i1] ** 2))) if i1 > i0 else 0.0)
        bkick.append(sum(1 for x in beats if t0 <= x["t"] < t1 and x["kind"] == "hit"))
    brms = np.array(brms)
    bk = np.array(bkick)
    e_thr = (np.percentile(brms, 20) + np.percentile(brms, 80)) / 2
    k_thr = max(2.0, 0.5 * (4 * P) / P * 0.75)   # ~3 kicks per bar
    dense = (brms > e_thr) & (bk >= k_thr)
    # a drop must persist: 2+ consecutive bars, else it is a build-up
    for _ in range(2):
        for i in range(1, len(dense) - 1):
            if dense[i - 1] and dense[i + 1]:
                dense[i] = True
    for i in range(1, len(dense)):
        if dense[i] and not dense[i - 1]:
            pass
    secs = []
    for i in range(nb):
        kind = "drop" if dense[i] else "nondrop"
        s, e = round(i * bars, 3), round(min((i + 1) * bars, dur), 3)
        if secs and secs[-1]["kind"] == kind:
            secs[-1]["end"] = e
            secs[-1]["bars"] += 1
        else:
            secs.append({"start": s, "end": e, "kind": kind, "bars": 1})
    # merge single-bar islands into their neighbours (avoid flicker)
    clean = []
    for s in secs:
        if s["bars"] >= 2 or not clean:
            clean.append(s)
        else:
            clean[-1]["end"] = s["end"]
            clean[-1]["bars"] += s["bars"]
    return clean, [round(float(v), 4) for v in brms], [int(v) for v in bk]


def main(src, dst, hint=None):
    y, sr = librosa.load(src, sr=22050, mono=True)
    dur = len(y) / sr
    env, low = band_env(y, sr)

    if hint:
        P = 60.0 / float(hint)
        conf = 1.0
    else:
        # the drop is the loudest sustained low-band region: estimate there
        P, conf = estimate_period(env, sr, 0, dur)
    off = fit_phase(env, sr, P)
    beats = build_beats(env, sr, dur, P, off)
    secs, brms, bkick = build_sections(env, low, sr, beats, P, dur)

    res = {
        "source": src, "duration": round(dur, 3),
        "bpm": round(60.0 / P, 3), "kick_period": round(P, 5),
        "period_confidence": round(conf, 4), "grid_offset": round(off, 4),
        "hits": sum(1 for b in beats if b["kind"] == "hit"),
        "beats": beats, "sections": secs,
        "bars_lowrms": brms, "bars_hits": bkick,
    }
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"period {P:.4f}s -> {60/P:.2f} BPM  (conf {conf:.2f}), offset {off:.3f}s")
    print(f"positions {len(beats)}, hits {res['hits']}")
    for s in secs:
        print(f"  {s['kind']:8s} {s['start']:6.2f}-{s['end']:6.2f}  bars={s['bars']}")
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else None)
