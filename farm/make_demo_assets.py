"""Generate demo assets: a synthetic 150 BPM track + 8 distinct clips.

Only used to prove the pipeline end-to-end without external footage.
"""
import os
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SR = 44100
BPM = 150.0
BEAT = 60.0 / BPM
BARS = 16
DUR = BARS * 4 * BEAT


def env_adsr(n, a=0.005, d=0.08, s=0.0, r=0.02):
    t = np.arange(n) / SR
    return np.exp(-t / max(1e-4, d))


def kick():
    n = int(0.32 * SR)
    t = np.arange(n) / SR
    f = 120 * np.exp(-t / 0.035) + 46
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / 0.11)


def snare(rng):
    n = int(0.22 * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n) * np.exp(-t / 0.055)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.04)
    return 0.75 * noise + 0.35 * tone


def hat(rng):
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    x = rng.standard_normal(n) * np.exp(-t / 0.012)
    return np.diff(np.concatenate([[0], x])) * 0.5


def synth(track, t0, sig, gain=1.0):
    i = int(round(t0 * SR))
    j = min(len(track), i + len(sig))
    if i < len(track):
        track[i:j] += sig[: j - i] * gain


def bass_note(f, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    saw = 2 * ((f * t) % 1.0) - 1.0
    return (0.6 * np.sin(2 * np.pi * f * t) + 0.4 * saw) * env_adsr(n, d=0.18)


def build_track(path):
    rng = np.random.default_rng(11)
    n = int(DUR * SR)
    tr = np.zeros(n)
    K, S, H = kick(), snare(rng), hat(rng)
    roots = [55.0, 55.0, 73.42, 65.41]
    total_beats = int(BARS * 4)
    for b in range(total_beats):
        t = b * BEAT
        bar = b // 4
        drop = bar >= 8
        synth(tr, t, K, 0.95 if drop else 0.45)
        if b % 4 in (1, 3):
            synth(tr, t, S, 0.55 if drop else 0.22)
        for k in range(4):
            synth(tr, t + k * BEAT / 4, H, 0.16 if drop else 0.07)
        # bass on 8ths
        if drop or bar >= 4:
            f = roots[bar % 4]
            for k in range(2):
                synth(tr, t + k * BEAT / 2, bass_note(f, BEAT / 2), 0.5 if drop else 0.22)
        # lead arp in the drop only
        if drop:
            f = roots[bar % 4] * 8
            for k in range(4):
                nn = int(BEAT / 4 * 0.9 * SR)
                tt = np.arange(nn) / SR
                sig = np.sign(np.sin(2 * np.pi * f * (1 + k * 0.25) * tt)) * np.exp(-tt / 0.05)
                synth(tr, t + k * BEAT / 4, sig, 0.10)
    tr = np.tanh(tr * 1.1)
    tr /= max(1e-9, np.abs(tr).max())
    tr *= 0.89
    st = np.stack([tr, np.roll(tr, 37)], axis=1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((st * 32767).astype("<i2").tobytes())
    return path


FONT = r"C:\Windows\Fonts\arialbd.ttf"

SPECS = [
    ("mandelbrot", "mandelbrot=size=1280x720:rate=30", "hue=h=200:s=0.5"),
    ("cellauto", "cellauto=size=1280x720:rate=30:rule=110:scroll=1", "hue=h=120:s=0.7"),
    ("life", "life=size=1280x720:rate=30:mold=10:ratio=0.15", "hue=h=20:s=0.6"),
    ("testsrc2", "testsrc2=size=1280x720:rate=30", "eq=saturation=0.4:contrast=1.2"),
    ("gradients", "gradients=size=1280x720:rate=30:c0=0x1b2a6b:c1=0x000000:speed=0.02", "hue=h=30:s=0.3"),
    ("smptebars", "smptebars=size=1280x720:rate=30", "eq=brightness=-0.12:saturation=0.7"),
    ("rgbtestsrc", "rgbtestsrc=size=1280x720:rate=30", "hue=h=300:s=0.5"),
    ("plasma", "color=c=0x101014:size=1280x720:rate=30", "noise=alls=14:allf=t+u"),
]


def build_clip(ffmpeg, out_dir, idx, spec):
    name, src, grade = spec
    out = os.path.join(out_dir, f"clip_{idx:02d}_{name}.mp4")
    label = f"SCENE {idx + 1}"
    vf = (
        f"{grade},scale=1280:720,vignette=PI/5,"
        f"drawtext=fontfile='{FONT}':text='{label}':fontsize=64:fontcolor=white:"
        f"x=w*0.06:y=h*0.80:box=1:boxcolor=black@0.45:boxborderw=14"
    )
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i", f"{src}:d=8",
           "-vf", vf, "-t", "8", "-r", "30", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return out


def main():
    ffmpeg = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    audio = os.path.join(out_dir, "demo_track.wav")
    build_track(audio)
    print("audio:", audio, f"{DUR:.1f}s {BPM} BPM")
    with ThreadPoolExecutor(max_workers=4) as ex:
        clips = list(ex.map(lambda p: build_clip(ffmpeg, out_dir, p[0], p[1]), enumerate(SPECS)))
    for c in clips:
        print("clip:", c)


if __name__ == "__main__":
    main()
