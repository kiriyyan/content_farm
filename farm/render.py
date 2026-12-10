"""Renderer: execute a cut plan with ffmpeg.

Two passes:
  1. each shot -> a frame-exact normalized segment (so cuts land on the beat)
  2. concat (stream copy) -> mux with the track
Effects are per-segment ffmpeg filters, which keeps the graph small and parallel.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

FFMPEG = None
FFPROBE = None


def run(cmd, **kw):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}):\n{p.stdout.decode('utf-8', 'replace')[-3000:]}")
    return p.stdout.decode("utf-8", "replace")


def probe_duration(path):
    out = run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip().splitlines()[0])


def zoom_expr(settle):
    return None


def shot_filter(shot, fps, w, h, up=1.5):
    ws, hs = int(w * up) // 2 * 2, int(h * up) // 2 * 2
    nf = shot["frames"]
    eff = shot["effect"]
    if eff in ("punch", "punch_strong"):
        amp = 0.16 if eff == "punch_strong" else 0.11
        rate = 0.12 if eff == "punch_strong" else 0.18
        # ease-out: z(t) = 1 + A*(1-p)^3, p = on / decay_frames
        z = f"1+{amp}*pow(max(0,1-on/{max(2, int(nf*rate))}),3)"
    elif eff == "micro":
        z = "1.07"
    else:
        # slow drift, ease-in-out
        z = f"1.0+0.045*0.5*(1-cos(PI*on/{max(1, nf)}))"
    focus = shot.get("focus", 0.5)
    cx = f"{focus:.4f}*iw-{ws // 2}"
    parts = [
        f"scale={ws}:{hs}:force_original_aspect_ratio=increase",
        f"crop={ws}:{hs}:x='clip({cx}\\,0\\,iw-{ws})':y=0",
        (f"zoompan=z='{z}':d=1"
         f":x='clip(iw*0.5-(iw/zoom)*0.5\\,0\\,iw-iw/zoom)'"
         f":y='clip(ih*0.5-(ih/zoom)*0.5\\,0\\,ih-ih/zoom)'"
         f":s={w}x{h}:fps={fps}"),
    ]
    if shot.get("flash") == "white":
        parts.append("fade=t=in:st=0:d=0.06:color=white")
    elif shot.get("flash") == "black":
        parts.append("fade=t=in:st=0:d=0.05:color=black")
    parts.append("format=yuv420p")
    return ",".join(parts)


def render_segment(shot, idx, plan, workdir):
    fps, w, h = plan["fps"], plan["width"], plan["height"]
    out = os.path.join(workdir, f"seg_{idx:04d}.mp4")
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-stream_loop", "3", "-ss", f"{shot['in']:.4f}", "-t", f"{shot['dur'] + 0.5:.4f}",
        "-i", shot["clip"],
        "-an", "-vf", shot_filter(shot, fps, w, h),
        "-frames:v", str(shot["frames"]),
        "-r", str(fps),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-threads", "2",
        out,
    ]
    run(cmd)
    return out


def render(plan, audio_wav, out_path, workdir, workers=3):
    os.makedirs(workdir, exist_ok=True)
    shots = plan["shots"]
    print(f"[render] {len(shots)} shots -> segments ({workers} workers)", flush=True)
    segs = [None] * len(shots)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(render_segment, s, i, plan, workdir): i for i, s in enumerate(shots)}
        done = 0
        for f in futs:
            pass
        for f, i in futs.items():
            segs[i] = f.result()
            done += 1
            if done % 10 == 0 or done == len(shots):
                print(f"[render] segments {done}/{len(shots)}", flush=True)

    lst = os.path.join(workdir, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for s in segs:
            f.write(f"file '{s.replace(chr(92), '/')}'\n")
    base = os.path.join(workdir, "base.mp4")
    run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", base])

    total = sum(s["dur"] for s in shots)
    print(f"[render] mux audio ({total:.1f}s) -> {out_path}", flush=True)
    run([FFMPEG, "-y", "-v", "error", "-i", base, "-i", audio_wav,
         "-map", "0:v:0", "-map", "1:a:0",
         "-af", "loudnorm=I=-14:TP=-1.0:LRA=11",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
         out_path])
    return out_path


def contact_sheet(plan, video, out_png, cols=6):
    shots = plan["shots"]
    picks = []
    for s in shots[: cols * 4]:
        picks.append(s["start"] + s["dur"] * 0.5)
    args = []
    for t in picks:
        args += ["-ss", f"{t:.3f}", "-i", video]
    n = len(picks)
    filt = "".join(f"[{i}:v]scale=270:480,drawtext=text='{i+1}':fontsize=28:fontcolor=yellow:x=8:y=8:box=1:boxcolor=black@0.6[v{i}];" for i in range(n))
    lay = "".join(f"[v{i}]" for i in range(n))
    rows = (n + cols - 1) // cols
    filt += f"{lay}xstack=inputs={n}:layout=" + "|".join(
        f"{(i%cols)*270}_{(i//cols)*480}" for i in range(n)) + f":fill=black[out]"
    run([FFMPEG, "-y", "-v", "error", *args, "-filter_complex", filt,
         "-map", "[out]", "-frames:v", "1", out_png])
    return out_png


if __name__ == "__main__":
    FFMPEG, FFPROBE = sys.argv[4], sys.argv[5]
    plan = json.load(open(sys.argv[1], encoding="utf-8"))
    render(plan, sys.argv[2], sys.argv[3], os.path.join(os.path.dirname(sys.argv[3]), "_work"))
