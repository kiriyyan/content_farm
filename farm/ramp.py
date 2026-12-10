"""Speed-ramp shot: starts faster than real time, decelerates into slow motion.

Exact frame selection instead of timestamp algebra. The source is first interpolated to
INTERP_FPS, then each output frame picks one interpolated frame by index:

    speed in output time: v(u) = v0 + (v1 - v0) * u / T_out
    source consumed:      g(u) = v0*u + (v1-v0)*u^2/(2*T_out)
    picked frame:         n(u) = round(g(u) * INTERP_FPS)

setpts-based formulas are compact but silently compress the curve (measured 1.15->0.52
when asking for 1.42->0.28); an explicit index list is verifiable and cannot drift.
"""
import subprocess
import sys

FF = r"C:\Content_farm\tools\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe"
INTERP_FPS = 240


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(p.stdout.decode("utf-8", "replace")[-3000:])


def source_span(v0, v1, t_out):
    """Seconds of source needed to fill t_out at the given ramp."""
    return t_out * (v0 + v1) / 2.0


def frame_indices(v0, v1, t_out, fps=60):
    """Index of the interpolated frame to show for every output frame."""
    out = []
    for k in range(int(round(t_out * fps))):
        u = k / fps
        g = v0 * u + (v1 - v0) * u * u / (2.0 * t_out)
        out.append(max(0, int(round(g * INTERP_FPS))))
    # keep strictly increasing (a stalled index would freeze the frame)
    for i in range(1, len(out)):
        if out[i] <= out[i - 1]:
            out[i] = out[i - 1] + 1
    return out


def select_expr(indices):
    return "+".join(f"eq(n\\,{i})" for i in indices)


def ramp_filter(v0, v1, t_out, fps=60, w=1080, h=1920, mi="blend", focus=0.5):
    idx = frame_indices(v0, v1, t_out, fps)
    ws, hs = int(w * 1.5) // 2 * 2, int(h * 1.5) // 2 * 2
    cx = f"{focus:.4f}*iw-{ws // 2}"
    vf = (
        f"scale={ws}:{hs}:force_original_aspect_ratio=increase,"
        f"crop={ws}:{hs}:x='clip({cx}\\,0\\,iw-{ws})':y=0,"
        f"minterpolate=fps={INTERP_FPS}:mi_mode={mi},"
        f"select='{select_expr(idx)}',"
        f"setpts=N/({fps}*TB),"
        f"scale={w}:{h},format=yuv420p"
    )
    return vf, source_span(v0, v1, t_out), idx


def render_shot(clip, start, t_out, out, v0=1.35, v1=0.30, mi="blend", focus=0.5, fps=60):
    vf, D, _ = ramp_filter(v0, v1, t_out, fps=fps, mi=mi, focus=focus)
    run([FF, "-y", "-v", "error", "-ss", f"{start:.4f}", "-t", f"{D + 0.10:.3f}",
         "-i", clip, "-an", "-vf", vf, "-frames:v", str(int(round(t_out * fps))),
         "-r", str(fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
         "-pix_fmt", "yuv420p", out])
    return D


def speed_curve(v0, v1, t_out, n=10):
    return [(k / (n - 1), v0 + (v1 - v0) * (k / (n - 1)), k / (n - 1) * t_out) for k in range(n)]


if __name__ == "__main__":
    clip, start, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    t_out = float(sys.argv[4]) if len(sys.argv) > 4 else 0.69
    v0 = float(sys.argv[5]) if len(sys.argv) > 5 else 1.35
    v1 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.30
    mi = sys.argv[7] if len(sys.argv) > 7 else "blend"
    D = render_shot(clip, start, t_out, out, v0=v0, v1=v1, mi=mi)
    print(f"source span {D:.3f}s -> {t_out:.3f}s, mi={mi}")
    for p, v, u in speed_curve(v0, v1, t_out):
        print(f"  {p*100:5.0f}%  speed {v:4.2f}x")
