"""CLI: audio + clip folder -> beat-synced edit.

    python make_edit.py --audio track.mp3 --clips ./clips --out edit.mp4
"""
import argparse
import glob
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import plan as P  # noqa: E402
import render as R  # noqa: E402

FF = os.environ.get("FFMPEG", r"C:\Content_farm\tools\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe")
FP = os.environ.get("FFPROBE", r"C:\Content_farm\tools\ffmpeg-9.1-essentials_build\bin\ffprobe.exe")
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def sh(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(p.stdout.decode("utf-8", "replace")[-2000:])


def collect_clips(path):
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in sorted(os.listdir(path))]
    else:
        files = sorted(glob.glob(path))
    clips = []
    for f in files:
        if os.path.splitext(f)[1].lower() in VIDEO_EXT:
            d = R.probe_duration(f)
            if d > 0.4:
                clips.append({"path": os.path.abspath(f), "duration": round(d, 3), "name": os.path.basename(f)})
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--w", type=int, default=1080)
    ap.add_argument("--h", type=int, default=1920)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bpm", type=float, default=None)
    ap.add_argument("--no-micro", action="store_true")
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()

    R.FFMPEG, R.FFPROBE = FF, FP
    work = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_work")
    os.makedirs(work, exist_ok=True)

    clips = collect_clips(a.clips)
    if not clips:
        sys.exit(f"no video files found in {a.clips}")
    print(f"[clips] {len(clips)} sources")

    ana_wav = os.path.join(work, "analysis.wav")
    mux_wav = os.path.join(work, "master.wav")
    sh([FF, "-y", "-v", "error", "-i", a.audio, "-ac", "1", "-ar", "22050", ana_wav])
    sh([FF, "-y", "-v", "error", "-i", a.audio, "-ac", "2", "-ar", "44100", mux_wav])

    ana = A.analyze(ana_wav, bpm_hint=a.bpm)
    json.dump(ana, open(os.path.join(os.path.dirname(a.out), "analysis.json"), "w", encoding="utf-8"), indent=1)
    strong = sum(1 for b in ana["beats"] if b["kind"] == "strong")
    print(f"[analysis] bpm={ana['bpm']} dur={ana['duration']}s beats={len(ana['beats'])} strong={strong}")

    pl = P.build_plan(ana, clips, fps=a.fps, width=a.w, height=a.h, seed=a.seed,
                      allow_micro=not a.no_micro)
    plan_path = os.path.join(os.path.dirname(a.out), "plan.json")
    json.dump(pl, open(plan_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[plan] {pl['stats']}")

    R.render(pl, mux_wav, a.out, work)
    print(f"[done] {a.out}")
    if a.sheet:
        print(R.contact_sheet(pl, a.out, os.path.join(os.path.dirname(a.out), "sheet.png")))


if __name__ == "__main__":
    main()
