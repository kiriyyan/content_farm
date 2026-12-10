"""Split sources into shots (PySceneDetect) and rank them by motion / brightness.

One sequential decode pass per video: PySceneDetect finds the cuts, then the same decoder
walk computes motion and brightness per shot. No per-frame seeking.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

cv2.setNumThreads(2)


def cut_shots(path, threshold=27.0, min_len=0.35):
    video = open_video(path)
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=int(min_len * video.frame_rate)))
    sm.detect_scenes(video, show_progress=False)
    scenes = sm.get_scene_list()
    return [{"idx": i, "start": round(s.get_seconds(), 3), "end": round(e.get_seconds(), 3)}
            for i, (s, e) in enumerate(scenes)]


def skin_ratio(frame):
    """Fraction of skin-toned pixels in the upper 60% — a proxy for 'character in frame'."""
    h, w = frame.shape[:2]
    top = frame[: int(h * 0.6), :]
    small = cv2.resize(top, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    skin = (((hh <= 22) | (hh >= 335)) & (ss > 90) & (vv > 90))
    return float(skin.mean())


def motion_profile(path, shots, sample_fps=8.0):
    """Sequential decode; motion = mean abs diff of 96x54 gray frames within a shot."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    step = max(1, int(round(fps / sample_fps)))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    # frame index -> shot index
    bounds = np.array([int(round(s["start"] * fps)) for s in shots] + [n_frames + 1])
    diffs = [[] for _ in shots]
    brights = [[] for _ in shots]
    skins = [[] for _ in shots]
    prev = None
    idx = 0
    shot_i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                while shot_i + 1 < len(shots) and idx >= bounds[shot_i + 1]:
                    shot_i += 1
                small = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
                brights[shot_i].append(float(g.mean()))
                skins[shot_i].append(skin_ratio(frame))
                if prev is not None and shot_i == prev[1]:
                    diffs[shot_i].append(float(np.abs(g - prev[0]).mean()))
                prev = (g, shot_i)
        idx += 1
    cap.release()
    for i, sh in enumerate(shots):
        sh["motion"] = round(float(np.mean(diffs[i])) if diffs[i] else 0.0, 3)
        sh["bright"] = round(float(np.mean(brights[i])) if brights[i] else 0.0, 2)
        sh["skin"] = round(float(np.mean(skins[i])) if skins[i] else 0.0, 4)
        sh["dur"] = round(sh["end"] - sh["start"], 3)
    return shots


def process(path):
    shots = cut_shots(path)
    shots = motion_profile(path, shots)
    print(f"  {os.path.basename(path)[:12]}: {len(shots)} shots", flush=True)
    return {"video": os.path.basename(path), "path": os.path.abspath(path), "shots": shots}


def main(src_dir, dst):
    files = [os.path.join(src_dir, f) for f in sorted(os.listdir(src_dir)) if f.lower().endswith(".mp4")]
    out = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for r in ex.map(process, files):
            out.append(r)
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"total shots: {sum(len(r['shots']) for r in out)} -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
