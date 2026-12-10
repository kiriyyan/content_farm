"""QC: do the cuts in the rendered file actually land on the planned kicks?

Detects scene changes in the output and, for every planned cut, measures the distance to
the nearest detected change. White flashes also register as scene changes, so the metric is
recall over planned cuts, not a 1:1 match of detections. Error above 1 frame is a defect.
"""
import json
import sys

import numpy as np
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector


def detect_cuts(path, threshold=20.0, min_len=0.08):
    v = open_video(path)
    fps = v.frame_rate
    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=threshold, min_scene_len=int(min_len * fps)))
    sm.detect_scenes(v, show_progress=False)
    return [s.seconds for s, _ in sm.get_scene_list()[1:]], fps


def main(video, plan_path, grid_path, out_json):
    plan = json.load(open(plan_path, encoding="utf-8"))
    grid = json.load(open(grid_path, encoding="utf-8"))
    fps = plan["fps"]
    intended = [(s["start"], s["section"]) for s in plan["shots"][1:]]
    kicks = np.array([b["t"] for b in grid["beats"] if b["kind"] == "hit"])

    cuts, vfps = detect_cuts(video)
    cuts_a = np.array(cuts) if cuts else np.array([0.0])

    per_section = {"drop": [], "nondrop": []}
    kick_d = []
    for t, sec in intended:
        d = float(np.abs(cuts_a - t).min()) * fps
        per_section[sec].append(d)
        if sec == "drop" and len(kicks):
            kick_d.append(float(np.abs(kicks - t).min()) * 1000.0)

    allerr = [x for v in per_section.values() for x in v]
    res = {
        "fps": fps,
        "detected_changes": len(cuts),
        "planned_cuts": len(intended),
        "err_frames_mean": round(float(np.mean(allerr)), 2) if allerr else None,
        "err_frames_max": round(float(np.max(allerr)), 2) if allerr else None,
        "within_1_frame": int(sum(1 for e in allerr if e <= 1.0)),
        "within_2_frames": int(sum(1 for e in allerr if e <= 2.0)),
        "drop_err_mean_frames": round(float(np.mean(per_section["drop"])), 2) if per_section["drop"] else None,
        "nondrop_err_mean_frames": round(float(np.mean(per_section["nondrop"])), 2) if per_section["nondrop"] else None,
        "drop_cut_to_kick_ms_mean": round(float(np.mean(kick_d)), 1) if kick_d else None,
        "drop_cut_to_kick_ms_max": round(float(np.max(kick_d)), 1) if kick_d else None,
    }
    json.dump(res, open(out_json, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
