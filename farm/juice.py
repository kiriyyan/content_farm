"""Juice score: which moments are actually worth cutting to.

A juicy frame is not just a pretty frame. For an edit it needs three things at once:
  1. a face that reads instantly (anime-face cascade - skin colour alone fires on gold walls),
  2. photographic punch (sharpness, contrast, saturation, colourfulness),
  3. an interior motion peak - the pose the slow-motion settles on.

Long scenes are split into chunks of at most MAX_CHUNK seconds, otherwise a 40 s static
camera move is treated as one plan and wins on size, not on content.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

cv2.setNumThreads(2)
CASCADE = r"C:\Content_farm\tools\lbpcascade_animeface.xml"
FACE = cv2.CascadeClassifier(CASCADE) if os.path.exists(CASCADE) else None
MAX_CHUNK = 3.0


def faces_in(bgr):
    if FACE is None:
        return 0, 0.0, 0.5
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.equalizeHist(g)
    f = FACE.detectMultiScale(g, scaleFactor=1.08, minNeighbors=5, minSize=(24, 24))
    if len(f) == 0:
        return 0, 0.0, 0.5
    h, w = g.shape[:2]
    area = sum(wd * ht for (_, _, wd, ht) in f) / float(w * h)
    # biggest face wins the crop, not the average of all faces
    big = max(f, key=lambda b: b[2] * b[3])
    cx = (big[0] + big[2] / 2) / float(w)
    return len(f), float(area), float(cx)


def frame_features(bgr):
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_32F, ksize=3).var())

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = float(hsv[:, :, 1].mean()) / 255.0
    b, gg, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    rg, yb = r - gg, 0.5 * (r + gg) - b
    colourful = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    contrast = float(g.std()) / 255.0
    nf, fa, fcx = faces_in(bgr)
    return {"sharp": sharp, "sat": sat, "colour": colourful, "contrast": contrast,
            "faces": nf, "face_area": fa, "cx": fcx}


def score_shot(path, start, end, samples=6):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    feats, diffs, times = [], [], []
    span = max(0.05, end - start)
    prev = None
    for k in range(samples):
        t = start + span * k / max(1, samples - 1)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        small = cv2.resize(fr, (480, 270), interpolation=cv2.INTER_AREA)
        feats.append(frame_features(small))
        times.append(t)
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    if not feats:
        return None
    # interior peak only: the last sample difference is usually the cut to the next shot
    interior = diffs[1:-1] if len(diffs) > 3 else diffs[1:]
    peak = float(max(interior)) if interior else 0.0
    peak_i = (1 + int(np.argmax(interior))) if len(diffs) > 3 else 1
    return {
        "start": round(start, 3), "end": round(end, 3), "dur": round(end - start, 3),
        "sharp": float(np.mean([f["sharp"] for f in feats])),
        "sat": float(np.mean([f["sat"] for f in feats])),
        "colour": float(np.mean([f["colour"] for f in feats])),
        "contrast": float(np.mean([f["contrast"] for f in feats])),
        "faces": int(max(f["faces"] for f in feats)),
        "face_area": float(np.mean([f["face_area"] for f in feats])),
        "cx": float(np.mean([f["cx"] for f in feats])),
        "motion": float(np.mean(diffs[1:])) if len(diffs) > 1 else 0.0,
        "peak": peak,
        "peak_t": round(times[min(peak_i, len(times) - 1)], 3),
    }


def normalize(vals):
    a = np.array(vals, dtype=np.float64)
    lo, hi = np.percentile(a, 5), np.percentile(a, 95)
    if hi - lo < 1e-9:
        return np.full_like(a, 0.5)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def chunks_of(vid):
    out = []
    for s in vid["shots"]:
        t, end = s["start"], s["end"]
        while t < end - 0.2:
            e = min(end, t + MAX_CHUNK)
            out.append((vid["path"], t, e, vid["video"], s["idx"]))
            t = e
    return out


def main(scenes_json, out_json, workers=4):
    data = json.load(open(scenes_json, encoding="utf-8"))
    jobs = [j for vid in data for j in chunks_of(vid)]
    print(f"candidate chunks: {len(jobs)}", flush=True)

    def work(j):
        r = score_shot(j[0], j[1], j[2])
        if r:
            r.update({"video": j[3], "idx": j[4], "path": j[0]})
        return r

    res = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(work, jobs):
            if r:
                res.append(r)
    print(f"scored {len(res)}", flush=True)

    face = normalize([r["face_area"] for r in res])
    hasface = np.array([1.0 if r["faces"] > 0 else 0.0 for r in res])
    sharp = normalize([r["sharp"] for r in res])
    sat = normalize([r["sat"] for r in res])
    col = normalize([r["colour"] for r in res])
    con = normalize([r["contrast"] for r in res])
    mot = normalize([r["motion"] for r in res])
    peak = normalize([r["peak"] for r in res])
    cent = 1.0 - np.abs(normalize([r["cx"] for r in res]) - 0.5) * 2.0

    for i, r in enumerate(res):
        r["juice"] = round(float(
            0.26 * face[i] + 0.16 * hasface[i] + 0.10 * cent[i]
            + 0.14 * sharp[i] + 0.10 * sat[i] + 0.08 * col[i] + 0.08 * con[i]
            + 0.04 * mot[i] + 0.04 * peak[i]
        ), 4)
        r["ramp_anchor_rel"] = round((r["peak_t"] - r["start"]) / max(0.01, r["dur"]), 3)

    res.sort(key=lambda r: r["juice"], reverse=True)
    json.dump(res, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in res[:12]:
        print(f"  {r['juice']:.3f} {r['video'][:11]} #{r['idx']:3d} t={r['start']:6.2f} "
              f"dur={r['dur']:.2f} faces={r['faces']} area={r['face_area']:.3f} "
              f"sharp={r['sharp']:6.0f} mot={r['motion']:.1f} anchor={r['ramp_anchor_rel']:.2f}")
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
