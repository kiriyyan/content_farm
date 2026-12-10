"""Estimate the horizontal focus point of every shot (9:16 reframe).

Centre-cropping 16:9 to 9:16 cuts characters in half. For each shot we sample frames and
pick the horizontal window with the most line-art detail and colour saturation: in anime
framing the character is the sharpest, most saturated column of the frame.

MediaPipe's face API moved in 1.x (no mediapipe.solutions), so this uses OpenCV only.
"""
import json
import sys

import cv2
import numpy as np

CROP_FRAC = 9 / 16 / (16 / 9)  # width fraction of a 16:9 frame kept by a 9:16 crop


def column_score(frame):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (480, int(480 * h / w)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    # faces/skin are bright and saturated; line art is edge-dense
    score = edge * (0.45 + sat)
    return score.mean(axis=0)


def focus_of(path, t, samples=4, span=0.4):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cols = []
    for k in range(samples):
        cap.set(cv2.CAP_PROP_POS_MSEC, (t + span * k / max(1, samples - 1)) * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        c = column_score(frame)
        c = c - c.mean()
        cols.append(c / (c.std() + 1e-6))
    cap.release()
    if not cols:
        return None
    score = np.mean(cols, axis=0)
    n = len(score)
    win = max(8, int(n * CROP_FRAC))
    kern = np.ones(win) / win
    smooth = np.convolve(score, kern, mode="same")
    # ignore the edges, where a window would be clipped anyway
    pad = win // 2 + 1
    smooth[:pad] = -1e9
    smooth[-pad:] = -1e9
    return float(np.argmax(smooth) / (n - 1))


def main(plan_path, out_path):
    plan = json.load(open(plan_path, encoding="utf-8"))
    prev = None
    for s in plan["shots"]:
        f = focus_of(s["clip"], s["in"] + s["dur"] * 0.4)
        if f is None:
            f = 0.5
        # temporal smoothing inside one source keeps the crop from jumping between cuts
        f = 0.65 * f + 0.35 * (prev if prev is not None else 0.5)
        prev = f
        s["focus"] = round(float(min(0.82, max(0.18, f))), 4)
    json.dump(plan, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    vals = [s["focus"] for s in plan["shots"]]
    print(f"focus: {len(vals)} shots, mean {np.mean(vals):.3f}, range {min(vals):.2f}-{max(vals):.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
