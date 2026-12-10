"""Demo: anchor-centred speed ramps on the juiciest shots + a ranked contact sheet.

The slow motion must settle ON the motion peak, so the ramp is centred there:
    start = peak_t - 0.55*D,  D = 2*T_out/(v0+v1)
Proof that the deceleration actually happens is numeric: the per-frame difference of the
rendered shot must fall across the shot.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ramp as R  # noqa: E402

cv2.setNumThreads(2)


def pick(juice, n=6, min_dur=1.2):
    out, seen = [], {}
    for r in juice:
        if r["dur"] < min_dur:
            continue
        k = (r["video"], r["idx"])
        if k in seen:
            continue
        seen[k] = 1
        out.append(r)
        if len(out) >= n:
            break
    return out


def sheet(juice, out_png, n=16, cols=4, cell=(300, 533)):
    picks = juice[:n]
    w, h = cell
    rows = (len(picks) + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, r in enumerate(picks):
        cap = cv2.VideoCapture(r["path"])
        cap.set(cv2.CAP_PROP_POS_MSEC, r["peak_t"] * 1000)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        m = min(fr.shape[:2])
        crop_w = int(m * 9 / 16)
        x0 = int(np.clip(r["cx"] * fr.shape[1] - crop_w / 2, 0, fr.shape[1] - crop_w))
        c = fr[:, x0:x0 + crop_w]
        c = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
        yy, xx = (i // cols) * h, (i % cols) * w
        canvas[yy:yy + h, xx:xx + w] = c
        label = f"{i+1}. {r['juice']:.2f} faces={r['faces']}"
        cv2.rectangle(canvas, (xx + 4, yy + 4), (xx + 250, yy + 34), (0, 0, 0), -1)
        cv2.putText(canvas, label, (xx + 10, yy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.imwrite(out_png, canvas)
    return out_png


def decel_ratio(mp4):
    cap = cv2.VideoCapture(mp4)
    prev, diffs = None, []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (160, 284), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    cap.release()
    if len(diffs) < 12:
        return None
    q = len(diffs) // 4
    a = float(np.mean(diffs[:q]))
    b = float(np.mean(diffs[-q:]))
    return a, b, (b / a if a > 1e-6 else 0.0)


def main(juice_json, out_dir, t_out=0.69, v0=1.42, v1=0.28, mi="blend"):
    juice = json.load(open(juice_json, encoding="utf-8"))
    os.makedirs(out_dir, exist_ok=True)
    sheet(juice, os.path.join(out_dir, "juice_top16.png"))

    picks = pick(juice, 6)
    segs = []
    print(f"{'shot':<26} {'anchor':>7} {'start':>7} {'1st q':>7} {'last q':>7} {'ratio':>6}")
    for i, r in enumerate(picks):
        D = 2.0 * t_out / (v0 + v1)
        start = max(0.0, r["peak_t"] - 0.55 * D)
        out = os.path.join(out_dir, f"ramp_{i:02d}.mp4")
        R.render_shot(r["path"], start, t_out, out, v0=v0, v1=v1, mi=mi,
                      focus=float(np.clip(r["cx"], 0.2, 0.8)))
        segs.append(out)
        d = decel_ratio(out)
        tag = f"{r['video'][:11]}#{r['idx']}"
        if d:
            print(f"{tag:<26} {r['peak_t']:7.2f} {start:7.2f} {d[0]:7.2f} {d[1]:7.2f} {d[2]:6.2f}")
        else:
            print(f"{tag:<26} {r['peak_t']:7.2f} {start:7.2f}      -      -     -")

    lst = os.path.join(out_dir, "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for s in segs:
            f.write(f"file '{s.replace(chr(92), '/')}'\n")
    demo = os.path.join(out_dir, "ramp_demo.mp4")
    subprocess.run([R.FF, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", demo], check=True)
    print("demo ->", demo)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
