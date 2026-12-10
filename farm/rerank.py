"""Re-rank already-scored shots without decoding again.

Two corrections from looking at the first sheet:
  - dark frames win on Laplacian variance (a few bright highlights on black), so brightness
    is a gate, not a bonus;
  - a distant figure still passes "faces=1", so the score must follow face AREA, not the
    mere presence of a detection.
"""
import json
import sys

import cv2
import numpy as np


def norm(v):
    a = np.array(v, dtype=np.float64)
    lo, hi = np.percentile(a, 5), np.percentile(a, 95)
    return np.clip((a - lo) / (hi - lo), 0, 1) if hi - lo > 1e-9 else np.full_like(a, 0.5)


def main(src_json, out_json, sheet_png, top=16):
    data = json.load(open(src_json, encoding="utf-8"))
    fa = norm([r["face_area"] for r in data])
    sharp = norm([r["sharp"] for r in data])
    sat = norm([r["sat"] for r in data])
    col = norm([r["colour"] for r in data])
    con = norm([r["contrast"] for r in data])
    peak = norm([r["peak"] for r in data])
    cent = 1.0 - np.abs(np.array([r["cx"] for r in data]) - 0.5) * 2.0
    bright = np.array([r.get("bright", 120) for r in data], dtype=np.float64)
    bright_n = np.clip(bright / 120.0, 0, 1)          # gate for dark frames
    hasface = np.array([1.0 if r["faces"] > 0 else 0.0 for r in data])

    for i, r in enumerate(data):
        r["juice2"] = round(float(
            0.30 * fa[i] + 0.14 * hasface[i] + 0.12 * cent[i] + 0.14 * sharp[i]
            + 0.10 * sat[i] + 0.06 * col[i] + 0.05 * con[i] + 0.09 * peak[i]
        ) * (0.45 + 0.55 * bright_n[i]), 4)
        r["dark_gate"] = round(float(bright_n[i]), 3)

    data.sort(key=lambda r: r["juice2"], reverse=True)
    json.dump(data, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in data[:10]:
        print(f"  {r['juice2']:.3f} {r['video'][:11]} #{r['idx']:3d} t={r['start']:6.2f} "
              f"faces={r['faces']} area={r['face_area']:.3f} bright={r.get('bright',0):.0f}")

    cols, cell = 4, (300, 533)
    w, h = cell
    rows = (top + cols - 1) // cols
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, r in enumerate(data[:top]):
        cap = cv2.VideoCapture(r["path"])
        cap.set(cv2.CAP_PROP_POS_MSEC, r["peak_t"] * 1000)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        cw = int(fr.shape[0] * 9 / 16)
        x0 = int(np.clip(r["cx"] * fr.shape[1] - cw / 2, 0, fr.shape[1] - cw))
        c = cv2.resize(fr[:, x0:x0 + cw], (w, h), interpolation=cv2.INTER_AREA)
        yy, xx = (i // cols) * h, (i % cols) * w
        canvas[yy:yy + h, xx:xx + w] = c
        cv2.rectangle(canvas, (xx + 4, yy + 4), (xx + 262, yy + 34), (0, 0, 0), -1)
        cv2.putText(canvas, f"{i+1}. {r['juice2']:.2f} area={r['face_area']:.2f}",
                    (xx + 10, yy + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
    cv2.imwrite(sheet_png, canvas)
    print("sheet ->", sheet_png)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
