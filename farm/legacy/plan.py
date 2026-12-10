"""Edit planner: turn a beat grid + clip inventory into a cut list.

Rules (the "modern edit" grammar):
  strong beat  -> scene change + punch-zoom + white flash on section drops
  medium beat  -> optional micro-cut (short shot) if the previous shot already ran long enough
  section edge -> hard scene change + flash + clip swap to a fresh source
Shot lengths are quantized to whole frames so cuts land exactly on the beat.
"""
import json
import random


def build_plan(analysis, clips, fps=30, width=1080, height=1920,
               seed=7, min_shot=0.10, max_shot=4.0, micro_cut_p=0.45,
               allow_micro=True, style="pop"):
    rnd = random.Random(seed)
    beats = analysis["beats"]
    sec_edges = [s["start"] for s in analysis["sections"][1:]]
    dur_total = analysis["duration"]

    shots = []
    cur_start = 0.0
    clip_i = rnd.randrange(len(clips))
    used_order = list(range(len(clips)))
    rnd.shuffle(used_order)
    take = 0

    def next_clip():
        nonlocal take
        c = clips[used_order[take % len(used_order)]]
        take += 1
        return c

    pending_flash = "black"

    def add(t_end, effect, flash):
        nonlocal cur_start, clip_i, pending_flash
        t_end = max(cur_start + min_shot, min(t_end, dur_total))
        s = round(cur_start * fps) / fps
        e = round(t_end * fps) / fps
        if e - s < 1.0 / fps:
            return
        nf = max(1, int(round((e - s) * fps)))
        shots.append({
            "start": round(s, 4),
            "dur": round(nf / fps, 4),
            "frames": nf,
            "clip": clips[clip_i]["path"],
            "clip_id": clip_i,
            "effect": effect,
            "flash": flash,
        })
        cur_start = s + nf / fps
        # next shot gets a new source unless the effect is a micro-cut on the same scene
        clip_i = (clip_i + 1) % len(clips)
        pending_flash = None

    # in-point bookkeeping per clip so consecutive shots do not reuse the same source moment
    for b in beats:
        t = b["t"]
        if t - cur_start < min_shot:
            continue
        near_edge = any(0 <= (t - e) < 0.06 for e in sec_edges)
        if b["kind"] == "strong":
            if t - cur_start >= max_shot:
                pass
            eff = "punch" if not near_edge else "punch_strong"
            add(t, eff, "white" if near_edge else "black")
        elif b["kind"] == "medium":
            if allow_micro and (t - cur_start) >= 0.28 and rnd.random() < micro_cut_p:
                add(t, "micro", None)
        else:
            if t - cur_start >= max_shot:
                add(t, "hold", None)

    add(dur_total, "hold", None)

    # assign source in-points, avoiding the same moment twice within one clip
    for cl in clips:
        cl["_cursor"] = 0.0
    by_id = {i: c for i, c in enumerate(clips)}
    rnd2 = random.Random(seed + 1)
    for sh in shots:
        cl = by_id[sh["clip_id"]]
        avail = max(0.2, cl.get("duration", 5.0) - sh["dur"] - 0.05)
        if cl["_cursor"] + sh["dur"] + 0.05 <= cl.get("duration", 5.0):
            ip = cl["_cursor"]
            cl["_cursor"] += sh["dur"] + 0.08
        else:
            ip = rnd2.uniform(0, avail)
            cl["_cursor"] = ip + sh["dur"] + 0.08
        sh["in"] = round(ip, 4)

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "duration": dur_total,
        "style": style,
        "shots": shots,
        "stats": {
            "shots": len(shots),
            "avg_shot": round(sum(s["dur"] for s in shots) / max(1, len(shots)), 3),
            "cuts_per_sec": round(len(shots) / max(0.1, dur_total), 2),
        },
    }


if __name__ == "__main__":
    import sys
    a = json.load(open(sys.argv[1], encoding="utf-8"))
    clips = json.load(open(sys.argv[2], encoding="utf-8"))
    p = build_plan(a, clips, fps=int(sys.argv[4]) if len(sys.argv) > 4 else 30)
    json.dump(p, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(p["stats"])
