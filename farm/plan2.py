"""Planner v2: section-aware cut density, kick-locked, palette-rotating scene pools.

Density (AGENTS.md 5.1):
  drop    -> a cut on every confirmed kick hit
  nondrop -> a cut every 2nd beat, phase locked to bar positions 0 and 2

Every cut changes the palette: sources rotate strictly (duel -> dance -> duel ...),
because a cut between two similar frames is invisible and reads as a missed beat.
Scenes are ranked by motion and by skin fraction ("character in frame"), so boots and
empty scenery do not win over faces.
"""
import json
import random
import sys

ROLE = {
    "btAgDq44a74": "court",      # Clorinde teaser: gold courtroom, swords
    "Go7SeJ-yOL4": "dance",      # Eula: pale blue, flamenco, ice sword
    "lXcn3yr7VQ4": "duel",       # Clorinde demo: dark blue night fencing
}


def _norm(vals):
    m = max(vals) if vals else 1.0
    return [v / m if m > 0 else 0.0 for v in vals]


def build_pools(scenes):
    pools = {}
    for role, w in (("duel", (0.55, 0.45)), ("dance", (0.45, 0.55)), ("court", (0.35, 0.65))):
        items = []
        for vid in scenes:
            if ROLE.get(vid["video"][:11]) != role:
                continue
            for s in vid["shots"]:
                if s["dur"] < 0.35:
                    continue
                items.append({**s, "video": vid["video"], "path": vid["path"], "role": role})
        if not items:
            pools[role] = []
            continue
        mo = _norm([s["motion"] for s in items])
        sk = _norm([s.get("skin", 0.0) for s in items])
        br = _norm([s["bright"] for s in items])
        for i, s in enumerate(items):
            if role == "court":
                s["score"] = 0.35 * br[i] + 0.65 * sk[i]
            else:
                s["score"] = w[0] * mo[i] + w[1] * sk[i]
        items.sort(key=lambda s: s["score"], reverse=True)
        pools[role] = items
    return pools


def cut_times(grid):
    cuts = []
    for sec in grid["sections"]:
        beats = [b for b in grid["beats"] if sec["start"] - 1e-6 <= b["t"] < sec["end"] - 1e-6]
        if not beats:
            continue
        cuts.append((sec["start"], sec["kind"], True, 0))
        if sec["kind"] == "drop":
            for b in beats:
                if b["t"] <= sec["start"] + 1e-6:
                    continue
                if b["kind"] != "hit":
                    continue          # no kick here -> hold the scene
                cuts.append((b["t"], sec["kind"], False, b["bar_pos"]))
        else:
            for b in beats:
                if b["t"] <= sec["start"] + 1e-6:
                    continue
                if b["bar_pos"] in (0, 2):
                    cuts.append((b["t"], sec["kind"], False, b["bar_pos"]))
    return cuts


def build(grid, scenes, fps=60, w=1080, h=1920, seed=3, max_shot=4.0):
    rnd = random.Random(seed)
    pools = build_pools(scenes)
    cuts = cut_times(grid)
    dur_total = grid["duration"]

    cursor = {k: 0 for k in pools}
    used_seq = []

    def take(role, need):
        pool = pools.get(role) or pools.get("duel") or pools.get("court") or pools.get("dance")
        if not pool:
            return None
        n = len(pool)
        # prefer a scene long enough for this shot, else fall back to the next one
        for k in range(n):
            idx = (cursor[role] + k) % n
            cand = pool[idx]
            if cand["dur"] >= need * 0.85 and (not used_seq or cand["path"] != used_seq[-1]["path"] or cand["idx"] != used_seq[-1]["idx"]):
                cursor[role] = idx + 1
                used_seq.append(cand)
                return cand
        cand = pool[cursor[role] % n]
        cursor[role] = (cursor[role] + 1) % n
        used_seq.append(cand)
        return cand

    shots = []
    prev_video = None
    for i, (t, kind, is_start, bar_pos) in enumerate(cuts):
        t_end = cuts[i + 1][0] if i + 1 < len(cuts) else dur_total
        f0 = int(round(t * fps))
        f1 = int(round(t_end * fps))
        nf = f1 - f0
        if nf < 3:
            continue
        d = min(nf / fps, max_shot)

        if kind == "drop":
            role = "duel" if bar_pos % 2 == 0 else "dance"
            effect = "punch_strong" if is_start else "punch"
            flash = None if i == 0 else ("white" if (is_start or bar_pos == 0) else "black")
        else:
            role = "court" if bar_pos == 0 else "dance"
            effect = "hold"
            flash = "white" if (is_start and i > 0) else None

        # never cut to the same source twice in a row: the palette must change
        sc = take(role, d)
        if sc is None:
            continue
        if sc["video"] == prev_video:
            alt = take("dance" if role != "dance" else "duel", d)
            if alt is not None:
                sc = alt
        prev_video = sc["video"]

        room = max(0.0, sc["dur"] - d - 0.05)
        in_t = sc["start"] + (rnd.uniform(0, room) if room > 0.05 else 0.0)

        shots.append({
            "start": round(f0 / fps, 4), "dur": round(nf / fps, 4), "frames": nf,
            "clip": sc["path"], "video": sc["video"], "scene": sc["idx"], "role": sc["role"],
            "in": round(in_t, 4), "effect": effect, "flash": flash,
            "section": kind, "bar_pos": bar_pos,
        })

    total_frames = sum(s["frames"] for s in shots)
    return {
        "fps": fps, "width": w, "height": h, "duration": round(total_frames / fps, 3),
        "bpm": grid["bpm"], "kick_period": grid["kick_period"],
        "shots": shots,
        "stats": {
            "shots": len(shots),
            "avg_shot": round(sum(s["dur"] for s in shots) / max(1, len(shots)), 3),
            "cuts_per_sec": round(len(shots) / max(0.1, total_frames / fps), 2),
            "drop_shots": sum(1 for s in shots if s["section"] == "drop"),
            "nondrop_shots": sum(1 for s in shots if s["section"] == "nondrop"),
            "palette_changes": sum(1 for a, b in zip(shots, shots[1:]) if a["video"] != b["video"]),
        },
    }


if __name__ == "__main__":
    grid = json.load(open(sys.argv[1], encoding="utf-8"))
    scenes = json.load(open(sys.argv[2], encoding="utf-8"))
    pl = build(grid, scenes, fps=int(sys.argv[4]) if len(sys.argv) > 4 else 60)
    json.dump(pl, open(sys.argv[3], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(pl["stats"])
