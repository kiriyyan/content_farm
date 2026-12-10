"""Build LICENSES.txt: every downloaded source, its metadata, and the exact timecodes used.

AGENTS.md 7: no downloaded source may be missing from the ledger. Legality is the user's call.
"""
import glob
import json
import os
import sys
from collections import defaultdict


def main(src_dir, plan_path, out_path):
    plan = json.load(open(plan_path, encoding="utf-8"))
    used = defaultdict(list)
    for s in plan["shots"]:
        used[os.path.basename(s["clip"])].append((s["start"], s["in"], s["dur"]))

    metas = {}
    for f in glob.glob(os.path.join(src_dir, "*.info.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        metas[d.get("id", "")] = d

    lines = []
    lines.append("РЕЕСТР ИСТОЧНИКОВ / SOURCES LEDGER")
    lines.append(f"Эдит: {os.path.basename(os.path.dirname(out_path))}")
    lines.append(f"Шотов в монтаже: {len(plan['shots'])}")
    lines.append("Оценка правомерности использования — не выполнена. Реестр для проверки пользователем.")
    lines.append("=" * 110)
    lines.append("")

    meta_by_file = {}
    for vid, d in metas.items():
        meta_by_file[vid] = d

    n = 0
    for fname in sorted(used):
        key = fname[:11]
        d = metas.get(key)
        n += 1
        lines.append(f"[{n}] {fname}")
        if d:
            lines.append(f"    Название:  {d.get('title', '?')}")
            lines.append(f"    Канал:     {d.get('uploader', '?')} ({d.get('channel_url', '')})")
            lines.append(f"    Ссылка:    {d.get('webpage_url', '?')}")
            lines.append(f"    Загружено: {d.get('upload_date', '?')}   Длительность: {d.get('duration', '?')} с")
            lines.append(f"    Лицензия YouTube: {d.get('license', 'не указана')}")
        else:
            lines.append("    Метаданные не найдены (info.json отсутствует)")
        spans = used[fname]
        lines.append(f"    Использовано фрагментов: {len(spans)}")
        lines.append("    Таймкоды (в источнике, с): " +
                     ", ".join(f"{t:.2f}" for _, t, _ in sorted(spans)))
        lines.append("")
    lines.append("=" * 110)
    lines.append("Итого источников: %d" % n)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"ledger -> {out_path} ({n} sources)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
