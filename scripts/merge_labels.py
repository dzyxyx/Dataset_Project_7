"""
merge_labels.py — переносит разметку из копий blocks_features.gpkg в основной файл.

Нужен в двух случаях:
  1. двойная разметка: второй разметчик работал в копии (поля typology_2, annotator_2);
  2. разметку делили между несколькими людьми, каждый — в своей копии.

Совпадение — по block_id. Пустые значения в копии ничего не затирают.
Если в основном файле и в копии стоят РАЗНЫЕ непустые метки, скрипт их не трогает,
а печатает список конфликтов: решите их вручную.

Перед записью делается резервная копия основного файла (*.bak.gpkg).

Запуск:
  python scripts/merge_labels.py путь/к/копии1.gpkg [копия2.gpkg ...]
"""
import shutil
import sqlite3
import struct
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "data" / "processed" / "blocks_features.gpkg"
FIELDS = ["typology", "annotator", "confidence", "comment", "typology_2", "annotator_2"]


def _envelope(blob):
    """Габариты (minx, maxx, miny, maxy) из заголовка геометрии GeoPackage."""
    flags = blob[3]
    if not (flags >> 1) & 7:
        raise ValueError("у геометрии нет габаритов в заголовке")
    return struct.unpack(("<" if flags & 1 else ">") + "4d", blob[8:40])


def add_gpkg_functions(con):
    """Функции, которые вызывают триггеры пространственного индекса GeoPackage.
    В обычном sqlite их нет — без них любое UPDATE в .gpkg падает."""
    con.create_function("ST_IsEmpty", 1, lambda b: None if b is None else (b[3] >> 4) & 1)
    for i, name in enumerate(["ST_MinX", "ST_MaxX", "ST_MinY", "ST_MaxY"]):
        con.create_function(name, 1, lambda b, i=i: None if b is None else _envelope(b)[i])


def read_labels(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    cols = ", ".join(f'"{f}"' for f in FIELDS)
    rows = con.execute(f'SELECT block_id, {cols} FROM blocks').fetchall()
    con.close()
    return {r[0]: dict(zip(FIELDS, ((v or "").strip() for v in r[1:]))) for r in rows}


def main(copies):
    if not copies:
        sys.exit(__doc__)
    main_labels = read_labels(MAIN)
    updates, conflicts = {}, []

    for copy in copies:
        for bid, vals in read_labels(copy).items():
            if bid not in main_labels:
                continue
            for f, v in vals.items():
                if not v:
                    continue
                current = updates.get((bid, f), main_labels[bid][f])
                if current == v:
                    continue
                if current and f in ("typology", "typology_2"):
                    conflicts.append((bid, f, current, v, Path(copy).name))
                    continue
                updates[(bid, f)] = v

    print(f"Изменений к записи: {len(updates)}")
    if conflicts:
        print(f"\nКонфликты (не записаны, решите вручную): {len(conflicts)}")
        for c in conflicts:
            print(f"  {c[0]} {c[1]}: уже стоит '{c[2]}', в {c[4]} — '{c[3]}'")
    if not updates:
        return

    backup = MAIN.with_name(f"{MAIN.stem}.{datetime.now():%Y%m%d_%H%M}.bak.gpkg")
    shutil.copy2(MAIN, backup)
    con = sqlite3.connect(MAIN)
    add_gpkg_functions(con)
    for (bid, f), v in updates.items():
        con.execute(f'UPDATE blocks SET "{f}" = ? WHERE block_id = ?', (v, bid))
    con.commit()
    con.close()

    after = read_labels(MAIN)
    n1 = sum(1 for v in after.values() if v["typology"])
    n2 = sum(1 for v in after.values() if v["typology_2"])
    print(f"\nЗаписано. Резервная копия: {backup.name}")
    print(f"Размечено typology: {n1} из {len(after)}; typology_2: {n2}")


if __name__ == "__main__":
    main(sys.argv[1:])
