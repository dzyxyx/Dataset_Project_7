"""
03_select_district.py

Выбор районов Екатеринбурга для датасета (цель: 300–400 кварталов).

Запуск 1 (SELECT пустой): печатает по каждому району число кварталов и их площадь
и подсказывает районы или пары районов, которые дают TARGET кварталов.

Запуск 2 (SELECT заполнен): сохраняет кварталы выбранных районов в
data/interim/blocks_subset.gpkg.

Границы районов берутся из того же .pbf (admin_level=9), интернет не нужен.
"""
from itertools import combinations
from pathlib import Path

import geopandas as gpd
import pyogrio

# ---- пути проекта (скрипт можно запускать из любой папки)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# ---------------- настройки ----------------
PBF = str(RAW / "ural-fed-district.osm.pbf")
OSM = str(INTERIM / "osm_ekb.gpkg")
BLOCKS = str(INTERIM / "blocks_ekb.gpkg")
OUT = INTERIM / "blocks_subset.gpkg"
CRS = 32641

TARGET = (300, 400)                      # сколько кварталов нужно в сумме (для подсказок)
SELECT = ["Кировский", "Ленинский"]      # выбранные районы (достаточно части названия)
# -------------------------------------------


def cond(fields, key, values):
    """SQL-условие по колонке, если она есть, иначе по other_tags."""
    if key in fields:
        vals = ", ".join(f"'{v}'" for v in values)
        return f"{key} IN ({vals})"
    return "(" + " OR ".join(f"other_tags LIKE '%\"{key}\"=>\"{v}\"%'" for v in values) + ")"


def load_districts(city):
    """Границы районов города: boundary=administrative, admin_level=9."""
    fields = pyogrio.read_info(PBF, layer="multipolygons")["fields"].tolist()
    where = f"{cond(fields, 'boundary', ['administrative'])} AND {cond(fields, 'admin_level', ['9'])}"
    d = gpd.read_file(PBF, layer="multipolygons", where=where, mask=city)
    d = d[d["name"].notna()].to_crs(CRS)

    # оставить только районы, которые в основном лежат внутри города
    city_m = gpd.GeoSeries([city], crs=4326).to_crs(CRS).iloc[0]
    share = d.intersection(city_m).area / d.area
    d = d[share > 0.5]
    d = d.dissolve(by="name", as_index=False)[["name", "geometry"]]
    return d.rename(columns={"name": "district"})


def main():
    city = gpd.read_file(OSM, layer="boundary").geometry.iloc[0]
    blocks = gpd.read_file(BLOCKS, layer="blocks").to_crs(CRS)

    print("Читаю границы районов из .pbf ...")
    districts = load_districts(city)
    if districts.empty:
        raise SystemExit("Районы (admin_level=9) не найдены в .pbf.")
    print("Найдены районы:", ", ".join(districts["district"]))

    # квартал → район по внутренней точке
    pts = blocks[["block_id", "geometry"]].copy()
    pts["geometry"] = blocks.representative_point()
    j = gpd.sjoin(pts, districts, how="left", predicate="within").drop_duplicates("block_id")
    blocks["district"] = blocks["block_id"].map(j.set_index("block_id")["district"])

    # статистика по районам
    g = blocks.groupby("district")
    stats = g.size().rename("blocks").to_frame()
    stats["area_km2"] = (g["geometry"].apply(lambda s: s.area.sum()) / 1e6).round(1)
    stats["median_block_ha"] = (g["geometry"].apply(lambda s: s.area.median()) / 1e4).round(2)
    stats = stats.sort_values("blocks", ascending=False)

    print("\nКварталы по районам:")
    print(stats.to_string())
    print(f"\nВне районов: {blocks['district'].isna().sum()} кварталов")

    # подсказки: один район или пара на TARGET кварталов
    lo, hi = TARGET
    n = stats["blocks"]
    options = [((d,), int(k)) for d, k in n.items() if lo <= k <= hi]
    options += [((a, c), int(n[a] + n[c])) for a, c in combinations(n.index, 2)
                if lo <= n[a] + n[c] <= hi]
    print(f"\nВарианты на {lo}–{hi} кварталов:")
    if not options:
        print("  нет — посмотрите таблицу или измените TARGET")
    for names, k in sorted(options, key=lambda x: -x[1]):
        print(f"  {' + '.join(names)}: {k} кварталов")

    districts.merge(stats, left_on="district", right_index=True, how="left") \
        .to_file(INTERIM / "districts_ekb.gpkg", layer="districts", driver="GPKG")

    if SELECT:
        mask = blocks["district"].fillna("").apply(lambda d: any(s.lower() in d.lower() for s in SELECT))
        sub = blocks[mask].reset_index(drop=True)
        if OUT.exists():
            OUT.unlink()
        sub.to_file(OUT, layer="blocks", driver="GPKG")
        districts[districts["district"].isin(sub["district"].unique())] \
            .to_file(OUT, layer="districts", driver="GPKG")
        print(f"\nВыбрано: {sorted(sub['district'].unique())} → {len(sub)} кварталов → {OUT.resolve()}")


if __name__ == "__main__":
    main()
