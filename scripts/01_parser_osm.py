import re
import time
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pyogrio

# ---- пути проекта (скрипт можно запускать из любой папки)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

PBF = str(RAW / "ural-fed-district.osm.pbf")   # имя вашего файла
OUT = INTERIM / "osm_ekb.gpkg"

# больше памяти под временный индекс GDAL — заметно быстрее
pyogrio.set_gdal_config_options({"OSM_MAX_TMPFILE_SIZE": 1024})

TAG_RE = re.compile(r'"((?:[^"\\]|\\.)*)"=>"((?:[^"\\]|\\.)*)"')


def parse_other(s):
    """Разбирает колонку other_tags вида "key"=>"value","key2"=>"value2"."""
    return dict(TAG_RE.findall(s)) if isinstance(s, str) else {}


def cond(fields, key, value=None):
    """Условие фильтра: по колонке, если она есть, иначе по other_tags."""
    if key in fields:
        return f"{key} = '{value}'" if value else f"{key} IS NOT NULL"
    pattern = f'"{key}"=>"{value}"' if value else f'"{key}"=>'
    return f"other_tags LIKE '%{pattern}%'"


def add_tags(gdf, keys):
    """Достаёт нужные теги в отдельные колонки."""
    other = gdf["other_tags"].map(parse_other) if "other_tags" in gdf else None
    for k in keys:
        if k not in gdf.columns:
            gdf[k] = other.map(lambda d: d.get(k)) if other is not None else None  # noqa: B023
    return gdf


def log(msg, t0):
    print(f"[{time.time() - t0:6.0f} c] {msg}", flush=True)


def main():
    t0 = time.time()

    boundary = ox.geocode_to_gdf("Екатеринбург, Россия")
    area = boundary.geometry.iloc[0]
    log("граница получена", t0)

    # ---- линии: дороги, ж/д, реки ----
    lf = pyogrio.read_info(PBF, layer="lines")["fields"].tolist()
    where = " OR ".join(cond(lf, k) for k in ["highway", "railway", "waterway"])
    lines = gpd.read_file(PBF, layer="lines", where=where, mask=area)
    roads = add_tags(lines, ["highway", "railway", "waterway", "tunnel", "bridge", "layer", "name"])
    roads = roads[["osm_id", "highway", "railway", "waterway", "tunnel", "bridge", "layer", "name", "geometry"]]
    log(f"roads: {len(roads)}", t0)

    # ---- полигоны: здания, landuse, вода (одним чтением) ----
    pf = pyogrio.read_info(PBF, layer="multipolygons")["fields"].tolist()
    where = " OR ".join([cond(pf, "building"), cond(pf, "landuse"), cond(pf, "natural", "water")])
    polys = gpd.read_file(PBF, layer="multipolygons", where=where, mask=area)
    polys = add_tags(polys, ["building", "building:levels", "height", "landuse",
                             "natural", "water", "name", "addr:street", "addr:housenumber"])
    polys["osm_id"] = polys["osm_id"].fillna("r").where(polys["osm_id"].isna(), "r" + polys["osm_id"].astype(str))
    polys["osm_id"] = polys["osm_id"].where(polys["osm_id"] != "r", "w" + polys["osm_way_id"].astype(str))
    log(f"полигонов всего: {len(polys)}", t0)

    buildings = polys[polys["building"].notna()][
        ["osm_id", "building", "building:levels", "height", "name", "addr:street", "addr:housenumber", "geometry"]]
    landuse = polys[polys["landuse"].notna()][["osm_id", "landuse", "name", "geometry"]]
    water = polys[polys["natural"] == "water"][["osm_id", "natural", "water", "name", "geometry"]]

    layers = {
        "boundary": boundary[["display_name", "geometry"]],
        "roads": roads,
        "water": water,
        "buildings": buildings,
        "landuse": landuse,
    }

    if OUT.exists():
        OUT.unlink()
    for name, gdf in layers.items():
        gdf.to_file(OUT, layer=name, driver="GPKG")
        log(f"записан слой {name}: {len(gdf)}", t0)

    log(f"Готово: {OUT.resolve()}", t0)


if __name__ == "__main__":
    main()