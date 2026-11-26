"""
04_features.py — признаки кварталов для классификации типологии застройки
и подготовка слоя к экспертной разметке.

Вход:
  blocks_subset.gpkg  — кварталы выбранных районов (03_select_district.py)
  osm_ekb.gpkg        — здания, дороги, landuse (parser_osm.py)

Выход:
  blocks_features.gpkg  — кварталы + признаки + пустые поля разметки (для QGIS)
  blocks_features.csv   — те же признаки без геометрии (для обучения)

Признаки считаются только из OSM, без ручных данных. Пропуски этажности
заполняются медианой известных соседей (300 м), иначе медианой по типу здания;
доля этажности из самого OSM — в levels_known_share.
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

# ---- пути проекта (скрипт можно запускать из любой папки)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

# ---------------- настройки ----------------
BLOCKS = str(INTERIM / "blocks_subset.gpkg")
OSM = str(INTERIM / "osm_ekb.gpkg")
OUT_GPKG = str(PROCESSED / "blocks_features.gpkg")
OUT_CSV = str(PROCESSED / "blocks_features.csv")
CRS = 32641
CENTER_LONLAT = (60.5973, 56.8380)    # пл. 1905 года
SEED = 42
DOUBLE_LABEL_SHARE = 0.2              # доля кварталов для двойной разметки (п. 10 ТЗ)
# -------------------------------------------

BUILDING_GROUPS = {
    "apartments": {"apartments", "residential", "dormitory"},
    "house": {"house", "detached", "semidetached_house", "terrace", "bungalow", "cabin"},
    "commercial": {"commercial", "retail", "office", "supermarket", "hotel", "kiosk"},
    "industrial": {"industrial", "warehouse", "manufacture", "factory", "storage_tank", "hangar"},
    "public": {"school", "kindergarten", "university", "college", "hospital", "clinic", "public",
               "civic", "government", "church", "sports_hall", "sports_centre", "stadium", "train_station"},
    "garages": {"garage", "garages", "shed", "roof", "carport", "service", "hut"},
    "unknown": {"yes"},
}
LANDUSE_GROUPS = {
    "residential": {"residential"},
    "commercial": {"commercial", "retail"},
    "industrial": {"industrial", "railway", "garages", "construction", "depot", "brownfield"},
    "green": {"grass", "forest", "meadow", "recreation_ground", "village_green", "cemetery",
              "allotments", "orchard", "flowerbed"},
}
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary"}
# этажность по умолчанию, если в данных по типу меньше 10 зданий с известной этажностью
DEFAULT_LEVELS = {"apartments": 5, "house": 2, "commercial": 2, "industrial": 1,
                  "public": 3, "garages": 1, "unknown": 2, "other": 2}

NEIGHBOR_M = 300
# у какого здания (ключ) у каких соседей (значение) брать этажность
_URBAN = {"apartments", "unknown", "commercial", "public", "other"}
NEIGHBOR_POOL = {g: _URBAN for g in _URBAN} | {"house": {"house"}}
LARGE_BLOCK_HA = 50

NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def parse_number(v):
    """'9' -> 9; '5;9' -> 7; '9-12' -> 10.5; '15 m' -> 15; мусор -> NaN."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    nums = [float(x.replace(",", ".")) for x in NUM_RE.findall(str(v))]
    return float(np.mean(nums)) if nums else np.nan


def building_group(tag):
    for g, tags in BUILDING_GROUPS.items():
        if tag in tags:
            return g
    return "other"


def landuse_group(tag):
    for g, tags in LANDUSE_GROUPS.items():
        if tag in tags:
            return g
    return "other"


def prepare_buildings(buildings):
    b = buildings[buildings.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    b["group"] = b["building"].map(building_group)
    levels = b["building:levels"].map(parse_number) if "building:levels" in b else np.nan
    height = b["height"].map(parse_number) if "height" in b else np.nan
    lv = pd.Series(levels, index=b.index)
    lv = lv.where(lv.between(1, 60))
    from_h = (pd.Series(height, index=b.index) / 3.0).round().where(lambda s: s.between(1, 60))
    lv = lv.fillna(from_h)
    b["levels_known"] = lv.notna()
    b["lv"] = lv
    known = b[b["levels_known"]]
    counts = known.groupby("group").size()
    medians = known.groupby("group")["lv"].median()
    fill = {g: (medians[g] if counts.get(g, 0) >= 10 else DEFAULT_LEVELS.get(g, 2))
            for g in set(b["group"])}

    # 1) соседи: медиана известной этажности похожих зданий в радиусе NEIGHBOR_M
    #    (дома одного квартала обычно одной серии). Гаражи и промзданиям соседи
    #    не подходят — им медиана по типу.
    b["levels_source"] = np.where(b["levels_known"], "osm", "")
    pts = gpd.GeoDataFrame({"group": b["group"], "lv": b["lv"]}, geometry=b.centroid, crs=b.crs)
    need = pts[~b["levels_known"] & b["group"].isin(set(NEIGHBOR_POOL))]
    if len(need):
        buf = gpd.GeoDataFrame({"group": need["group"]}, geometry=need.buffer(NEIGHBOR_M), crs=b.crs)
        src = pts[b["levels_known"]][["group", "lv", "geometry"]]
        pairs = gpd.sjoin(buf, src, how="inner", predicate="contains", lsuffix="t", rsuffix="s")
        pairs = pairs[[s in NEIGHBOR_POOL[t] for t, s in zip(pairs["group_t"], pairs["group_s"])]]
        agg = pairs.groupby(level=0)["lv"].agg(["median", "size"])
        agg = agg[agg["size"] >= 3]
        b.loc[agg.index, "lv"] = agg["median"].round()
        b.loc[agg.index, "levels_source"] = "neighbors"

    # 2) мелкие постройки неизвестного типа (< 60 м²) — сараи, киоски: 1 этаж
    small = b["lv"].isna() & (b["group"] == "unknown") & (b.area < 60)
    b.loc[small, ["lv", "levels_source"]] = [1, "small"]

    # 3) остальное — медиана по типу
    rest = b["lv"].isna()
    b.loc[rest, "lv"] = b.loc[rest, "group"].map(fill)
    b.loc[rest, "levels_source"] = "type_median"
    b["levels"] = b["lv"].astype(float)
    print("Источник этажности (число зданий):", b["levels_source"].value_counts().to_dict())
    return b, fill


def main():
    blocks = gpd.read_file(BLOCKS, layer="blocks").to_crs(CRS)
    mask = gpd.GeoSeries([blocks.union_all().buffer(500)], crs=CRS).to_crs(4326).iloc[0]
    buildings = gpd.read_file(OSM, layer="buildings", mask=mask).to_crs(CRS)
    landuse = gpd.read_file(OSM, layer="landuse", mask=mask).to_crs(CRS)
    roads = gpd.read_file(OSM, layer="roads", mask=mask).to_crs(CRS)

    b, fill = prepare_buildings(buildings)
    print("Медиана этажности по типу (для оставшихся пропусков):", {k: round(float(v), 1) for k, v in fill.items()})

    f = blocks[["block_id"] + [c for c in ["district"] if c in blocks] + ["geometry"]].copy()
    A = f.area

    # ---- форма квартала
    f["area_ha"] = (A / 1e4).round(3)
    f["perimeter_m"] = f.length.round(1)
    f["compactness"] = (4 * np.pi * A / f.length ** 2).round(3)          # круг = 1
    mrr = f.geometry.minimum_rotated_rectangle()
    def _elong(r):
        xs, ys = r.exterior.coords.xy
        e1 = Point(xs[0], ys[0]).distance(Point(xs[1], ys[1]))
        e2 = Point(xs[1], ys[1]).distance(Point(xs[2], ys[2]))
        return round(max(e1, e2) / max(min(e1, e2), 1e-6), 2)
    f["elongation"] = mrr.map(_elong)
    f["rectangularity"] = (A / mrr.area).round(3)

    # ---- застройка (контуры зданий, обрезанные по кварталу)
    cut = gpd.overlay(f[["block_id", "geometry"]], b[["group", "levels", "levels_known", "geometry"]],
                      how="intersection", keep_geom_type=True)
    cut["fp"] = cut.area
    cut = cut[cut["fp"] > 5]                                             # обрезки < 5 м² — шум
    cut["gfa"] = cut["fp"] * cut["levels"]
    g = cut.groupby("block_id")
    idx = f["block_id"]
    get = lambda s, fillv=0: idx.map(s).fillna(fillv)

    f["n_buildings"] = get(g.size()).astype(int)
    fp_sum = get(g["fp"].sum())
    f["coverage"] = (fp_sum / A.values).round(4)                         # GSI
    f["far"] = (get(g["gfa"].sum()) / A.values).round(3)                 # FAR (оценка)
    f["buildings_per_ha"] = (f["n_buildings"] / f["area_ha"]).round(2)
    f["mean_footprint_m2"] = get(g["fp"].mean()).round(1)
    f["median_footprint_m2"] = get(g["fp"].median()).round(1)
    f["max_footprint_m2"] = get(g["fp"].max()).round(1)
    wl = cut.assign(w=cut["fp"] * cut["levels"]).groupby("block_id")
    f["mean_levels"] = (get(wl["w"].sum()) / fp_sum.replace(0, np.nan)).round(2).fillna(0)
    f["max_levels"] = get(g["levels"].max())
    f["levels_known_share"] = (get(cut[cut["levels_known"]].groupby("block_id")["fp"].sum())
                               / fp_sum.replace(0, np.nan)).round(3).fillna(0)
    by_grp = cut.pivot_table(index="block_id", columns="group", values="fp", aggfunc="sum", fill_value=0)
    for grp in list(BUILDING_GROUPS) + ["other"]:
        col = by_grp[grp] if grp in by_grp else pd.Series(dtype=float)
        f[f"bshare_{grp}"] = (get(col) / fp_sum.replace(0, np.nan)).round(3).fillna(0)

    # ---- землепользование (доля площади квартала)
    lu = landuse[landuse.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    lu["lgroup"] = lu["landuse"].map(landuse_group)
    lcut = gpd.overlay(f[["block_id", "geometry"]], lu[["lgroup", "geometry"]], how="intersection",
                       keep_geom_type=True)
    lcut["a"] = lcut.area
    by_lu = lcut.pivot_table(index="block_id", columns="lgroup", values="a", aggfunc="sum", fill_value=0)
    for grp in list(LANDUSE_GROUPS) + ["other"]:
        col = by_lu[grp] if grp in by_lu else pd.Series(dtype=float)
        f[f"lu_{grp}"] = (get(col) / A.values).clip(0, 1).round(3)
    lu_cols = [f"lu_{g}" for g in LANDUSE_GROUPS]
    f["landuse_main"] = f[lu_cols].idxmax(axis=1).str.replace("lu_", "", regex=False)
    f.loc[f[lu_cols].max(axis=1) < 0.2, "landuse_main"] = "none"

    # ---- положение
    center = gpd.GeoSeries([Point(CENTER_LONLAT)], crs=4326).to_crs(CRS).iloc[0]
    rp = f.representative_point()
    f["dist_center_km"] = (rp.distance(center) / 1000).round(2)
    major = roads[roads["highway"].isin(MAJOR_ROADS)]
    f["dist_major_road_m"] = (f.distance(major.union_all()).round(1) if len(major) else np.nan)

    # ---- подсказки разметчику и поля разметки
    scrap = (f["n_buildings"] == 0) & (f["area_ha"] < 2)
    few_levels = (f["levels_known_share"] < 0.3) & (f["n_buildings"] > 0)
    large = f["area_ha"] > LARGE_BLOCK_HA
    f["auto_flag"] = [
        "; ".join(t for t, on in [("возможно обрезок", s), ("крупный неоднородный", g),
                                  ("мало данных об этажности", l)] if on)
        for s, g, l in zip(scrap, large, few_levels)
    ]
    f["typology"] = ""            # экспертная метка (заполняет разметчик 1)
    f["annotator"] = ""
    f["confidence"] = ""          # высокая / средняя / низкая
    f["comment"] = ""
    rng = np.random.default_rng(SEED)
    f["double_label"] = rng.random(len(f)) < DOUBLE_LABEL_SHARE
    f["typology_2"] = ""          # вторая метка для подвыборки double_label
    f["annotator_2"] = ""

    if Path(OUT_GPKG).exists():
        Path(OUT_GPKG).unlink()
    f.to_file(OUT_GPKG, layer="blocks", driver="GPKG")
    f.drop(columns="geometry").to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    num = ["area_ha", "coverage", "far", "mean_levels", "n_buildings", "levels_known_share"]
    print(f"\nКварталов: {len(f)}; для двойной разметки: {f['double_label'].sum()}")
    print(f[num].describe().round(2).to_string())
    print("\nПреобладающий landuse:", f["landuse_main"].value_counts().to_dict())
    print("Подсказки:", f["auto_flag"].replace("", "—").value_counts().to_dict())
    print(f"\nГотово: {OUT_GPKG}, {OUT_CSV}")


if __name__ == "__main__":
    main()
