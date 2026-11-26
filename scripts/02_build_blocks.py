from pathlib import Path

import geopandas as gpd
from shapely.ops import polygonize, unary_union

# ---- пути проекта (скрипт можно запускать из любой папки)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

CRS = 32641
SRC = str(INTERIM / "osm_ekb.gpkg")

boundary = gpd.read_file(SRC, layer="boundary").to_crs(CRS).geometry.iloc[0]
roads = gpd.read_file(SRC, layer="roads").to_crs(CRS)
water = gpd.read_file(SRC, layer="water").to_crs(CRS)

lines = roads[roads.geom_type.isin(["LineString", "MultiLineString"])]
col = lambda c: lines.get(c, None)

MAIN = {"motorway", "trunk", "primary", "secondary", "tertiary",
        "residential", "unclassified", "living_street",
        "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}

is_road  = col("highway").isin(MAIN)
is_rail  = col("railway").isin(["rail"]) if col("railway") is not None else False
is_river = col("waterway").isin(["river", "canal"]) if col("waterway") is not None else False
not_tunnel = col("tunnel").ne("yes") if col("tunnel") is not None else True

cutters = lines[(is_road | is_rail | is_river) & not_tunnel].geometry.tolist()
cutters.append(boundary.boundary)

# 1. полигонизация
polys = list(polygonize(unary_union(cutters)))
blocks = gpd.GeoDataFrame(geometry=polys, crs=CRS)

# 2. только внутри города
blocks = blocks[blocks.representative_point().within(boundary)].copy()

# 3. вычесть воду
water_poly = water[water.geom_type.isin(["Polygon", "MultiPolygon"])].union_all()
blocks["geometry"] = blocks.difference(water_poly)
blocks = blocks[~blocks.is_empty].explode(index_parts=False)

# 3b. вычесть полотно дорог и ж/д
HALF_W = {  # полуширина полосы в метрах
    "motorway": 15, "trunk": 15, "primary": 12, "secondary": 10,
    "tertiary": 8, "residential": 5, "unclassified": 5, "living_street": 4,
}
cut = lines[(is_road | is_rail) & not_tunnel].copy()
hw = cut["highway"].fillna("").str.replace("_link", "", regex=False)
cut["half_w"] = hw.map(HALF_W).fillna(8)          # ж/д и прочее — 8 м
road_poly = gpd.GeoDataFrame(geometry=cut.buffer(cut["half_w"]), crs=CRS)

blocks = gpd.overlay(blocks, road_poly, how="difference")
blocks = blocks[~blocks.is_empty].explode(index_parts=False)

# 3c. морфологическое открытие: убрать всё уже ~24 м
D = 12
blocks["geometry"] = blocks.buffer(-D, join_style="mitre").buffer(D, join_style="mitre")
blocks = blocks[~blocks.is_empty].explode(index_parts=False).reset_index(drop=True)

# 4. отсечь мелочь
blocks["area_ha"] = blocks.area / 1e4
blocks = blocks[blocks.area_ha >= 0.3].reset_index(drop=True)

# 5. id и сохранение
blocks["block_id"] = [f"EKB_{i:05d}" for i in range(len(blocks))]
blocks.to_file(INTERIM / "blocks_ekb.gpkg", layer="blocks", driver="GPKG")
print(len(blocks), "кварталов")