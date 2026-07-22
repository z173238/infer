from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def fix_shp_class_names(shp_path: str | Path, category_info: List[Dict[str, Any]]) -> int:
    import geopandas as gpd

    path = Path(shp_path)
    gdf = gpd.read_file(path, ignore_fields=["fid"])
    class_id_name_map = {c["id"]: c["name"] for c in category_info}
    if "class_id" not in gdf.columns:
        raise ValueError(f"Shapefile is missing required class_id field: {path}")
    gdf = gdf[gdf["class_id"].isin(class_id_name_map)].copy()
    gdf["class_name"] = gdf["class_id"].map(class_id_name_map)
    gdf["class_name"] = gdf["class_name"].astype(str).str.strip()
    gdf.to_file(path, encoding="utf-8", driver="ESRI Shapefile")
    return len(gdf)


def filter_shp_by_min_area(
    shp_path: str | Path,
    min_area_m2: float,
    assume_crs: str | None = "EPSG:4326",
) -> tuple[int, int]:
    """Drop polygons whose area is smaller than ``min_area_m2`` (in-place).

    Mirrors the legacy ``mtp_gabage_seg_helper.filter_area``: the vectorized
    mask is assumed to be in geographic lon/lat, so the area is computed on the
    WGS84 ellipsoid via ``pyproj.Geod`` (real square metres regardless of the
    stored degree coordinates). A per-feature ``area_m2`` column is written back
    alongside the geometry. Returns ``(before_count, after_count)``.

    Set ``assume_crs`` to ``None`` to keep the shapefile's own CRS instead of
    force-overriding it to EPSG:4326.
    """
    import geopandas as gpd
    from pyproj import Geod

    path = Path(shp_path)
    gdf = gpd.read_file(path, ignore_fields=["fid"])
    if assume_crs:
        gdf = gdf.set_crs(assume_crs, allow_override=True)

    before = len(gdf)

    geod = Geod(ellps="WGS84")

    def _geodesic_area(geom: Any) -> float:
        if geom is None or geom.is_empty or not geom.is_valid:
            return 0.0
        return abs(geod.geometry_area_perimeter(geom)[0])

    gdf["area_m2"] = gdf.geometry.apply(_geodesic_area)
    gdf = gdf[gdf["area_m2"] >= float(min_area_m2)].copy()
    after = len(gdf)

    gdf.to_file(path, encoding="utf-8", driver="ESRI Shapefile")
    return before, after
