"""Post-processing shared by every segmentation method (paper section 3.3):
drop noise-sized patches, smooth ragged boundaries, mask out non-farmland.
"""

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from src import config


def remove_small_polygons(
    gdf: gpd.GeoDataFrame, min_area_m2: float = config.MIN_PARCEL_AREA_M2
) -> gpd.GeoDataFrame:
    return gdf[gdf.geometry.area >= min_area_m2].reset_index(drop=True)


def smooth_boundaries(
    gdf: gpd.GeoDataFrame, tolerance: float = config.SIMPLIFY_TOLERANCE_M
) -> gpd.GeoDataFrame:
    """Round off single-pixel jaggedness with a buffer-out/buffer-in pass,
    then simplify. Plain `simplify()` alone keeps sharp pixel-stair edges;
    the buffer round-trip is what actually smooths them.
    """
    smoothed = gdf.geometry.buffer(tolerance, join_style="round").buffer(
        -tolerance, join_style="round"
    )
    out = gdf.copy()
    out["geometry"] = smoothed.simplify(tolerance, preserve_topology=True)
    return out[~out.geometry.is_empty].reset_index(drop=True)


def clip_to_extent(
    gdf: gpd.GeoDataFrame, extent_polygon: BaseGeometry
) -> gpd.GeoDataFrame:
    """Restrict a GeoDataFrame to the raster footprint before evaluation.

    OSM ways are only bbox-filtered, not clipped, at fetch time (see
    data_acquisition.fetch_reference_parcels), so a reference parcel can
    extend past the image tile SAM never even saw. Left unclipped, that area
    counts as a false negative for every method alike and drags recall down
    for reasons that have nothing to do with segmentation quality.
    """
    clipped = gdf.geometry.intersection(extent_polygon)
    out = gdf.copy()
    out["geometry"] = clipped
    out = out[~out.geometry.is_empty]
    return out.explode(index_parts=False).reset_index(drop=True)


def remove_excluded_areas(
    gdf: gpd.GeoDataFrame, exclusion_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Subtract forest/building footprints (paper section 3.3's non-cultivated
    mask). Must stay a *different* layer than the evaluation reference --
    intersecting predictions with the farmland reference itself would make
    every method score close to 100% by construction.
    """
    exclusion_union = exclusion_gdf.union_all()
    remaining = gdf.geometry.difference(exclusion_union)
    out = gdf.copy()
    out["geometry"] = remaining
    out = out[~out.geometry.is_empty]
    return out.explode(index_parts=False).reset_index(drop=True)
