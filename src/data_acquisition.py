"""Fetch imagery and reference parcels for the area of interest.

Two open sources stand in for the paper's Jilin-1 imagery and expert-verified
land-use reference (neither is available for Baden-Wuerttemberg):
  - LGL-BW WMS: digital orthophotos (DOP20), 20 cm native resolution.
  - OpenStreetMap Overpass API: landuse=farmland polygons.
"""

import io

import geopandas as gpd
import numpy as np
import requests
from affine import Affine
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_bounds
from shapely.geometry import Polygon, box

from src import config

BBox = tuple[float, float, float, float]


def _bbox_to_crs(bbox_4326: BBox, crs: str) -> BBox:
    minlon, minlat, maxlon, maxlat = bbox_4326
    transformer = Transformer.from_crs(config.WGS84, crs, always_xy=True)
    corners = [
        transformer.transform(minlon, minlat),
        transformer.transform(maxlon, minlat),
        transformer.transform(maxlon, maxlat),
        transformer.transform(minlon, maxlat),
    ]
    xs, ys = zip(*corners, strict=True)
    return min(xs), min(ys), max(xs), max(ys)


def fetch_orthophoto(
    bbox_4326: BBox = config.AOI_BBOX_4326,
    crs: str = config.DATA_CRS,
    resolution_m: float = config.TARGET_RESOLUTION_M,
    max_dim: int = config.MAX_IMAGE_DIM_PX,
) -> tuple[np.ndarray, Affine, str]:
    """Download an RGB orthophoto tile for the AOI.

    Returns (image, transform, crs) where image is a (H, W, 3) uint8 array
    and transform is the affine mapping pixel -> `crs` coordinates.
    """
    minx, miny, maxx, maxy = _bbox_to_crs(bbox_4326, crs)
    width_px = int((maxx - minx) / resolution_m)
    height_px = int((maxy - miny) / resolution_m)
    scale = min(1.0, max_dim / max(width_px, height_px))
    width_px, height_px = max(1, int(width_px * scale)), max(1, int(height_px * scale))

    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": config.WMS_LAYER,
        "STYLES": "",
        "CRS": crs,
        "BBOX": f"{minx},{miny},{maxx},{maxy}",
        "WIDTH": width_px,
        "HEIGHT": height_px,
        "FORMAT": "image/png",
    }
    response = requests.get(config.WMS_URL, params=params, timeout=30)
    response.raise_for_status()
    image = np.array(Image.open(io.BytesIO(response.content)).convert("RGB"))
    transform = from_bounds(minx, miny, maxx, maxy, width_px, height_px)
    return image, transform, crs


def _fetch_osm_ways(
    bbox_4326: BBox, way_filters: list[str], retries: int = 2
) -> gpd.GeoDataFrame:
    """Download closed OSM ways matching any of `way_filters`.

    Each filter is an Overpass QL selector after the "way" keyword, e.g.
    '["landuse"="farmland"]'.

    The public Overpass instance occasionally 504s under load; a couple of
    retries is enough to ride that out without needing a mirror.
    """
    minlon, minlat, maxlon, maxlat = bbox_4326
    selectors = "".join(
        f"way{f}({minlat},{minlon},{maxlat},{maxlon});" for f in way_filters
    )
    query = f"[out:json][timeout:{config.OVERPASS_TIMEOUT_S}];({selectors});out geom;"

    for attempt in range(retries + 1):
        response = requests.get(
            config.OVERPASS_URL,
            params={"data": query},
            headers={"User-Agent": "SAM2-parcel-segmentation/1.0"},
            timeout=config.OVERPASS_TIMEOUT_S + 10,
        )
        if response.ok or attempt == retries:
            break
    response.raise_for_status()
    elements = response.json().get("elements", [])

    geometries, tags = [], []
    for element in elements:
        coords = [(node["lon"], node["lat"]) for node in element.get("geometry", [])]
        if len(coords) < 3:
            continue
        geometries.append(Polygon(coords))
        tags.append(element.get("tags", {}))

    return gpd.GeoDataFrame(tags, geometry=geometries, crs=config.WGS84)


def fetch_reference_parcels(
    bbox_4326: BBox = config.AOI_BBOX_4326, crs: str = config.DATA_CRS
) -> gpd.GeoDataFrame:
    """Download OSM landuse=farmland polygons for the AOI as a GeoDataFrame.

    Used both as the evaluation ground truth and, via fetch_exclusion_mask,
    kept independent from the masking layer below so accuracy numbers aren't
    tautological.
    """
    gdf = _fetch_osm_ways(bbox_4326, ['["landuse"="farmland"]'])
    return gdf.to_crs(crs)


def fetch_exclusion_mask(
    bbox_4326: BBox = config.AOI_BBOX_4326, crs: str = config.DATA_CRS
) -> gpd.GeoDataFrame:
    """Download forest/building footprints, standing in for the paper's
    land-use mask that removes non-cultivated area (section 3.3). Deliberately
    a different OSM layer than fetch_reference_parcels: intersecting a
    prediction with the *same* farmland reference used for evaluation would
    make precision/recall trivially perfect.
    """
    gdf = _fetch_osm_ways(
        bbox_4326, ['["natural"="wood"]', '["landuse"="forest"]', '["building"]']
    )
    return gdf.to_crs(crs)


def raster_extent(image: np.ndarray, transform: Affine) -> Polygon:
    """Footprint polygon of a raster in its own CRS, from its affine transform."""
    height, width = image.shape[:2]
    minx, maxy = transform.c, transform.f
    maxx, miny = minx + transform.a * width, maxy + transform.e * height
    return box(minx, miny, maxx, maxy)
