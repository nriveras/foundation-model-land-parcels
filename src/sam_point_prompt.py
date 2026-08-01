"""SAM3 box-prompt conditional segmentation, the paper's "Part 2".

After the text-prompted mask generation, whatever farmland is left
unclassified is sampled with random points and re-segmented with SAM3, to
recover parcels the concept-prompted pass treated as background.

The paper (and SAM's usual interactive mode) does this with a single point
per click. That path requires SAM3's Meta backend (`predict_inst`,
SAM1-style instance interactivity) -- which hard-imports `triton` even to
load, and triton has no macOS wheel at all, so it can't run on this machine.
The transformers backend has no point-prompt entry point, only box prompts
(`generate_masks_by_boxes`), so each sampled point is expanded into a small
fixed-size box around it (config.SAM3_POINT_BOX_HALF_SIZE_PX) and passed as
a box prompt instead. Conceptually the same "point at the gap" idea, just a
box instead of a click.
"""

from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
from affine import Affine
from shapely.geometry import Point

from src import config, data_acquisition, sam_segmentation

if TYPE_CHECKING:
    from samgeo.samgeo3 import SamGeo3


def build_predictor(
    model_id: str = config.SAM3_MODEL_ID, device: str | None = None
) -> "SamGeo3":
    from samgeo.samgeo3 import SamGeo3

    return SamGeo3(backend="transformers", model_id=model_id, device=device)


def sample_gap_points(
    sam_gdf: gpd.GeoDataFrame,
    landuse_gdf: gpd.GeoDataFrame,
    image: np.ndarray,
    transform: Affine,
    n_points: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample pixel coordinates inside farmland not yet covered by `sam_gdf`.

    OSM ways are only filtered by the Overpass bbox, not clipped to it, so a
    farmland polygon can extend past the image tile -- gap must be clipped to
    the raster extent or sampled points would fall outside the array.
    """
    rng = rng or np.random.default_rng(0)
    extent = data_acquisition.raster_extent(image, transform)
    gap = landuse_gdf.union_all().difference(sam_gdf.union_all()).intersection(extent)
    if gap.is_empty:
        return np.empty((0, 2), dtype=int)

    minx, miny, maxx, maxy = gap.bounds
    points, attempts = [], 0
    while len(points) < n_points and attempts < n_points * 50:
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        attempts += 1
        if gap.contains(Point(x, y)):
            col, row = ~transform * (x, y)
            points.append((int(col), int(row)))

    return np.array(points, dtype=int)


def segment_from_points(
    predictor: "SamGeo3",
    image: np.ndarray,
    points_px: np.ndarray,
    box_half_size_px: int = config.SAM3_POINT_BOX_HALF_SIZE_PX,
) -> list[np.ndarray]:
    """Run one box-prompt prediction per sampled point, returning boolean masks.

    Each point is expanded into a small box around it (box-prompt is the only
    interactive entry point the transformers backend exposes -- see module
    docstring) and all boxes are sent to the model in a single batched call.
    """
    if len(points_px) == 0:
        return []

    height, width = image.shape[:2]
    boxes = [
        [
            max(0, x - box_half_size_px),
            max(0, y - box_half_size_px),
            min(width - 1, x + box_half_size_px),
            min(height - 1, y + box_half_size_px),
        ]
        for x, y in points_px
    ]

    predictor.set_image(image)
    predictor.generate_masks_by_boxes(boxes)
    return [np.squeeze(mask) > 0 for mask in predictor.masks]


def point_prompt_polygons(
    masks: list[np.ndarray], transform: Affine, crs: str
) -> gpd.GeoDataFrame:
    geometries = [sam_segmentation.mask_to_polygon(mask, transform) for mask in masks]
    geometries = [geom for geom in geometries if geom is not None]
    return gpd.GeoDataFrame(geometry=geometries, crs=crs)
