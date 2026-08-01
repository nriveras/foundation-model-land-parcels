"""SAM3 promptable concept segmentation, the paper's "Part 1/3" base layer.

SAM3 dropped SAM2's class-agnostic "segment everything" automatic mode --
generate_masks() now requires a text prompt describing the concept to find
(config.SAM3_TEXT_PROMPT). Wraps segment-geospatial's SamGeo3 on the
transformers backend -- the Meta backend's own `sam3` package hard-imports
`triton` (even for text-prompt use), and triton ships no macOS wheel at all,
so it can't load on this machine regardless of CUDA/CPU choice.
"""

from typing import TYPE_CHECKING, Any

import cv2
import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import shapes
from shapely.geometry import Polygon, shape

from src import config

if TYPE_CHECKING:
    from samgeo.samgeo3 import SamGeo3


def build_mask_generator(
    model_id: str = config.SAM3_MODEL_ID,
    device: str | None = None,
    confidence_threshold: float = config.SAM3_CONFIDENCE_THRESHOLD,
) -> "SamGeo3":
    from samgeo.samgeo3 import SamGeo3

    return SamGeo3(
        backend="transformers",
        model_id=model_id,
        device=device,
        confidence_threshold=confidence_threshold,
    )


def generate_masks(
    sam: "SamGeo3", image: np.ndarray, prompt: str = config.SAM3_TEXT_PROMPT
) -> list[dict[str, Any]]:
    """Run SAM3's text-prompted concept segmentation, returning mask/score dicts."""
    sam.set_image(image)
    sam.generate_masks(prompt, quiet=True)
    return [
        {"segmentation": mask, "predicted_iou": score}
        for mask, score in zip(sam.masks, sam.scores, strict=True)
    ]


def mask_to_polygon(
    mask_bool: np.ndarray,
    transform: Affine,
    erosion_kernel: tuple[int, int] | None = None,
) -> Polygon | None:
    """Vectorize a single boolean mask into its largest connected polygon."""
    segmentation = mask_bool.astype(np.uint8)
    if erosion_kernel is not None:
        kernel = np.ones(erosion_kernel, dtype=np.uint8)
        segmentation = cv2.erode(segmentation, kernel, iterations=1)
    if not segmentation.any():
        return None

    mask_bool_eroded = segmentation.astype(bool)
    shape_gen = shapes(segmentation, mask=mask_bool_eroded, transform=transform)
    polygons = [shape(geom) for geom, value in shape_gen if value == 1]
    return max(polygons, key=lambda p: p.area) if polygons else None


def masks_to_polygons(
    masks: list[dict[str, Any]],
    transform: Affine,
    crs: str,
    erosion_kernel: tuple[int, int] | None = config.EROSION_KERNEL,
) -> gpd.GeoDataFrame:
    """Convert SAM3's mask/score dicts to a polygon GeoDataFrame.

    SAM3 masks may carry a leading singleton channel dim (1xHxW) and are not
    guaranteed strictly boolean, so each is squeezed and thresholded at 0
    before erosion -- mirrors SamGeo3's own internal mask handling.

    Erosion mirrors the paper's erosion_kernel=3*3 setting: it strips the
    ragged single-pixel boundary noise SAM produces on low-contrast edges
    before the mask is vectorized.
    """
    geometries, scores = [], []
    for mask in masks:
        mask_bool = np.squeeze(mask["segmentation"]) > 0
        polygon = mask_to_polygon(mask_bool, transform, erosion_kernel)
        if polygon is not None:
            geometries.append(polygon)
            scores.append(mask.get("predicted_iou", np.nan))

    return gpd.GeoDataFrame({"sam_score": scores}, geometry=geometries, crs=crs)
