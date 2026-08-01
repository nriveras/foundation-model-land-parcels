"""Open-source reimplementation of eCognition-style multiresolution segmentation.

The paper drives multi-scale segmentation with proprietary eCognition Developer
(scale/shape/compactness params), using SAM's patches as a hard-boundary "base
layer" so region growing never crosses a SAM-detected edge. eCognition isn't
available here, so this module reimplements the same Baatz-Schaepe merging
criterion (Baatz & Schaepe, 2000) on top of scikit-image/networkx:

  - Start from a base partition of the image into small regions (either SAM's
    polygons + the unclassified gaps between them, or SLIC superpixels when no
    SAM constraint is given).
  - Repeatedly merge the adjacent region pair with the lowest merge cost, where
    cost blends spectral heterogeneity (color difference) and shape
    heterogeneity (compactness/smoothness), weighted by `shape_param` /
    `compactness_param`.
  - Stop merging a pair once its cost exceeds `scale` -- this is the same
    scale parameter eCognition's ESP-2 tool tunes.
"""

import heapq

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import rasterize, shapes
from scipy import ndimage
from shapely.geometry import shape
from skimage.segmentation import slic

from src import config


class _Region:
    __slots__ = ("bbox", "mean_color", "n_pixels", "neighbors", "perimeter")

    def __init__(
        self,
        mean_color: np.ndarray,
        n_pixels: int,
        perimeter: int,
        bbox: tuple[int, int, int, int],
    ) -> None:
        self.mean_color = mean_color  # (3,) float
        self.n_pixels = n_pixels
        self.perimeter = perimeter
        self.bbox = bbox  # (min_row, min_col, max_row, max_col)
        self.neighbors: dict[int, int] = {}  # neighbor_id -> shared boundary length


def _base_labels_from_polygons(
    polygons: gpd.GeoDataFrame, image_shape: tuple[int, int], transform: Affine
) -> np.ndarray:
    """Rasterize SAM polygons as regions, labeling the gaps between them too.

    A hard-boundary constraint means every region must sit fully inside or
    fully outside a SAM polygon, so the gaps need their own region ids rather
    than being left unlabeled.
    """
    if len(polygons) == 0:
        polygon_labels = np.zeros(image_shape, dtype=np.int32)
    else:
        shapes_iter = ((geom, idx + 1) for idx, geom in enumerate(polygons.geometry))
        polygon_labels = rasterize(
            shapes_iter,
            out_shape=image_shape,
            transform=transform,
            fill=0,
            dtype=np.int32,
        )

    gap_mask = polygon_labels == 0
    gap_labels, _n_gaps = ndimage.label(gap_mask)
    gap_labels = np.where(gap_mask, gap_labels + polygon_labels.max(), 0)
    return polygon_labels + gap_labels


def _base_labels_from_slic(image: np.ndarray, n_segments: int = 1500) -> np.ndarray:
    return slic(image, n_segments=n_segments, compactness=10, start_label=1)


def _region_stats(labels: np.ndarray, image: np.ndarray) -> dict[int, _Region]:
    regions: dict[int, _Region] = {}
    for region_id in np.unique(labels):
        mask = labels == region_id
        rows, cols = np.where(mask)
        mean_color = image[mask].mean(axis=0)
        perimeter = _perimeter(mask)
        bbox = (rows.min(), cols.min(), rows.max(), cols.max())
        regions[region_id] = _Region(mean_color, mask.sum(), perimeter, bbox)

    # Shared-boundary length between 4-connected neighboring regions.
    right_diff = labels[:, :-1] != labels[:, 1:]
    for row, col in zip(*np.where(right_diff), strict=True):
        a, b = labels[row, col], labels[row, col + 1]
        regions[a].neighbors[b] = regions[a].neighbors.get(b, 0) + 1
        regions[b].neighbors[a] = regions[b].neighbors.get(a, 0) + 1
    down_diff = labels[:-1, :] != labels[1:, :]
    for row, col in zip(*np.where(down_diff), strict=True):
        a, b = labels[row, col], labels[row + 1, col]
        regions[a].neighbors[b] = regions[a].neighbors.get(b, 0) + 1
        regions[b].neighbors[a] = regions[b].neighbors.get(a, 0) + 1

    return regions


def _perimeter(mask: np.ndarray) -> int:
    # Count of mask-pixel edges touching background or the array border.
    padded = np.pad(mask, 1, constant_values=False)
    return int(
        np.sum(padded[1:-1, 1:-1] & ~padded[:-2, 1:-1])
        + np.sum(padded[1:-1, 1:-1] & ~padded[2:, 1:-1])
        + np.sum(padded[1:-1, 1:-1] & ~padded[1:-1, :-2])
        + np.sum(padded[1:-1, 1:-1] & ~padded[1:-1, 2:])
    )


def _merge_cost(
    a: _Region,
    b: _Region,
    shared_boundary: int,
    shape_param: float,
    compactness_param: float,
) -> float:
    n_a, n_b = a.n_pixels, b.n_pixels
    n_merged = n_a + n_b

    # Spectral heterogeneity: size-weighted color distance (Baatz-Schaepe).
    color_delta = a.mean_color - b.mean_color
    h_color = np.sqrt((n_a * n_b / n_merged) * np.sum(color_delta**2))

    # Shape heterogeneity of the hypothetical merged region, approximated
    # without re-scanning the raster: perimeter sums minus the boundary that
    # disappears on merge, and a union bounding box.
    perimeter_merged = a.perimeter + b.perimeter - 2 * shared_boundary
    area_merged = n_merged
    compactness = perimeter_merged / np.sqrt(area_merged)

    min_row = min(a.bbox[0], b.bbox[0])
    min_col = min(a.bbox[1], b.bbox[1])
    max_row = max(a.bbox[2], b.bbox[2])
    max_col = max(a.bbox[3], b.bbox[3])
    bbox_perimeter = 2 * ((max_row - min_row + 1) + (max_col - min_col + 1))
    smoothness = perimeter_merged / bbox_perimeter

    h_shape = compactness_param * compactness + (1 - compactness_param) * smoothness
    return (1 - shape_param) * h_color + shape_param * h_shape


def _merge_regions(regions: dict[int, _Region], a_id: int, b_id: int) -> None:
    """Fold region `b_id` into `a_id` in place, updating shared neighbors."""
    a, b = regions[a_id], regions[b_id]
    shared = a.neighbors[b_id]
    n_merged = a.n_pixels + b.n_pixels
    merged = _Region(
        mean_color=(a.mean_color * a.n_pixels + b.mean_color * b.n_pixels) / n_merged,
        n_pixels=n_merged,
        perimeter=a.perimeter + b.perimeter - 2 * shared,
        bbox=(
            min(a.bbox[0], b.bbox[0]),
            min(a.bbox[1], b.bbox[1]),
            max(a.bbox[2], b.bbox[2]),
            max(a.bbox[3], b.bbox[3]),
        ),
    )
    merged.neighbors = a.neighbors
    del merged.neighbors[b_id]
    for nid, length in b.neighbors.items():
        if nid == a_id:
            continue
        merged.neighbors[nid] = merged.neighbors.get(nid, 0) + length
        regions[nid].neighbors[a_id] = regions[nid].neighbors.get(a_id, 0) + length
        regions[nid].neighbors.pop(b_id, None)

    regions[a_id] = merged
    del regions[b_id]


def _region_merge(
    labels: np.ndarray,
    image: np.ndarray,
    scale: float,
    shape_param: float,
    compactness_param: float,
) -> np.ndarray:
    regions = _region_stats(labels, image)
    parent = {rid: rid for rid in regions}

    def find(rid: int) -> int:
        while parent[rid] != rid:
            parent[rid] = parent[parent[rid]]
            rid = parent[rid]
        return rid

    heap: list[tuple[float, int, int]] = []
    for rid, region in regions.items():
        for nid, shared in region.neighbors.items():
            if rid < nid:
                cost = _merge_cost(
                    region, regions[nid], shared, shape_param, compactness_param
                )
                heapq.heappush(heap, (cost, rid, nid))

    while heap:
        cost, a_id, b_id = heapq.heappop(heap)
        a_id, b_id = find(a_id), find(b_id)
        if a_id == b_id or cost > scale:
            continue
        if b_id not in regions[a_id].neighbors:
            continue  # stale entry from an earlier merge

        _merge_regions(regions, a_id, b_id)
        parent[b_id] = a_id

        for nid, length in regions[a_id].neighbors.items():
            new_cost = _merge_cost(
                regions[a_id], regions[nid], length, shape_param, compactness_param
            )
            heapq.heappush(heap, (new_cost, a_id, nid))

    return np.vectorize(find)(labels)


def multiscale_segment(
    image: np.ndarray,
    transform: Affine,
    crs: str,
    base_polygons: gpd.GeoDataFrame | None = None,
    scale: float = config.MS_SCALE,
    shape_param: float = config.MS_SHAPE,
    compactness_param: float = config.MS_COMPACTNESS,
) -> gpd.GeoDataFrame:
    """Merge a base partition of `image` into scale-limited regions.

    Pass `base_polygons` (a GeoDataFrame of SAM masks) to reproduce the
    paper's constrained method (Part 3); leave it None to run unconstrained
    multi-scale segmentation on SLIC superpixels (Part 1's baseline).
    """
    if base_polygons is not None:
        labels = _base_labels_from_polygons(base_polygons, image.shape[:2], transform)
    else:
        labels = _base_labels_from_slic(image)

    merged_labels = _region_merge(labels, image, scale, shape_param, compactness_param)

    geometries = [
        shape(geom)
        for geom, value in shapes(merged_labels.astype(np.int32), transform=transform)
        if value != 0
    ]
    return gpd.GeoDataFrame(geometry=geometries, crs=crs)
