"""Small plotting helpers so the notebook stays free of matplotlib boilerplate."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from affine import Affine
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _raster_extent(
    image: np.ndarray, transform: Affine
) -> tuple[float, float, float, float]:
    height, width = image.shape[:2]
    return (
        transform.c,
        transform.c + transform.a * width,
        transform.f + transform.e * height,
        transform.f,
    )


def plot_image_with_polygons(
    image: np.ndarray,
    transform: Affine,
    layers: dict[str, tuple[gpd.GeoDataFrame, str]],
    figsize: tuple[int, int] = (8, 9),
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """`layers` is a dict of label -> (GeoDataFrame, color) drawn over the image."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(image, extent=_raster_extent(image, transform))
    for label, (gdf, color) in layers.items():
        if len(gdf):
            gdf.boundary.plot(ax=ax, color=color, linewidth=1, label=label)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    if layers:
        ax.legend(loc="lower right")
    return fig, ax


def metrics_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """`results` is a dict of method_name -> metrics dict (from metrics.evaluate)."""
    return pd.DataFrame(results).T.round(2)
