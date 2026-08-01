"""Evaluation metrics, equations (1)-(5) in the paper.

Precision/recall/IoU are area-based over the whole AOI (Figure 4: TP is the
overlap area between predicted and reference parcels, pooled across the
scene). GOSE/GUSE are object-based: each reference parcel is paired with its
best-overlapping predicted parcel, then scored for how much of the reference
it recovers (GOSE) vs. how much of the prediction spills beyond it (GUSE).
Reference parcels with no overlapping prediction at all are dropped from the
GOSE/GUSE average (the paper doesn't specify a convention for a total miss).
"""

import geopandas as gpd


def precision_recall_iou(
    pred_gdf: gpd.GeoDataFrame, ref_gdf: gpd.GeoDataFrame
) -> dict[str, float]:
    pred_union = pred_gdf.union_all()
    ref_union = ref_gdf.union_all()

    tp = pred_union.intersection(ref_union).area
    fp = pred_union.area - tp
    fn = ref_union.area - tp

    return {
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else float("nan"),
    }


def global_over_under_segmentation(
    pred_gdf: gpd.GeoDataFrame, ref_gdf: gpd.GeoDataFrame
) -> dict[str, float]:
    sindex = pred_gdf.sindex
    ose_values, use_values = [], []

    for ref_geom in ref_gdf.geometry:
        candidate_idx = sindex.query(ref_geom, predicate="intersects")
        if len(candidate_idx) == 0:
            continue

        overlaps = pred_gdf.geometry.iloc[candidate_idx].intersection(ref_geom).area
        best = overlaps.idxmax()
        overlap_area = overlaps.loc[best]
        if overlap_area <= 0:
            continue

        pred_geom = pred_gdf.geometry.loc[best]
        ose_values.append(1 - overlap_area / ref_geom.area)
        use_values.append(1 - overlap_area / pred_geom.area)

    return {
        "gose": sum(ose_values) / len(ose_values) if ose_values else float("nan"),
        "guse": sum(use_values) / len(use_values) if use_values else float("nan"),
    }


def evaluate(pred_gdf: gpd.GeoDataFrame, ref_gdf: gpd.GeoDataFrame) -> dict[str, float]:
    """All five metrics from Table 1, as percentages."""
    combined = {
        **precision_recall_iou(pred_gdf, ref_gdf),
        **global_over_under_segmentation(pred_gdf, ref_gdf),
    }
    return {name: value * 100 for name, value in combined.items()}
