Replicates [Segment Anything Model Combined with Multi-Scale Segmentation for Extracting Complex Cultivated Land Parcels in High-Resolution Remote Sensing Images](https://www.mdpi.com/2072-4292/16/18/3489) (Huang et al., 2024), using [Segment Anything Model 3 (SAM 3)](https://ai.meta.com/blog/segment-anything-model-3/) over an open-data AOI in Baden-Württemberg, Germany.

Open-data imagery and ground truth stand in for the paper's Jilin-1 imagery and expert land-use data, and an open region-merging reimplementation stands in for eCognition (proprietary). See `tmp/ROADMAP.md` for the full substitution rationale and every pitfall hit along the way.

## Method

Three segmentation variants are run and compared on the same tile:

1. **SAM3, text-prompted.** SAM3 has no class-agnostic "segment everything" mode. It segments whatever matches a text prompt (`"agricultural field"`). Zero-shot, no fine-tuning.
2. **Multi-scale baseline.** SLIC superpixels merged with a Baatz-Schäpe-style region-merging cost (`scale=300`), with no SAM involvement. Full coverage, blockier boundaries.
3. **SAM3 + multi-scale (proposed).** SAM3's masks become a hard-boundary constraint; region merging fills the remaining gaps without crossing a boundary SAM already found.

A supplementary pass (**box-prompt rescue**) samples points inside farmland SAM3's text prompt missed and re-segments each with a small bounding box, since the paper's point-click interactivity requires SAM3's Meta backend, which is unavailable on this machine (see [Limitations](#limitations)).

## Data

| Role | Source |
|---|---|
| Imagery | LGL-BW DOP20 orthophoto (WMS), resampled to 1 m/px |
| Reference parcels | OSM `landuse=farmland` |
| Exclusion mask | OSM forest + building footprints |

AOI: Neckar valley farmland near Tübingen (`48.5078-48.5378N, 8.9861-9.0281E`), ~3.3 × 3.3 km.

## Results

![AOI and reference parcels](assets/aoi_reference.png)

*AOI tile with OSM `landuse=farmland` reference parcels overlaid (yellow), the ground truth all methods below are scored against.*

![SAM3 concept segmentation](assets/sam3_concept_segmentation.png)

*SAM3 text-prompted segmentation ("agricultural field"). High precision, low recall: it only claims area it is confident matches the prompt, so it misses low-contrast or narrow fragmented plots.*

![Multi-scale baseline](assets/multiscale_baseline.png)

*Multi-scale region merging alone, no SAM. Near-complete coverage (recall ≈ 100%) at the cost of blockier, less accurate boundaries: the inverse trade-off from SAM3.*

![SAM3 + box-prompt rescue](assets/sam3_boxprompt_rescue.png)

*Box-prompt rescue pass (gold) added to the SAM3 base layer (red). Recovers some of SAM3's missed parcels; a prompt landing on a low-contrast area can still yield a non-field-shaped mask.*

![SAM3 + multi-scale combined](assets/sam3_multiscale_combined.png)

*Proposed method: SAM3's parcels (red) act as a hard boundary constraint for the region-merging step (cyan fills the gaps). This is the paper's actual proposal, not either method alone.*

### Metrics

Precision/recall/IoU are area-based, pooled over the whole tile (paper eq. 1-3). GOSE/GUSE are object-based: each reference parcel is paired with its best-overlapping prediction, then scored for how much it misses (GOSE, undersegmentation) and how much the match overshoots it (GUSE, oversegmentation). Reference parcels with no overlapping prediction at all are dropped from that average.

| Method | Precision | Recall | IoU | GOSE | GUSE |
|---|---|---|---|---|---|
| SAM3 (text-prompt) | 35.2 | 10.6 | 8.9 | 43.8 | 30.9 |
| Multi-scale (baseline) | 23.9 | 100.0 | 23.9 | 22.3 | 81.8 |
| SAM3 + box-prompt | 52.0 | 28.9 | 22.8 | 54.1 | 43.4 |
| SAM3 + multi-scale (proposed) | 23.9 | 100.0 | 23.9 | 2.1 | 93.9 |

Numbers are not meant to match the paper's Table 1/2/3, since the imagery, region, and multi-scale implementation are all different. The qualitative pattern is what should carry over: the combined method keeps the baseline's recall while cutting over-segmentation sharply (GOSE drops from 22.3 to 2.1).

## Limitations

SAM3's Meta backend (`segment-geospatial`'s `backend="meta"`) hard-imports `triton` even for text-prompt use, and `triton` ships no macOS wheel at all. It cannot load on Apple Silicon / non-CUDA machines, regardless of configuration. This rules out real point-prompt interactivity, so Part 2 uses box-prompt on the `transformers` backend instead (see `sam_point_prompt.py`'s module docstring). All results here use `backend="transformers"`.

## Structure

```
src/
  config.py                   AOI, data sources, algorithm parameters
  data_acquisition.py         LGL-BW WMS orthophoto + OSM reference/exclusion layers
  sam_segmentation.py         SAM3 text-prompted concept segmentation -> polygons
  sam_point_prompt.py         SAM3 box-prompt segmentation on unclassified gaps
  multiscale_segmentation.py  Baatz-Schaepe region merging (SAM-constrained or standalone)
  postprocess.py              small-object removal, boundary smoothing, masking
  metrics.py                  precision/recall/IoU, GOSE/GUSE
  visualization.py            plotting helpers
SAM-segmentation.ipynb        main notebook: calls the above, no logic of its own
assets/                       figures exported from the notebook, used above
```

## Setup

Env managed with [uv](https://docs.astral.sh/uv/); deps pinned in `pyproject.toml`.

```
uv sync
uv pip install --no-deps segment-geospatial==1.4.1
uv run python -m ipykernel install --user --name sam2-parcel-uv --display-name "Python (sam2-parcel, uv)"
```

`segment-geospatial` is installed separately, `--no-deps`, on purpose: its own `[samgeo3]` extra pins nothing (bare `geopandas`, `shapely`, ...), so resolving it alongside our pinned versions makes the resolver backtrack through years of old geopandas releases. It's intentionally left out of `pyproject.toml` too, since declaring it there re-triggers the same resolution.

**After this one-time install, two things prune `segment-geospatial` if you're not careful.** It isn't in `pyproject.toml`, so anything that resyncs the env against the lockfile removes it:

- Re-syncing deps: use `uv sync --inexact`, never bare `uv sync`.
- Running anything: `uv run` auto-syncs (exact) before executing by default. Use `uv run --no-sync ...` for this project instead of bare `uv run ...`.

`facebook/sam3` is a gated model: accept its license at huggingface.co/facebook/sam3 with your HF account, then put `HF_TOKEN=hf_...` (Read scope) in a `.env` file and add `--env-file .env` to the command below. This is required, not optional.

## Run

The notebook's `kernelspec` metadata already points at the `sam2-parcel-uv` kernel above, so opening it in Jupyter/VS Code selects the uv env automatically.

```
uv run --no-sync --env-file .env jupyter nbconvert --to notebook --execute SAM-segmentation.ipynb --output SAM-segmentation.ipynb
```
