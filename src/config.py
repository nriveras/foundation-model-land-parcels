"""Shared constants for the parcel-segmentation pipeline.

Values mirror the parameters reported in Huang et al. 2024 (remotesensing-16-03489)
wherever an open-data equivalent exists; see tmp/ROADMAP.md for substitutions
(eCognition -> region-merging, Jilin-1 -> LGL-BW DOP20, InVeKoS -> OSM farmland).
"""

# --- Area of interest -------------------------------------------------------
# Neckar valley farmland west of Tuebingen (centered 48.522778N, 9.007083E),
# ~3.3 x 3.3 km -- bigger than the original Kraichgau tile (~1.5 x 1.7 km) to
# cover more parcel variety. 65 OSM landuse=farmland ways confirmed in-bounds.
AOI_BBOX_4326 = (8.9861, 48.5078, 9.0281, 48.5378)  # lon_min, lat_min, lon_max, lat_max
DATA_CRS = "EPSG:25832"  # UTM zone 32N, native CRS of the LGL-BW WMS
WGS84 = "EPSG:4326"

# --- Imagery source: LGL-BW digital orthophotos (DOP20), open data ---------
WMS_URL = "https://owsproxy.lgl-bw.de/owsproxy/ows/WMS_LGL-BW_ATKIS_DOP_20_C"
WMS_LAYER = "IMAGES_DOP_20_RGB"
TARGET_RESOLUTION_M = 1.0  # matches the paper's fused-RGB working resolution
MAX_IMAGE_DIM_PX = 1024  # close to SAM3's 1008px internal resolution; raise on a GPU

# --- Reference parcels: OpenStreetMap landuse=farmland ----------------------
# Stand-in for the paper's expert-verified InVeKoS/land-use reference, which
# has no open equivalent for Baden-Wuerttemberg.
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_TIMEOUT_S = 50

# --- SAM3 promptable concept segmentation (paper section 3.1 / 3.2.1) ------
# SAM3 has no class-agnostic "segment everything" mode like SAM2 did -- it
# requires a text prompt describing the concept to find. "agricultural field"
# is the closest open-vocabulary match to the paper's cultivated-land-parcel
# target; it also catches orchards/vineyards that "cultivated land parcel"
# might miss. Both stages use backend="transformers": the Meta backend's
# `sam3` package hard-imports `triton`, which has no macOS wheel at all, so
# it can't load on this machine regardless of prompt type.
SAM3_MODEL_ID = "facebook/sam3"  # only size Meta ships, ~3.4 GB checkpoint
SAM3_TEXT_PROMPT = "agricultural field"
SAM3_CONFIDENCE_THRESHOLD = 0.5  # model default; concept-match score, not mask IoU
SAM3_POINT_BOX_HALF_SIZE_PX = 32  # box-prompt half-width standing in for a point click
EROSION_KERNEL = (3, 3)  # paper: erosion_kernel changed from "none" to 3*3

# --- Post-processing (paper section 3.3) ------------------------------------
MIN_PARCEL_AREA_M2 = 100  # patches below this are dropped as noise
SIMPLIFY_TOLERANCE_M = 0.5  # boundary smoothing tolerance

# --- Multi-scale region merging ---------------------------------------------
# paper: eCognition scale=42, shape=0.4, compactness=0.5. eCognition is
# proprietary and unavailable; multiscale_segmentation.py reimplements the
# same Baatz-Schaepe merging criterion on the open scikit-image/networkx stack.
MS_SCALE = 42
MS_SHAPE = 0.4
MS_COMPACTNESS = 0.5
