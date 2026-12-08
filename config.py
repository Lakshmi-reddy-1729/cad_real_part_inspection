"""Central configuration for the CAD-vs-real part inspection pipeline.

Every threshold used by the detector lives here so that the decision logic
is transparent and reproducible.  None of the values are tuned per image:
statistical thresholds are expressed as significance levels against a null
distribution that is re-estimated for every part and every image.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters of the presence-detection pipeline."""

    # ---- working resolution -------------------------------------------------
    work_scale: float = 0.5          # processing scale relative to the CAD image

    # ---- mask processing (full-resolution pixel units) ----------------------
    min_component_area: int = 400    # smaller connected components = rendering slivers
    min_visible_area: int = 2000     # a part needs one component this large to be assessable
    min_part_thickness_px: int = 8   # components thinner than this (full-res) are border slivers

    # ---- oriented edge matching (working-scale pixel units) -----------------
    n_orientation_bins: int = 8      # gradient orientation quantisation (mod 180 deg)
    edge_tolerance_px: float = 2.5   # contour point is "supported" if an edge of
                                     # compatible orientation lies this close
    canny_noise_multiple: float = 6.0  # high Canny threshold = this x median gradient inside the object
    min_edge_length_px: int = 30     # shorter edge fragments are noise (paint grain, JPEG)
    blur_sigma: float = 1.8
    max_contour_points: int = 160    # contour samples per instance
    search_radius_frac: float = 0.20  # local search radius = frac * part diameter
    min_search_radius_px: int = 10
    max_search_radius_px: int = 30
    search_step_px: int = 2

    # ---- null distribution --------------------------------------------------
    null_samples: int = 150
    null_grid_step_px: int = 10
    min_null_valid: int = 25         # fewer valid null positions -> fall back to whole image
    substrate_area_frac: float = 0.30  # parts covering more of the object than this
                                     # are "substrate" (e.g. the box) and never block null positions
    interior_sample_points: int = 250

    # ---- decision thresholds ------------------------------------------------
    alpha_present: float = 0.01      # p-value needed for a confident PRESENT
    alpha_absent: float = 0.05       # p-value above which evidence is "not significant"
    min_support_present: float = 0.55  # at least this fraction of the contour must be matched
    low_support_absent: float = 0.40   # below this the contour is clearly not matched
    energy_z_present: float = 2.0    # structural-energy z-score corroborating presence
    null_ceiling: float = 0.85       # if chance support already exceeds this the test is unreliable

    # ---- registration -------------------------------------------------------
    registration_min_gain: float = 0.01   # complexity penalty when choosing a transform
    registration_downscale: float = 0.5   # registration runs at this fraction of the working scale
    registration_max_shift_frac: float = 0.03  # max corner displacement of the object box (fraction of image diagonal)
    sift_min_inliers: int = 15

    random_seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# Dataset file-name conventions (regular expressions, case-insensitive).
CAD_PATTERNS = (r"^FG", r"_CAD", r"^CAD")
MASK_PATTERNS = (r"mask",)
REAL_PATTERNS = (r"^BG", r"_Real", r"^Real")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MASK_EXTENSIONS = (".bmp", ".png", ".tif", ".tiff")

# Colours (BGR) used by the visualisations.
COLOR_PRESENT = (60, 200, 60)
COLOR_ABSENT = (40, 40, 230)
COLOR_UNCERTAIN = (0, 190, 255)
COLOR_NOT_ASSESSABLE = (150, 150, 150)
