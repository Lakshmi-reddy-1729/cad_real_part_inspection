"""End-to-end inspection pipeline (UI independent)."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import DetectionConfig
from src.data_loader import PartMapping, validate_consistency
from src.feature_extraction import build_oriented_edge_map
from src.image_preprocessing import normalize_contrast, prepare_for_matching, resize_to, to_gray
from src.image_registration import (RegistrationResult, register_cad_to_real,
                                    select_by_part_support)
from src.mask_processor import PartRegion, extract_part_regions, unknown_label_values
from src.part_detection import (ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN, PartDetector,
                                PartResult)

LOGGER = logging.getLogger(__name__)


@dataclass
class InspectionResult:
    """Everything produced for one CAD/real pair."""

    results: list[PartResult]
    regions: list[PartRegion]
    registration: RegistrationResult
    cad_bgr: np.ndarray
    real_bgr: np.ndarray              # resized to the CAD frame
    label_map: np.ndarray
    mapping: PartMapping
    config: DetectionConfig
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)


def summarize(results: list[PartResult]) -> dict:
    """Aggregate counts.  ``detection_rate_assessable`` = present / assessable."""
    total = len(results)
    by_ext = {k: 0 for k in (PRESENT, ABSENT, UNCERTAIN, NOT_VISIBLE)}
    for r in results:
        by_ext[r.status_extended] += 1
    assessable = total - by_ext[NOT_VISIBLE]
    return {
        "total_parts": total,
        "assessable_parts": assessable,
        "present": by_ext[PRESENT],
        "absent": by_ext[ABSENT],
        "uncertain": by_ext[UNCERTAIN],
        "not_visible": by_ext[NOT_VISIBLE],
        "binary_present": sum(r.status == PRESENT for r in results),
        "binary_absent": sum(r.status == ABSENT for r in results),
        "detection_rate_assessable": (by_ext[PRESENT] / assessable) if assessable else None,
        "detection_rate_total": (by_ext[PRESENT] / total) if total else None,
    }


def run_inspection(cad_bgr: np.ndarray, label_map: np.ndarray, mapping: PartMapping,
                   real_bgr: np.ndarray, config: DetectionConfig | None = None) -> InspectionResult:
    """Run registration + presence detection for every part in ``mapping``."""
    cfg = config or DetectionConfig()
    timings: dict[str, float] = {}
    warnings = list(mapping.warnings) + validate_consistency(cad_bgr, label_map, real_bgr)
    unknown = unknown_label_values(label_map, mapping)
    if unknown:
        warnings.append(f"mask contains pixel values missing from the JSON mapping: {unknown}")

    cad_h, cad_w = cad_bgr.shape[:2]
    real_bgr = resize_to(real_bgr, (cad_w, cad_h))
    work_size = (max(int(round(cad_w * cfg.work_scale)), 2), max(int(round(cad_h * cfg.work_scale)), 2))

    t = time.perf_counter()
    regions = extract_part_regions(label_map, mapping, cfg.min_component_area, cfg.min_visible_area,
                                  cfg.min_part_thickness_px)
    timings["mask_processing"] = time.perf_counter() - t

    t = time.perf_counter()
    cad_norm = prepare_for_matching(cad_bgr, work_size)
    real_norm = prepare_for_matching(real_bgr, work_size)
    object_mask = resize_to((label_map > 0).astype(np.uint8), work_size, nearest=True)
    timings["preprocessing"] = time.perf_counter() - t

    t = time.perf_counter()
    if object_mask.sum() < 100:
        warnings.append("the CAD mask has (almost) no labelled pixels; skipping registration")
        from src.image_registration import RegistrationResult
        registration = RegistrationResult(np.eye(3), "identity", float("nan"), float("nan"))
    else:
        registration = register_cad_to_real(cad_norm, real_norm, object_mask, cfg)
    warnings.extend(registration.warnings)
    timings["registration"] = time.perf_counter() - t

    t = time.perf_counter()
    real_gray = to_gray(resize_to(real_bgr, work_size))
    roi_identity = cv2.erode(object_mask, np.ones((9, 9), np.uint8)) > 0
    edge_map = build_oriented_edge_map(real_gray, cfg.n_orientation_bins, cfg.blur_sigma,
                                       cfg.canny_noise_multiple, cfg.min_edge_length_px,
                                       roi_identity)
    timings["edge_map"] = time.perf_counter() - t

    t = time.perf_counter()
    detector = PartDetector(cfg)
    registration = select_by_part_support(
        registration,
        lambda m: detector.mean_outline_support(regions, edge_map, m, object_mask),
        cfg.registration_min_gain)
    timings["registration"] += time.perf_counter() - t

    t = time.perf_counter()
    results = detector.detect(regions, edge_map, registration.matrix, object_mask)
    timings["detection"] = time.perf_counter() - t

    outcome = InspectionResult(results=results, regions=regions, registration=registration,
                               cad_bgr=cad_bgr, real_bgr=real_bgr, label_map=label_map,
                               mapping=mapping, config=cfg, warnings=warnings, timings=timings)
    outcome.summary = summarize(results)
    return outcome
