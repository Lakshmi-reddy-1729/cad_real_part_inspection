"""Extraction of individual part regions from the segmentation mask."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.data_loader import PartMapping


@dataclass
class PartInstance:
    """One connected region of a part (full-resolution pixel units)."""

    area: int
    bbox: tuple[int, int, int, int]          # x, y, w, h in the CAD frame
    mask: np.ndarray                          # uint8 crop (1 = part), size h x w
    centroid: tuple[float, float]


@dataclass
class PartRegion:
    """All mask information for one JSON part."""

    name: str
    value: int
    raw_pixel_count: int
    instances: list[PartInstance] = field(default_factory=list)
    n_fragments: int = 0                      # tiny components that were discarded
    assessable: bool = False
    reason: str = ""

    @property
    def visible_area(self) -> int:
        return sum(i.area for i in self.instances)

    @property
    def largest_area(self) -> int:
        return max((i.area for i in self.instances), default=0)


def unknown_label_values(label_map: np.ndarray, mapping: PartMapping) -> list[int]:
    """Non-zero mask values that are not listed in the JSON mapping."""
    known = {p.value for p in mapping.parts}
    present = {int(v) for v in np.unique(label_map) if v != 0}
    return sorted(present - known)


def filled_footprint(mask: np.ndarray) -> np.ndarray:
    """Fill holes of a binary crop (e.g. the hole of a washer ring).

    A washer is visible only as a ring because the bolt head covers its
    centre; its physical footprint is the filled disc.
    """
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(padded)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled[1:-1, 1:-1]


def extract_part_regions(label_map: np.ndarray, mapping: PartMapping,
                         min_component_area: int, min_visible_area: int,
                         min_thickness: float = 0.0) -> list[PartRegion]:
    """Build a :class:`PartRegion` for every part of the JSON mapping.

    Connected components smaller than ``min_component_area`` pixels, or
    thinner than ``min_thickness`` pixels (twice the largest inscribed
    circle radius), are treated as rendering slivers (anti-aliasing /
    z-fighting at part borders - these can be long but are always thin).  A part is *assessable* when at least one component reaches
    ``min_visible_area`` pixels; otherwise it is too small (or completely
    hidden) in this CAD view to be judged against the photograph.
    """
    if label_map.ndim != 2:
        raise ValueError("label_map must be 2-D")
    max_value = int(label_map.max()) if label_map.size else 0
    counts = np.bincount(label_map.ravel().astype(np.int64), minlength=max_value + 1)

    regions: list[PartRegion] = []
    for part in mapping.parts:
        raw = int(counts[part.value]) if part.value <= max_value else 0
        region = PartRegion(name=part.name, value=part.value, raw_pixel_count=raw)
        if raw == 0:
            region.reason = "not present in the CAD mask (fully hidden in this view)"
            regions.append(region)
            continue

        binary = label_map == part.value
        ys, xs = np.nonzero(binary)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        crop = binary[y0:y1, x0:x1].astype(np.uint8)
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(crop, connectivity=8)
        for idx in range(1, n_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_component_area:
                region.n_fragments += 1
                continue
            cx, cy, cw, ch = (int(stats[idx, k]) for k in
                              (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                               cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            comp = (labels[cy:cy + ch, cx:cx + cw] == idx).astype(np.uint8)
            if min_thickness > 0:
                padded = cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                if 2.0 * cv2.distanceTransform(padded, cv2.DIST_L2, 3).max() < min_thickness:
                    region.n_fragments += 1
                    continue
            region.instances.append(PartInstance(
                area=area, bbox=(x0 + cx, y0 + cy, cw, ch), mask=comp,
                centroid=(x0 + float(centroids[idx][0]), y0 + float(centroids[idx][1]))))
        region.instances.sort(key=lambda i: i.area, reverse=True)

        if region.largest_area >= min_visible_area:
            region.assessable = True
            region.reason = (f"{len(region.instances)} region(s), "
                             f"largest {region.largest_area} px")
        elif region.instances:
            region.reason = (f"only {region.largest_area} px visible "
                             f"(< {min_visible_area} px needed)")
        else:
            region.reason = (f"only rendering slivers ({raw} px in {region.n_fragments} "
                             "fragments); effectively hidden in this view")
        regions.append(region)
    return regions


def part_colors(values: list[int]) -> dict[int, tuple[int, int, int]]:
    """Distinct, reproducible BGR colours for the given pixel values."""
    colors: dict[int, tuple[int, int, int]] = {}
    for rank, value in enumerate(values):
        hue = int((rank * 47) % 180)          # golden-angle-like hue walk
        sat = 230 if rank % 2 == 0 else 170
        val = 255 if rank % 3 else 215
        bgr = cv2.cvtColor(np.uint8([[[hue, sat, val]]]), cv2.COLOR_HSV2BGR)[0, 0]
        colors[value] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return colors
