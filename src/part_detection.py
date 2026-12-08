"""Part presence detection by oriented-edge matching with a null distribution.

For every assessable CAD part the outline of its mask region is mapped into
the real image (global registration) and searched locally for *oriented*
edge support: a contour point counts as supported when the real image has an
edge, at compatible orientation, within a few pixels.  The fraction of
supported points (``support``) is the match score.

A high score alone is not proof of presence (clutter produces edges), so
the same contour is also placed at many random positions on the object
that do *not* contain the part, with the identical local search.  This
yields a null distribution of "support by chance".  The observed support
is turned into an empirical p-value, and structural energy inside the part
footprint provides an independent corroboration.  All thresholds are
significance levels (see ``config.DetectionConfig``), not per-image tuning.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import DetectionConfig
from src.feature_extraction import (OrientedEdgeMap, contour_normals,
                                    largest_outer_contour, orientation_bin,
                                    resample_closed_contour)
from src.mask_processor import PartInstance, PartRegion, filled_footprint

LOGGER = logging.getLogger(__name__)

PRESENT = "PRESENT"
ABSENT = "ABSENT"
UNCERTAIN = "UNCERTAIN"
NOT_VISIBLE = "NOT_VISIBLE"


@dataclass
class InstanceEvidence:
    """Detection evidence for one connected region of a part (working-scale pixels)."""

    support: float
    offset: tuple[int, int]
    p_value: float
    z_score: float
    energy: float
    energy_z: float
    null_n: int
    null_mean: float
    null_q99: float
    null_domain: str
    matched: np.ndarray            # bool per contour point at the best offset
    polygon_expected: np.ndarray   # (N, 2) where the CAD says the part should be
    polygon_detected: np.ndarray   # (N, 2) at the best-matching offset
    search_radius: int
    null_support: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass
class PartResult:
    """Final per-part result (binary + extended status)."""

    name: str
    value: int
    status: str                    # mandatory binary output: PRESENT / ABSENT
    status_extended: str           # PRESENT / ABSENT / UNCERTAIN / NOT_VISIBLE
    assessable: bool
    match_score: float | None
    p_value: float | None
    z_score: float | None
    energy_z: float | None
    displacement_px: float | None  # full-resolution pixels
    n_instances: int
    visible_area_px: int
    reason: str
    evidence: InstanceEvidence | None = None
    work_scale: float = 1.0


# --------------------------------------------------------------------------
# decision rule (pure function, unit-tested)
# --------------------------------------------------------------------------
def decide(support: float, p_value: float, energy_z: float, null_q99: float,
           null_n: int, cfg: DetectionConfig,
           energy_applicable: bool = True) -> tuple[str, str, str]:
    """Return ``(binary_status, extended_status, reason)``.

    ``energy_applicable`` is False when the null placements were not drawn
    from comparable surface (very large parts such as the box), in which case
    the interior-structure corroboration is skipped.
    """
    if null_n < cfg.min_null_valid:
        status = PRESENT if (support >= cfg.min_support_present and p_value <= cfg.alpha_absent) else ABSENT
        return status, UNCERTAIN, (f"only {null_n} comparison positions available; "
                                   "significance cannot be established")
    if null_q99 >= cfg.null_ceiling:
        status = PRESENT if support >= cfg.min_support_present else ABSENT
        return status, UNCERTAIN, (f"chance support is already {null_q99:.2f} here "
                                   "(cluttered surroundings); test is not discriminative")
    # An empirical p-value from N null samples cannot be smaller than 1/(N+1);
    # a requested significance level finer than that is unattainable, so it is
    # clamped to the resolution of the null distribution.
    floor = 1.0 / (null_n + 1)
    alpha_present = max(cfg.alpha_present, floor + 1e-9)
    alpha_absent = max(cfg.alpha_absent, floor + 1e-9)
    significant = p_value <= alpha_present
    structured = (energy_z >= cfg.energy_z_present) or not energy_applicable
    if support >= cfg.min_support_present and significant and structured:
        return PRESENT, PRESENT, (f"{support:.0%} of the outline is supported by oriented edges "
                                  f"(p={p_value:.3f}) and the interior has structure")
    if (support < cfg.low_support_absent or p_value > alpha_absent) and not structured:
        return ABSENT, ABSENT, (f"outline support {support:.0%} is not above chance "
                                f"(p={p_value:.3f}) and no structure in the footprint")
    binary = PRESENT if (support >= cfg.min_support_present and p_value <= alpha_absent) else ABSENT
    return binary, UNCERTAIN, (f"mixed evidence: support {support:.0%}, p={p_value:.3f}, "
                               f"structure z={energy_z:.1f}")


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def instance_polygon(instance: PartInstance, matrix: np.ndarray, work_scale: float,
                     n_points: int) -> np.ndarray:
    """Footprint outline of ``instance`` in the real working frame, resampled."""
    footprint = filled_footprint(instance.mask)
    contour = largest_outer_contour(footprint)
    if len(contour) < 3:
        return np.zeros((0, 2), dtype=np.float32)
    contour = contour + np.array(instance.bbox[:2], dtype=np.float32)   # CAD full-res frame
    contour = contour * work_scale                                      # CAD working frame
    mapped = cv2.perspectiveTransform(contour.reshape(-1, 1, 2).astype(np.float64),
                                      matrix).reshape(-1, 2)
    return resample_closed_contour(mapped, n_points)


def search_offsets(radius: int, step: int) -> np.ndarray:
    """Integer (dx, dy) offsets inside a disc of ``radius``."""
    axis = np.arange(-radius, radius + 1, step)
    gx, gy = np.meshgrid(axis, axis)
    keep = gx ** 2 + gy ** 2 <= radius ** 2
    offsets = np.stack([gx[keep], gy[keep]], axis=1).astype(np.int32)
    return offsets


def best_support(dt: np.ndarray, points: np.ndarray, bins: np.ndarray, base: np.ndarray,
                 offsets: np.ndarray, tolerance: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Oriented chamfer support maximised over ``offsets``.

    ``base`` is an extra translation applied to ``points`` (used to place a
    null sample).  Returns ``(support, best_offset, matched_mask)``.
    """
    height, width = dt.shape[1:]
    xs = np.clip(np.rint(points[None, :, 0] + base[0] + offsets[:, None, 0]).astype(np.int32), 0, width - 1)
    ys = np.clip(np.rint(points[None, :, 1] + base[1] + offsets[:, None, 1]).astype(np.int32), 0, height - 1)
    matched = dt[bins[None, :], ys, xs] <= tolerance           # (K, P)
    support = matched.mean(axis=1)
    # prefer the smallest displacement among equally good offsets
    penalty = 1e-4 * np.hypot(offsets[:, 0], offsets[:, 1])
    k = int(np.argmax(support - penalty))
    return float(support[k]), offsets[k], matched[k]


def _interior_samples(polygon: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random integer pixel positions inside ``polygon`` (working frame)."""
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int) - 1
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int) + 2
    canvas = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(canvas, [np.rint(polygon - [x0, y0]).astype(np.int32)], 1)
    ys, xs = np.nonzero(canvas)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    pick = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
    return np.stack([xs[pick] + x0, ys[pick] + y0], axis=1).astype(np.int32)


def _polygon_area(poly: np.ndarray) -> float:
    return float(cv2.contourArea(poly.astype(np.float32).reshape(-1, 1, 2)))


# --------------------------------------------------------------------------
# detector
# --------------------------------------------------------------------------
class PartDetector:
    """Runs presence detection for all parts of one CAD/real image pair."""

    def __init__(self, config: DetectionConfig):
        self.cfg = config

    # ---- public API ------------------------------------------------------
    def detect(self, regions: list[PartRegion], edge_map: OrientedEdgeMap,
               matrix: np.ndarray, object_mask: np.ndarray) -> list[PartResult]:
        """``object_mask`` is the CAD object silhouette at the working scale."""
        cfg = self.cfg
        height, width = edge_map.edges.shape
        warped_object = cv2.warpPerspective(object_mask.astype(np.uint8), matrix, (width, height),
                                            flags=cv2.INTER_NEAREST) > 0
        valid_domain = cv2.erode(warped_object.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        object_area = float(warped_object.sum()) or 1.0

        # Polygons and occupancy of every assessable instance --------------------
        polygons: dict[tuple[int, int], np.ndarray] = {}
        occupancy = np.zeros((height, width), np.int16)
        substrate: set[tuple[int, int]] = set()
        own_masks: dict[tuple[int, int], np.ndarray] = {}
        for ri, region in enumerate(regions):
            if not region.assessable:
                continue
            for ii, inst in enumerate(region.instances):
                if inst.area < cfg.min_visible_area and ii > 0:
                    continue          # secondary slivers are not evaluated
                poly = instance_polygon(inst, matrix, cfg.work_scale, cfg.max_contour_points)
                if len(poly) < 8:
                    continue
                polygons[(ri, ii)] = poly
                if _polygon_area(poly) > cfg.substrate_area_frac * object_area:
                    substrate.add((ri, ii))
                    continue
                canvas = np.zeros((height, width), np.uint8)
                cv2.fillPoly(canvas, [np.rint(poly).astype(np.int32)], 1)
                own_masks[(ri, ii)] = canvas
                occupancy += canvas

        results: list[PartResult] = []
        for ri, region in enumerate(regions):
            if not region.assessable:
                results.append(self._not_assessable(region))
                continue
            evidences: list[InstanceEvidence] = []
            for ii in range(len(region.instances)):
                poly = polygons.get((ri, ii))
                if poly is None:
                    continue
                blocked = occupancy - own_masks[(ri, ii)] if (ri, ii) in own_masks else occupancy
                blocked = cv2.dilate((blocked > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                evidences.append(self._instance_evidence(
                    poly, edge_map, valid_domain, blocked, seed=cfg.random_seed + 1000 * ri + ii))
            if not evidences:
                results.append(self._not_assessable(region, "no usable outline"))
                continue
            best = max(evidences, key=lambda e: (e.support, -e.p_value))
            binary, extended, reason = decide(best.support, best.p_value, best.energy_z,
                                              best.null_q99, best.null_n, cfg,
                                              energy_applicable=best.null_domain == "object")
            results.append(PartResult(
                name=region.name, value=region.value, status=binary, status_extended=extended,
                assessable=True, match_score=best.support, p_value=best.p_value,
                z_score=best.z_score, energy_z=best.energy_z,
                displacement_px=float(np.hypot(*best.offset)) / cfg.work_scale,
                n_instances=len(evidences), visible_area_px=region.visible_area,
                reason=reason, evidence=best, work_scale=cfg.work_scale))
        return results

    def mean_outline_support(self, regions: list[PartRegion], edge_map: OrientedEdgeMap,
                             matrix: np.ndarray, object_mask: np.ndarray) -> float:
        """Mean best oriented-edge support over the assessable, non-substrate parts.

        Used to choose between candidate registrations (cheap: no null
        distribution is evaluated).
        """
        cfg = self.cfg
        height, width = edge_map.edges.shape
        object_area = float(object_mask.sum()) or 1.0
        values = []
        for region in regions:
            if not region.assessable:
                continue
            poly = instance_polygon(region.instances[0], matrix, cfg.work_scale,
                                    cfg.max_contour_points)
            if len(poly) < 8 or _polygon_area(poly) > cfg.substrate_area_frac * object_area:
                continue
            bins, radius, offsets = self._search_setup(poly, edge_map)
            support, _, _ = best_support(edge_map.dt, poly, bins, np.zeros(2), offsets,
                                         cfg.edge_tolerance_px)
            values.append(support)
        return float(np.mean(values)) if values else 0.0

    def _search_setup(self, polygon: np.ndarray, edge_map: OrientedEdgeMap):
        cfg = self.cfg
        bins = orientation_bin(contour_normals(polygon), edge_map.n_bins)
        diameter = float(np.sqrt(4.0 * max(_polygon_area(polygon), 1.0) / np.pi))
        radius = int(np.clip(cfg.search_radius_frac * diameter,
                             cfg.min_search_radius_px, cfg.max_search_radius_px))
        return bins, radius, search_offsets(radius, cfg.search_step_px)

    # ---- internals -------------------------------------------------------
    @staticmethod
    def _not_assessable(region: PartRegion, reason: str | None = None) -> PartResult:
        return PartResult(
            name=region.name, value=region.value, status=ABSENT, status_extended=NOT_VISIBLE,
            assessable=False, match_score=None, p_value=None, z_score=None, energy_z=None,
            displacement_px=None, n_instances=len(region.instances),
            visible_area_px=region.visible_area,
            reason=(reason or region.reason) + " -> cannot be judged; binary label is a default")

    def _instance_evidence(self, polygon: np.ndarray, edge_map: OrientedEdgeMap,
                           valid_domain: np.ndarray, blocked: np.ndarray, seed: int) -> InstanceEvidence:
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        height, width = edge_map.edges.shape
        bins, radius, offsets = self._search_setup(polygon, edge_map)
        diameter = float(np.sqrt(4.0 * max(_polygon_area(polygon), 1.0) / np.pi))

        support, offset, matched = best_support(edge_map.dt, polygon, bins, np.zeros(2),
                                                offsets, cfg.edge_tolerance_px)

        # ---- null placements ----------------------------------------------
        centroid = polygon.mean(axis=0)
        gx = np.arange(0, width, cfg.null_grid_step_px)
        gy = np.arange(0, height, cfg.null_grid_step_px)
        all_taus = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2).astype(np.float32) - centroid
        norms = np.hypot(all_taus[:, 0], all_taus[:, 1])
        # Fallback ladder for the comparison positions (strictest first):
        #   object : outline stays on the object, far from the part itself
        #   image  : anywhere in the image, far from the part itself
        #   near   : anywhere in the image, at least 0.3 diameters away (huge parts, e.g. the box)
        ladder = (("object", 0.8 * diameter + radius, valid_domain),
                  ("image", 0.8 * diameter + radius, None),
                  ("image-near", 0.3 * diameter + radius, None))
        domain, valid_taus = ladder[0][0], np.zeros((0, 2), np.float32)
        for domain, min_dist, restriction in ladder:
            taus = all_taus[norms >= min_dist]
            valid_taus = taus[self._placement_ok(polygon, taus, width, height, restriction, blocked)]
            if len(valid_taus) >= cfg.min_null_valid:
                break
        if len(valid_taus) > cfg.null_samples:
            valid_taus = valid_taus[rng.choice(len(valid_taus), cfg.null_samples, replace=False)]

        interior = _interior_samples(polygon, cfg.interior_sample_points, rng)
        energy_map = edge_map.energy

        def energy_at(shift: np.ndarray) -> float:
            if len(interior) == 0:
                return 0.0
            xs = np.clip(interior[:, 0] + int(round(shift[0])), 0, width - 1)
            ys = np.clip(interior[:, 1] + int(round(shift[1])), 0, height - 1)
            return float(energy_map[ys, xs].mean())

        energy_obs = energy_at(offset)
        null_support = np.empty(len(valid_taus))
        null_energy = np.empty(len(valid_taus))
        for k, tau in enumerate(valid_taus):
            s, off, _ = best_support(edge_map.dt, polygon, bins, tau, offsets, cfg.edge_tolerance_px)
            null_support[k] = s
            null_energy[k] = energy_at(tau + off)

        n_null = len(valid_taus)
        if n_null:
            p_value = (1.0 + float((null_support >= support).sum())) / (1.0 + n_null)
            z = (support - null_support.mean()) / max(float(null_support.std()), 0.02)
            e_z = (energy_obs - null_energy.mean()) / max(float(null_energy.std()), 0.02)
            q99 = float(np.quantile(null_support, 0.99))
            mean = float(null_support.mean())
        else:
            p_value, z, e_z, q99, mean = 1.0, 0.0, 0.0, 0.0, 0.0
        return InstanceEvidence(
            support=support, offset=(int(offset[0]), int(offset[1])), p_value=p_value,
            z_score=float(z), energy=energy_obs, energy_z=float(e_z), null_n=n_null,
            null_mean=mean, null_q99=q99, null_domain=domain, matched=matched,
            polygon_expected=polygon, polygon_detected=polygon + offset.astype(np.float32),
            search_radius=radius, null_support=null_support)

    @staticmethod
    def _placement_ok(polygon: np.ndarray, taus: np.ndarray, width: int, height: int,
                      valid_domain: np.ndarray | None, blocked: np.ndarray) -> np.ndarray:
        """Which translations keep the whole outline inside the allowed region."""
        if len(taus) == 0:
            return np.zeros(0, dtype=bool)
        sample = polygon[:: max(1, len(polygon) // 40)]
        xs = np.rint(sample[None, :, 0] + taus[:, None, 0]).astype(np.int32)
        ys = np.rint(sample[None, :, 1] + taus[:, None, 1]).astype(np.int32)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        ok = inside.all(axis=1)
        xs_c, ys_c = np.clip(xs, 0, width - 1), np.clip(ys, 0, height - 1)
        ok &= ~blocked[ys_c, xs_c].any(axis=1)
        if valid_domain is not None:
            ok &= valid_domain[ys_c, xs_c].all(axis=1)
        return ok
