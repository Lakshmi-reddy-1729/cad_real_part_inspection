"""CAD-to-real image registration.

The CAD render and the photograph have very different appearance (dark
synthetic shading versus a real, cluttered scene), so appearance based
feature matching is unreliable.  The registration therefore evaluates a
set of candidate transforms and keeps the best one according to an
appearance-independent criterion: the correlation of gradient-magnitude
maps inside the CAD object region.

Candidates (ordered by complexity):
    1. identity (the CAD view was rendered from the photographed pose)
    2. SIFT feature matching + RANSAC homography (kept as a candidate; it
       is only accepted when it is geometrically valid *and* scores better)
    3. ECC maximisation on gradient maps: translation, affine, homography

A more complex model is only preferred when it improves the score by at
least ``registration_min_gain`` (Occam's razor, avoids over-fitting).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import DetectionConfig
from src.feature_extraction import sift_homography
from src.image_preprocessing import gradient_magnitude

LOGGER = logging.getLogger(__name__)


@dataclass
class RegistrationCandidate:
    name: str
    matrix: np.ndarray | None
    score: float
    accepted: bool
    note: str = ""
    part_support: float = float("nan")   # mean outline support of the parts under this transform


@dataclass
class RegistrationResult:
    """Transform mapping CAD working-frame coordinates onto the real image."""

    matrix: np.ndarray                    # 3x3, CAD -> real, working-scale pixels
    method: str
    score: float
    identity_score: float
    candidates: list[RegistrationCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def alignment_score(real_grad: np.ndarray, cad_grad: np.ndarray,
                    object_mask: np.ndarray, matrix: np.ndarray) -> float:
    """Masked Pearson correlation between the real gradient map and the
    CAD gradient map warped into the real frame."""
    height, width = real_grad.shape
    warped = cv2.warpPerspective(cad_grad, matrix, (width, height), flags=cv2.INTER_LINEAR)
    region = cv2.warpPerspective(object_mask.astype(np.uint8), matrix, (width, height),
                                 flags=cv2.INTER_NEAREST) > 0
    if region.sum() < 100:
        return -1.0
    a = real_grad[region].astype(np.float64)
    b = warped[region].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else -1.0


def _plausible(matrix: np.ndarray, object_mask: np.ndarray, max_shift_frac: float) -> bool:
    """Reject transforms that move the CAD object's bounding-box corners
    further than ``max_shift_frac`` of the image diagonal.

    The CAD view is expected to be rendered close to the photographed pose;
    the registration only has to correct moderate misalignment.  Larger
    corrections are far more likely to be fits to clutter than real pose
    differences, so they are rejected (and reported) rather than trusted.
    """
    ys, xs = np.nonzero(object_mask)
    if len(xs) == 0:
        return False
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    try:
        moved = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
    except cv2.error:
        return False
    if not np.all(np.isfinite(moved)):
        return False
    h, w = object_mask.shape
    shift = np.hypot(*(moved - corners.reshape(-1, 2)).T).max()
    return bool(shift <= max_shift_frac * np.hypot(w, h))


def _ecc(real_grad: np.ndarray, cad_grad: np.ndarray, object_mask: np.ndarray,
         motion: int, levels=(0.25, 0.5, 1.0)) -> np.ndarray | None:
    """Coarse-to-fine ECC; returns the 3x3 matrix CAD->real or ``None``."""
    warp = np.eye(3, dtype=np.float32) if motion == cv2.MOTION_HOMOGRAPHY \
        else np.eye(2, 3, dtype=np.float32)
    previous = None
    mask_u8 = cv2.dilate(object_mask.astype(np.uint8), np.ones((9, 9), np.uint8))
    for scale in levels:
        def shrink(img, nearest=False):
            return cv2.resize(img, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
        if previous is not None:
            ratio = scale / previous
            if motion == cv2.MOTION_HOMOGRAPHY:
                d = np.diag([ratio, ratio, 1.0]).astype(np.float32)
                warp = (d @ warp @ np.linalg.inv(d)).astype(np.float32)
            else:
                warp[:, 2] *= ratio
        try:
            _, warp = cv2.findTransformECC(
                shrink(real_grad), shrink(cad_grad), warp, motion,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6),
                shrink(mask_u8, True), 5)
        except cv2.error as exc:
            LOGGER.info("ECC failed at scale %.2f: %s", scale, exc)
            return None
        previous = scale
    w3 = np.eye(3) if motion == cv2.MOTION_HOMOGRAPHY else np.vstack([warp, [0, 0, 1]])
    w3 = np.asarray(warp if motion == cv2.MOTION_HOMOGRAPHY else w3, dtype=np.float64)
    try:
        return np.linalg.inv(w3)          # ECC returns real->CAD; we need CAD->real
    except np.linalg.LinAlgError:
        return None


def register_cad_to_real(cad_gray: np.ndarray, real_gray: np.ndarray,
                         object_mask: np.ndarray, config: DetectionConfig) -> RegistrationResult:
    """Choose the best CAD->real transform (inputs and result at the working scale).

    ``cad_gray`` / ``real_gray`` must already be contrast-normalised.  For
    speed the search runs on images shrunk by ``registration_downscale``;
    the resulting matrices are converted back to the working frame.
    """
    f = config.registration_downscale
    if f >= 1.0:
        return _register(cad_gray, real_gray, object_mask, config)
    def shrink(img, nearest=False):
        return cv2.resize(img, None, fx=f, fy=f,
                          interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    result = _register(shrink(cad_gray), shrink(real_gray), shrink(object_mask, True), config)
    up = np.diag([1.0 / f, 1.0 / f, 1.0])
    down = np.diag([f, f, 1.0])
    result.matrix = up @ result.matrix @ down
    for cand in result.candidates:
        if cand.matrix is not None:
            cand.matrix = up @ cand.matrix @ down
    return result


def _register(cad_gray: np.ndarray, real_gray: np.ndarray,
              object_mask: np.ndarray, config: DetectionConfig) -> RegistrationResult:
    size = (real_gray.shape[1], real_gray.shape[0])
    real_grad = gradient_magnitude(real_gray, 2.0)
    cad_grad = gradient_magnitude(cad_gray, 2.0)
    identity = np.eye(3)
    identity_score = alignment_score(real_grad, cad_grad, object_mask, identity)
    candidates = [RegistrationCandidate("identity", identity, identity_score, True)]

    # SIFT + RANSAC homography (appearance based) -------------------------------
    matrix, n_inl, n_match = sift_homography(cad_gray, real_gray, config.sift_min_inliers)
    if matrix is None:
        candidates.append(RegistrationCandidate(
            "sift_homography", None, float("nan"), False,
            f"rejected: {n_inl} inliers from {n_match} matches "
            f"(< {config.sift_min_inliers} needed)"))
    elif not _plausible(matrix, object_mask, config.registration_max_shift_frac):
        candidates.append(RegistrationCandidate(
            "sift_homography", matrix, float("nan"), False, "rejected: moves the object box by more than the allowed fraction"))
    else:
        candidates.append(RegistrationCandidate(
            "sift_homography", matrix,
            alignment_score(real_grad, cad_grad, object_mask, matrix), True,
            f"{n_inl} inliers"))

    # ECC on gradient maps ------------------------------------------------------
    for name, motion in (("ecc_translation", cv2.MOTION_TRANSLATION),
                         ("ecc_affine", cv2.MOTION_AFFINE),
                         ("ecc_homography", cv2.MOTION_HOMOGRAPHY)):
        m = _ecc(real_grad, cad_grad, object_mask, motion)
        if m is None:
            candidates.append(RegistrationCandidate(name, None, float("nan"), False,
                                                    "ECC did not converge"))
        elif not _plausible(m, object_mask, config.registration_max_shift_frac):
            candidates.append(RegistrationCandidate(name, m, float("nan"), False,
                                                    "rejected: moves the object box by more than the allowed fraction"))
        else:
            candidates.append(RegistrationCandidate(
                name, m, alignment_score(real_grad, cad_grad, object_mask, m), True))

    # Model selection with a complexity penalty ---------------------------------
    best = candidates[0]
    for cand in candidates[1:]:
        if cand.accepted and cand.matrix is not None and \
                cand.score > best.score + config.registration_min_gain:
            best = cand
    warnings: list[str] = []
    if best.score < 0.15:
        warnings.append(f"weak CAD-to-real alignment (score {best.score:.2f}); "
                        "detections may be unreliable")
    return RegistrationResult(matrix=np.asarray(best.matrix, dtype=np.float64), method=best.name,
                              score=best.score, identity_score=identity_score,
                              candidates=candidates, warnings=warnings)


def select_by_part_support(result: RegistrationResult, scorer, min_gain: float) -> RegistrationResult:
    """Re-select the global transform by how well *parts* align under it.

    The gradient-correlation score used by :func:`register_cad_to_real` is
    dominated by the large box silhouette.  What the detector needs is that
    the small parts land close to their physical counterparts, so each
    accepted candidate is scored by ``scorer(matrix)`` (the mean oriented-edge
    support of the assessable parts).  The simplest candidate wins unless a
    more complex one improves the score by ``min_gain``.
    """
    best = None
    for cand in result.candidates:                 # candidates are ordered by complexity
        if not cand.accepted or cand.matrix is None:
            continue
        cand.part_support = float(scorer(cand.matrix))
        if best is None or cand.part_support > best.part_support + min_gain:
            best = cand
    if best is not None:
        result.matrix = np.asarray(best.matrix, dtype=np.float64)
        result.method = best.name
        result.score = best.score
    return result
