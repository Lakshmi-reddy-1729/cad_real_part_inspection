"""Feature extraction: oriented edge maps, contour sampling and SIFT matching."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.image_preprocessing import gradient_components


@dataclass
class OrientedEdgeMap:
    """Edge map of the real image prepared for oriented chamfer matching.

    ``dt[b]`` holds, for every pixel, the distance to the nearest Canny edge
    whose gradient orientation lies within one bin (+-22.5 deg for 8 bins)
    of bin ``b``.  A contour point whose normal falls in bin ``b`` is then
    "supported" when ``dt[b]`` at its location is small.
    """

    dt: np.ndarray            # (n_bins, H, W) float32
    edges: np.ndarray         # (H, W) bool
    energy: np.ndarray        # (H, W) float32 structural energy (smoothed gradient magnitude)
    n_bins: int


def orientation_bin(angle_rad: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantise an orientation (modulo pi) into ``n_bins`` bins."""
    return (np.floor((np.mod(angle_rad, np.pi) / np.pi) * n_bins).astype(np.int32)) % n_bins


def build_oriented_edge_map(gray: np.ndarray, n_bins: int, sigma: float,
                            noise_multiple: float, min_edge_length: int,
                            roi: np.ndarray | None = None) -> OrientedEdgeMap:
    """Detect edges and build per-orientation distance transforms.

    The Canny threshold is ``noise_multiple`` times the *median* gradient
    magnitude inside ``roi`` (the object region).  The median of a mostly
    smooth surface is a robust noise estimate, so the threshold does not
    change when a bolt is added or removed, and the busy background
    (which would dominate a global percentile) is ignored.  Edge fragments
    shorter than ``min_edge_length`` pixels are discarded as noise.
    """
    gx, gy = gradient_components(gray, sigma)
    magnitude = np.hypot(gx, gy)
    reference = magnitude[roi] if roi is not None and roi.any() else magnitude
    high = max(noise_multiple * float(np.median(reference)), 6.0)
    smooth8 = np.clip(cv2.GaussianBlur(gray, (0, 0), sigma), 0, 255).astype(np.uint8)
    # Canny (L2 gradient, 3x3 Sobel) uses the same scale as ``magnitude`` above.
    edges = (cv2.Canny(smooth8, 0.5 * high, high, apertureSize=3, L2gradient=True) > 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = np.zeros(n_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_edge_length
    edges = keep[labels]
    bins = orientation_bin(np.arctan2(gy, gx), n_bins)
    height, width = gray.shape
    dt = np.empty((n_bins, height, width), dtype=np.float32)
    for b in range(n_bins):
        compatible = edges & ((bins == b) | (bins == (b + 1) % n_bins) | (bins == (b - 1) % n_bins))
        source = np.where(compatible, 0, 255).astype(np.uint8)
        dt[b] = cv2.distanceTransform(source, cv2.DIST_L2, 3)
    energy = cv2.GaussianBlur(magnitude, (0, 0), 1.0)
    energy /= float(np.percentile(energy, 99)) + 1e-6
    return OrientedEdgeMap(dt=dt, edges=edges, energy=energy.astype(np.float32), n_bins=n_bins)


def resample_closed_contour(contour_xy: np.ndarray, n_points: int) -> np.ndarray:
    """Resample a closed polygon to ``n_points`` equally spaced points."""
    pts = np.asarray(contour_xy, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return pts.astype(np.float32)
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = cumulative[-1]
    if total <= 0:
        return pts[:1].repeat(n_points, axis=0).astype(np.float32)
    targets = np.linspace(0.0, total, n_points, endpoint=False)
    x = np.interp(targets, cumulative, closed[:, 0])
    y = np.interp(targets, cumulative, closed[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def contour_normals(points: np.ndarray, window: int = 3) -> np.ndarray:
    """Orientation (radians, modulo pi) of the normal at each polygon point."""
    ahead = np.roll(points, -window, axis=0)
    behind = np.roll(points, window, axis=0)
    tangent = ahead - behind
    return np.mod(np.arctan2(tangent[:, 0], -tangent[:, 1]), np.pi)


def largest_outer_contour(mask: np.ndarray) -> np.ndarray:
    """Outer contour (N x 2, x/y) of the largest blob of a binary crop."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), dtype=np.float32)
    biggest = max(contours, key=cv2.contourArea)
    return biggest.reshape(-1, 2).astype(np.float32) - 1.0


def sift_homography(gray_src: np.ndarray, gray_dst: np.ndarray, min_inliers: int,
                    ratio: float = 0.8, ransac_px: float = 4.0):
    """Estimate a homography src->dst with SIFT + ratio test + RANSAC.

    Returns ``(H, n_inliers, n_matches)``; ``H`` is ``None`` when too few
    reliable correspondences exist.
    """
    sift = cv2.SIFT_create(nfeatures=4000)
    kp_a, des_a = sift.detectAndCompute(gray_src, None)
    kp_b, des_b = sift.detectAndCompute(gray_dst, None)
    if des_a is None or des_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return None, 0, 0
    pairs = cv2.BFMatcher().knnMatch(des_a, des_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return None, 0, len(good)
    src = np.float32([kp_a[m.queryIdx].pt for m in good])
    dst = np.float32([kp_b[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    n_inliers = int(inliers.sum()) if inliers is not None else 0
    if matrix is None or n_inliers < min_inliers:
        return None, n_inliers, len(good)
    return matrix, n_inliers, len(good)
