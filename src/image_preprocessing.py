"""Image preprocessing and normalisation helpers."""
from __future__ import annotations

import cv2
import numpy as np


def resize_to(image: np.ndarray, size_wh: tuple[int, int], nearest: bool = False) -> np.ndarray:
    """Resize ``image`` to (width, height)."""
    w, h = size_wh
    if image.shape[1] == w and image.shape[0] == h:
        return image
    shrink = w < image.shape[1]
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return cv2.resize(image, (w, h), interpolation=interp)


def to_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def normalize_contrast(gray: np.ndarray, clip_limit: float = 3.0, tile: int = 8) -> np.ndarray:
    """CLAHE: reduces the influence of lighting / exposure differences
    (a dark CAD render versus a bright photograph)."""
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(gray)


def gradient_components(gray: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (gx, gy) of a Gaussian-smoothed float32 image."""
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    return cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)


def gradient_magnitude(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Gradient magnitude normalised by its 99th percentile (illumination-invariant scale)."""
    gx, gy = gradient_components(gray, sigma)
    mag = np.hypot(gx, gy)
    return mag / (float(np.percentile(mag, 99)) + 1e-6)


def prepare_for_matching(bgr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Resize to the working frame and return a contrast-normalised grayscale image."""
    return normalize_contrast(to_gray(resize_to(bgr, size_wh)))
