"""Shared fixtures: small synthetic CAD/real scenes (no dataset needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DetectionConfig  # noqa: E402
from src.data_loader import PartInfo, PartMapping  # noqa: E402

W, H = 900, 700
DISCS = {2: (300, 300, 55), 3: (560, 330, 45)}      # value -> (cx, cy, radius)


def make_label_map(include=(2, 3)) -> np.ndarray:
    labels = np.zeros((H, W), np.uint8)
    cv2.rectangle(labels, (150, 120), (750, 600), 1, -1)               # large "box"
    for value in include:
        cx, cy, r = DISCS[value]
        cv2.circle(labels, (cx, cy), r, value, -1)
    return labels


def make_real(include=(2, 3), shift=(0, 0), brightness=1.0, noise=0.0, seed=0) -> np.ndarray:
    """A grey panel with bright discs (+ dark rim) where the parts are."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(img, (150, 120), (750, 600), (95, 95, 95), -1)
    for value in include:
        cx, cy, r = DISCS[value]
        c = (cx + shift[0], cy + shift[1])
        cv2.circle(img, c, r + 5, (40, 40, 40), -1)
        cv2.circle(img, c, r, (190, 190, 190), -1)
        cv2.circle(img, c, r // 2, (150, 150, 150), 3)
    img = np.clip(img.astype(np.float32) * brightness + rng.normal(0, noise, img.shape), 0, 255)
    return img.astype(np.uint8)


@pytest.fixture
def mapping():
    return PartMapping(parts=[PartInfo("box", 1), PartInfo("disc_a", 2), PartInfo("disc_b", 3),
                              PartInfo("hidden", 4)])


@pytest.fixture
def cfg():
    return DetectionConfig(work_scale=1.0, min_component_area=60, min_visible_area=500, min_part_thickness_px=6,
                           null_samples=80, null_grid_step_px=12, min_edge_length_px=20,
                           max_search_radius_px=20, registration_downscale=1.0)


@pytest.fixture
def cad_image():
    return np.full((H, W, 3), 30, np.uint8)
