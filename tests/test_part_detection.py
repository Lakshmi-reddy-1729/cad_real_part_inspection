import numpy as np
import pytest

from config import DetectionConfig
from src import pipeline
from src.part_detection import ABSENT, NOT_VISIBLE, PRESENT, UNCERTAIN, decide
from tests.conftest import make_label_map, make_real

CFG = DetectionConfig()


# ---------------------------------------------------------------- decision rule
def test_decide_present():
    binary, ext, _ = decide(0.8, 0.007, 4.0, 0.2, 100, CFG)
    assert (binary, ext) == (PRESENT, PRESENT)


def test_decide_absent():
    binary, ext, _ = decide(0.15, 0.5, 0.0, 0.2, 100, CFG)
    assert (binary, ext) == (ABSENT, ABSENT)


def test_decide_low_support_but_structure_is_uncertain():
    _, ext, _ = decide(0.2, 0.2, 5.0, 0.2, 100, CFG)
    assert ext == UNCERTAIN


def test_decide_high_support_without_structure_is_uncertain():
    binary, ext, _ = decide(0.8, 0.007, 0.5, 0.2, 100, CFG)
    assert ext == UNCERTAIN and binary == PRESENT


def test_decide_unreliable_null_is_uncertain():
    _, ext, reason = decide(0.9, 0.007, 4.0, 0.95, 100, CFG)
    assert ext == UNCERTAIN and "chance" in reason


def test_decide_too_few_null_positions_is_uncertain():
    _, ext, _ = decide(0.9, 0.007, 4.0, 0.1, 3, CFG)
    assert ext == UNCERTAIN


def test_decide_energy_not_required_when_not_applicable():
    _, ext, _ = decide(0.8, 0.007, -3.0, 0.3, 100, CFG, energy_applicable=False)
    assert ext == PRESENT


# ------------------------------------------------------------ synthetic scenes
def run(mapping, cfg, cad, real, labels=None):
    return pipeline.run_inspection(cad, labels if labels is not None else make_label_map(),
                                   mapping, real, cfg)


def status(res, name):
    return next(r.status_extended for r in res.results if r.name == name)


def test_parts_present_in_real_image_are_detected(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real())
    assert status(res, "disc_a") == PRESENT and status(res, "disc_b") == PRESENT
    assert status(res, "hidden") == NOT_VISIBLE


def test_completely_missing_part_is_absent(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(include=(2,)))
    assert status(res, "disc_a") == PRESENT
    assert status(res, "disc_b") == ABSENT


def test_all_parts_missing(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(include=()))
    assert status(res, "disc_a") == ABSENT and status(res, "disc_b") == ABSENT


def test_translated_part_is_found_with_displacement(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(shift=(7, 4)))
    r = next(x for x in res.results if x.name == "disc_a")
    assert r.status_extended == PRESENT
    assert 4 <= r.displacement_px <= 12               # sqrt(7^2+4^2) ~ 8.1


def test_lighting_change_and_noise_do_not_break_detection(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(brightness=0.6, noise=5.0))
    assert status(res, "disc_a") == PRESENT and status(res, "disc_b") == PRESENT


def test_detection_is_deterministic(mapping, cfg, cad_image):
    a = run(mapping, cfg, cad_image, make_real(include=(2,)))
    b = run(mapping, cfg, cad_image, make_real(include=(2,)))
    assert [(r.status_extended, r.match_score, r.p_value) for r in a.results] == \
           [(r.status_extended, r.match_score, r.p_value) for r in b.results]


def test_empty_mask_does_not_crash(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(), labels=np.zeros((700, 900), np.uint8))
    assert all(r.status_extended == NOT_VISIBLE for r in res.results)
    assert res.summary["assessable_parts"] == 0 and res.summary["detection_rate_assessable"] is None


def test_real_image_of_other_size_is_resized(mapping, cfg, cad_image):
    import cv2
    small = cv2.resize(make_real(), (450, 350))
    res = run(mapping, cfg, cad_image, small)
    assert any("resized" in w for w in res.warnings)
    assert res.real_bgr.shape[:2] == cad_image.shape[:2]


def test_unknown_mask_value_is_warned(mapping, cfg, cad_image):
    labels = make_label_map()
    labels[5:30, 5:30] = 99
    res = run(mapping, cfg, cad_image, make_real(), labels=labels)
    assert any("99" in w for w in res.warnings)


def test_summary_counts_are_consistent(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(include=(2,)))
    s = res.summary
    assert s["present"] + s["absent"] + s["uncertain"] + s["not_visible"] == s["total_parts"] == 4
    assert s["binary_present"] + s["binary_absent"] == 4


def test_evidence_polygons_follow_the_detection(mapping, cfg, cad_image):
    res = run(mapping, cfg, cad_image, make_real(shift=(6, 0)))
    ev = next(r.evidence for r in res.results if r.name == "disc_a")
    centre_expected = ev.polygon_expected.mean(axis=0)
    centre_found = ev.polygon_detected.mean(axis=0)
    assert abs((centre_found - centre_expected)[0] - 6) <= 2


def test_alpha_is_clamped_to_null_resolution():
    """With 80 null samples p can never be < 1/81; a 0.01 level must still be attainable."""
    binary, ext, _ = decide(0.9, 1.0 / 81, 5.0, 0.2, 80, CFG)
    assert (binary, ext) == (PRESENT, PRESENT)
