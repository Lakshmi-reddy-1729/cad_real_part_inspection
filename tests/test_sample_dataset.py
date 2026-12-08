"""Regression tests on the supplied sample data (skipped when it is absent).

These pin the behaviour on the four supplied photos.  They are *regression*
checks against what the images visibly show - there are no ground-truth
labels, so they are not an accuracy measurement.
"""
from pathlib import Path

import pytest

from config import DetectionConfig
from src import data_loader as dl
from src import pipeline

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
pytestmark = pytest.mark.skipif(not (SAMPLE / "FG_00.png").exists(), reason="sample data not present")


@pytest.fixture(scope="module")
def inputs():
    return (dl.load_image_bgr(SAMPLE / "FG_00.png"), dl.load_label_map(SAMPLE / "Mask_00_00.bmp"),
            dl.load_part_mapping(SAMPLE / "0000.json"))


@pytest.fixture(scope="module")
def runs(inputs):
    cad, labels, mapping = inputs
    out = {}
    for name in ("BG_00", "BG_00_TestImage", "BG_00_TestImage2", "BG_00_TestImage3"):
        real = dl.load_image_bgr(SAMPLE / f"{name}.png")
        out[name] = pipeline.run_inspection(cad, labels, mapping, real, DetectionConfig())
    return out


def ext(res, part):
    return next(r.status_extended for r in res.results if r.name == part)


def test_mask_and_json_are_consistent(inputs):
    _, labels, mapping = inputs
    assert len(mapping.parts) == 32 and labels.shape == (3024, 4032)
    assert set(map(int, set(labels.ravel().tolist()))) - {0} <= {p.value for p in mapping.parts}


def test_only_visible_parts_are_assessable(runs):
    s = runs["BG_00"].summary
    assert s["total_parts"] == 32 and s["assessable_parts"] == 14 and s["not_visible"] == 18


def test_complete_reference_has_no_absent_parts(runs):
    assert runs["BG_00"].summary["absent"] == 0 and runs["BG_00"].summary["present"] >= 12


def test_erased_washer_and_bolt_are_absent(runs):
    res = runs["BG_00_TestImage"]
    assert ext(res, "large_washer_1") == "ABSENT"
    assert ext(res, "hex nut style 1 gradeab_iso-7_BRep_1.021") == "ABSENT"
    assert ext(res, "large_washer_2") == "PRESENT"          # untouched neighbour


def test_displaced_bolt_is_not_reported_absent(runs):
    res = runs["BG_00_TestImage2"]
    assert ext(res, "hex nut style 1 gradeab_iso-7_BRep_1.021") == "PRESENT"
    assert ext(res, "large_washer_1") != "ABSENT"


def test_scribbled_bolt_head_is_not_confidently_present(runs):
    res = runs["BG_00_TestImage3"]
    assert ext(res, "hex nut style 1 gradeab_iso-7_BRep_1.017") != "ABSENT"   # honest: uncertain
    assert ext(res, "large_washer_4") == "PRESENT"                           # its washer is still there
