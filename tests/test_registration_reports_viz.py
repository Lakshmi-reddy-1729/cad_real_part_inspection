import json

import cv2
import numpy as np
import pandas as pd

from src import image_registration as reg
from src import pipeline, report_generator, result_visualization as viz
from src.image_preprocessing import normalize_contrast, resize_to, to_gray
from tests.conftest import make_label_map, make_real


def test_preprocessing_resize_and_contrast():
    img = np.full((100, 200, 3), 60, np.uint8)
    assert resize_to(img, (50, 25)).shape[:2] == (25, 50)
    g = to_gray(img)
    assert g.ndim == 2 and normalize_contrast(g).shape == g.shape


def test_registration_recovers_a_translation(cfg):
    real = make_real()
    shifted = cv2.warpAffine(real, np.float32([[1, 0, 6], [0, 1, 4]]), (real.shape[1], real.shape[0]))
    obj = (make_label_map() > 0).astype(np.uint8)
    cad_g = normalize_contrast(to_gray(real))
    real_g = normalize_contrast(to_gray(shifted))
    result = reg.register_cad_to_real(cad_g, real_g, obj, cfg)
    assert result.score > result.identity_score
    assert abs(result.matrix[0, 2] - 6) < 2.5 and abs(result.matrix[1, 2] - 4) < 2.5


def test_registration_keeps_identity_when_already_aligned(cfg):
    real = make_real()
    obj = (make_label_map() > 0).astype(np.uint8)
    g = normalize_contrast(to_gray(real))
    result = reg.register_cad_to_real(g, g.copy(), obj, cfg)
    assert result.method == "identity"


def test_sift_candidate_is_rejected_when_appearance_differs(cfg):
    obj = (make_label_map() > 0).astype(np.uint8)
    cad_g = np.full((700, 900), 20, np.uint8)
    result = reg.register_cad_to_real(cad_g, normalize_contrast(to_gray(make_real())), obj, cfg)
    sift = next(c for c in result.candidates if c.name == "sift_homography")
    assert not sift.accepted and "rejected" in sift.note


def _result(mapping, cfg, cad_image, include=(2,)):
    return pipeline.run_inspection(cad_image, make_label_map(), mapping, make_real(include=include), cfg)


def test_csv_and_json_export_round_trip(mapping, cfg, cad_image, tmp_path):
    res = _result(mapping, cfg, cad_image)
    paths = report_generator.save_reports(res, tmp_path, "case", "real.png", "cad.png")
    df = pd.read_csv(paths["csv"])
    assert list(df.columns) == report_generator.COLUMNS and len(df) == 4
    assert set(df["status_binary"]) <= {"PRESENT", "ABSENT"}
    doc = json.loads(paths["json"].read_text())
    assert len(doc["parts"]) == 4 and doc["metadata"]["summary"]["total_parts"] == 4
    assert "No ground-truth" in doc["metadata"]["notes"]
    assert doc["metadata"]["registration"]["candidates"]


def test_export_marks_hidden_parts(mapping, cfg, cad_image):
    df = report_generator.results_dataframe(_result(mapping, cfg, cad_image))
    hidden = df[df["part_name"] == "hidden"].iloc[0]
    assert hidden["status_extended"] == "NOT_VISIBLE" and not hidden["assessable"]
    assert pd.isna(hidden["match_score"])


def test_visualisations_render(mapping, cfg, cad_image):
    res = _result(mapping, cfg, cad_image)
    cad_img, colors = viz.render_cad_highlight(res)
    real_img = viz.render_real_detection(res)
    assert cad_img.dtype == np.uint8 and real_img.dtype == np.uint8 and len(colors) >= 2
    for fig in (viz.fig_originals(res), viz.fig_cad_highlight(res), viz.fig_real_detection(res),
                viz.fig_comparison(res), viz.fig_summary(res)):
        assert len(viz.figure_to_png_bytes(fig, 40)) > 1000
        viz.plt.close(fig)


def test_absent_part_is_drawn_red_and_present_green(mapping, cfg, cad_image):
    """Present parts get a green-tinted footprint, absent ones a red dashed outline."""
    res = _result(mapping, cfg, cad_image, include=(2,))          # disc_b (3) is missing
    img = viz.render_real_detection(res).astype(int)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    greenish = ((g - r > 20) & (g - b > 20)).sum()
    reddish = ((r - g > 80) & (r - b > 80)).sum()
    assert greenish > 1000          # filled green footprint of the detected disc
    assert reddish > 50             # red dashed outline of the missing disc
    absent_poly = next(x for x in res.results if x.name == "disc_b").evidence.polygon_expected
    cx, cy = absent_poly.mean(axis=0)
    x0, y0, _, _ = viz.object_crop(res.label_map)
    # the green tint must not be inside the missing disc
    inside = img[int(cy - y0) - 10:int(cy - y0) + 10, int(cx - x0) - 10:int(cx - x0) + 10]
    assert ((inside[..., 1] - inside[..., 2] > 20)).mean() < 0.2
