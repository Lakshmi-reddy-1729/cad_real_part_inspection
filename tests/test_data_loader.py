import io
import json

import numpy as np
import pytest
from PIL import Image

from src import data_loader as dl


def _png_bytes(array, mode=None):
    buf = io.BytesIO()
    Image.fromarray(array, mode).save(buf, format="PNG")
    return buf.getvalue()


def test_missing_file_raises_dataset_error(tmp_path):
    with pytest.raises(dl.DatasetError, match="not found"):
        dl.load_image_bgr(tmp_path / "nope.png", "real image")


def test_corrupted_image_raises_dataset_error():
    with pytest.raises(dl.DatasetError, match="cannot decode"):
        dl.load_image_bgr(b"this is not an image", "CAD image")


def test_empty_file_raises_dataset_error():
    with pytest.raises(dl.DatasetError, match="empty"):
        dl.load_image_bgr(b"", "CAD image")


def test_rgba_is_composited_over_black():
    rgba = np.zeros((4, 4, 4), np.uint8)
    rgba[..., 0] = 200
    rgba[..., 3] = 0                                # fully transparent
    out = dl.load_image_bgr(_png_bytes(rgba), "x")
    assert out.shape == (4, 4, 3) and out.max() == 0


def test_rgb_mask_uses_channel_with_labels():
    rgb = np.zeros((6, 6, 3), np.uint8)
    rgb[2:4, 2:4, 0] = 7                            # stencil stored in the first channel only
    labels = dl.load_label_map(_png_bytes(rgb), "mask")
    assert labels.ndim == 2 and set(np.unique(labels)) == {0, 7}


def test_grayscale_mask_is_returned_unchanged():
    gray = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert np.array_equal(dl.load_label_map(_png_bytes(gray), "mask"), gray)


@pytest.mark.parametrize("document", [
    {"Mask.bmp": [{"NodeId": 0, "Name": "box", "StencilValue": 2}]},
    [{"Name": "box", "StencilValue": 2}],
    {"box": 2},
])
def test_mapping_layouts(document):
    mapping = dl.load_part_mapping(json.dumps(document).encode())
    assert [(p.name, p.value) for p in mapping.parts] == [("box", 2)]


def test_invalid_json_raises():
    with pytest.raises(dl.DatasetError, match="invalid JSON"):
        dl.load_part_mapping(b"{not json")


@pytest.mark.parametrize("document, message", [
    ({"M": [{"Name": "a", "StencilValue": "x"}]}, "non-integer"),
    ({"M": [{"Name": "a", "StencilValue": 0}]}, "invalid pixel value"),
    ({"M": [{"StencilValue": 3}]}, "without a part name"),
    ({"M": []}, "unrecognised|no parts"),
    ("text", "unrecognised"),
])
def test_invalid_mapping_content(document, message):
    with pytest.raises(dl.DatasetError, match=message):
        dl.load_part_mapping(json.dumps(document).encode())


def test_duplicate_pixel_value_warns():
    doc = {"M": [{"Name": "a", "StencilValue": 3}, {"Name": "b", "StencilValue": 3}]}
    mapping = dl.load_part_mapping(json.dumps(doc).encode())
    assert len(mapping.parts) == 2 and any("shared" in w for w in mapping.warnings)


def test_cad_and_mask_size_mismatch_is_fatal():
    with pytest.raises(dl.DatasetError, match="different sizes"):
        dl.validate_consistency(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 12), np.uint8),
                                np.zeros((10, 10, 3), np.uint8))


def test_real_image_with_other_size_only_warns():
    warnings = dl.validate_consistency(np.zeros((10, 20, 3), np.uint8), np.ones((10, 20), np.uint8),
                                       np.zeros((30, 30, 3), np.uint8))
    assert any("resized" in w for w in warnings) and any("aspect" in w for w in warnings)


def test_empty_mask_warns():
    warnings = dl.validate_consistency(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.uint8),
                                       np.zeros((8, 8, 3), np.uint8))
    assert any("no labelled pixels" in w for w in warnings)


def test_discover_dataset_reports_missing_files(tmp_path):
    (tmp_path / "FG_00.png").write_bytes(b"x")
    with pytest.raises(dl.DatasetError, match="missing required files"):
        dl.discover_dataset(tmp_path)


def test_discover_dataset_finds_all(tmp_path):
    for name in ("FG_00.png", "Mask_00_00.bmp", "0000.json", "BG_00.png", "BG_00_Test.png"):
        (tmp_path / name).write_bytes(b"x")
    found = dl.discover_dataset(tmp_path)
    assert found.cad.name == "FG_00.png" and found.mask.name == "Mask_00_00.bmp"
    assert [p.name for p in found.real_images] == ["BG_00.png", "BG_00_Test.png"]


def test_discover_nonexistent_folder():
    with pytest.raises(dl.DatasetError, match="not found"):
        dl.discover_dataset("/definitely/not/here")
