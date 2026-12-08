import cv2
import numpy as np

from src import mask_processor as mp
from tests.conftest import make_label_map


def regions_by_value(labels, mapping, min_comp=60, min_vis=500, min_thick=6):
    return {r.value: r for r in mp.extract_part_regions(labels, mapping, min_comp, min_vis, min_thick)}


def test_each_part_is_extracted_from_the_mask(mapping):
    regions = regions_by_value(make_label_map(), mapping)
    assert regions[1].assessable and regions[2].assessable and regions[3].assessable
    # disc_a area ~ pi r^2
    assert abs(regions[2].largest_area - np.pi * 55 ** 2) < 0.03 * np.pi * 55 ** 2


def test_part_missing_from_mask_is_not_assessable(mapping):
    regions = regions_by_value(make_label_map(), mapping)
    assert not regions[4].assessable and "not present" in regions[4].reason


def test_empty_mask_makes_every_part_not_assessable(mapping):
    regions = regions_by_value(np.zeros((50, 50), np.uint8), mapping)
    assert not any(r.assessable for r in regions.values())


def test_rendering_slivers_are_dropped(mapping):
    labels = make_label_map()
    labels[10:12, 10:300] = 4                       # 2-pixel-high sliver of part 4
    region = regions_by_value(labels, mapping)[4]
    assert not region.assessable and region.instances == [] and region.n_fragments >= 1


def test_small_but_solid_region_is_not_assessable(mapping):
    labels = make_label_map()
    cv2.circle(labels, (60, 60), 12, 4, -1)         # ~450 px: above sliver limit, below visible limit
    region = regions_by_value(labels, mapping)[4]
    assert len(region.instances) == 1 and not region.assessable


def test_multiple_disconnected_regions_become_separate_instances(mapping):
    labels = make_label_map()
    cv2.circle(labels, (100, 60), 20, 4, -1)
    cv2.circle(labels, (800, 650), 25, 4, -1)
    region = regions_by_value(labels, mapping)[4]
    assert len(region.instances) == 2
    assert region.instances[0].area >= region.instances[1].area
    assert region.assessable                         # the larger one reaches the visible-area limit


def test_unknown_pixel_values_are_reported(mapping):
    labels = make_label_map()
    labels[5:40, 5:40] = 99
    assert mp.unknown_label_values(labels, mapping) == [99]


def test_filled_footprint_fills_washer_hole():
    ring = np.zeros((60, 60), np.uint8)
    cv2.circle(ring, (30, 30), 25, 1, -1)
    cv2.circle(ring, (30, 30), 10, 0, -1)           # bolt head hides the centre
    filled = mp.filled_footprint(ring)
    assert filled[30, 30] == 1 and filled.sum() > ring.sum()


def test_instance_bbox_and_mask_agree(mapping):
    region = regions_by_value(make_label_map(), mapping)[2]
    inst = region.instances[0]
    x, y, w, h = inst.bbox
    assert inst.mask.shape == (h, w) and abs(inst.centroid[0] - 300) < 2 and abs(inst.centroid[1] - 300) < 2


def test_part_colors_are_distinct():
    colors = mp.part_colors(list(range(1, 15)))
    assert len(set(colors.values())) == 14
