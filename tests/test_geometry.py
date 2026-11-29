import math

import pytest

from camtrap.geometry import (GeometryError, crop_box, iou_xywh, round_trip_error, validate_xywh,
                              xywh_norm_to_xyxy_px, xyxy_px_to_xywh_norm)


def test_round_trip_within_one_pixel():
    for b in ([0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 1.0, 1.0], [0.333, 0.777, 0.111, 0.2]):
        assert round_trip_error(b, 320, 240) <= 1.0


@pytest.mark.parametrize("bad", [[0.9, 0.1, 0.3, 0.2], [-0.1, 0, 0.2, 0.2], [0.2, 0.2, 0, 0.1],
                                 [64, 40, 80, 60], [math.nan, 0, 0.1, 0.1], [0.1, 0.1, 0.1]])
def test_invalid_boxes_rejected(bad):
    with pytest.raises(GeometryError):
        validate_xywh(bad)


def test_swapped_corners_rejected():
    with pytest.raises(GeometryError):
        xyxy_px_to_xywh_norm([100, 50, 40, 90], 320, 240)


def test_conversion_values():
    assert xywh_norm_to_xyxy_px([0.25, 0.5, 0.5, 0.25], 320, 240) == [80, 120, 240, 180]


def test_iou():
    assert iou_xywh([0, 0, .5, .5], [0, 0, .5, .5]) == pytest.approx(1.0)
    assert iou_xywh([0, 0, .2, .2], [.5, .5, .2, .2]) == 0.0
    assert iou_xywh([0, 0, .4, .4], [.2, 0, .4, .4]) == pytest.approx(1 / 3)


def test_crop_clamped_to_frame():
    x0, y0, x1, y1 = crop_box([0.0, 0.0, 0.5, 0.5], 320, 240, pad=0.5)
    assert x0 == 0 and y0 == 0 and x1 <= 320 and y1 <= 240
