import numpy as np
import pytest

from edgedet.data import VOC_CLASSES, letterbox, preprocess, voc_to_coco_ids
from edgedet.evaluate import COCO_NAMES
from edgedet.postprocess import batched_nms, nms, postprocess


def test_voc_to_coco_mapping():
    ids = voc_to_coco_ids(COCO_NAMES)
    assert len(ids) == 20 and len(set(ids)) == 20
    named = {v: COCO_NAMES[i] for v, i in zip(VOC_CLASSES, ids)}
    assert named["person"] == "person"
    assert named["tvmonitor"] == "tv"
    assert named["sofa"] == "couch"
    assert named["motorbike"] == "motorcycle"


@pytest.mark.parametrize("h,w", [(375, 500), (500, 333), (640, 640), (100, 900)])
def test_letterbox_shape_and_padding(h, w):
    img = np.full((h, w, 3), 200, np.uint8)
    out, meta = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    left, top = meta.pad
    nh, nw = round(h * meta.scale), round(w * meta.scale)
    # content is where we say it is
    assert (out[top:top + nh, left:left + nw] == 200).all()


def test_preprocess_layout():
    img = np.zeros((100, 200, 3), np.uint8)
    img[..., 2] = 255  # red in BGR
    x, _ = preprocess(img, 320)
    assert x.shape == (1, 3, 320, 320) and x.dtype == np.float32
    # channel 0 is R after the BGR -> RGB flip
    assert x[0, 0, 160, 160] == pytest.approx(1.0)
    assert x[0, 2, 160, 160] == pytest.approx(0.0)


def test_nms_removes_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], np.float32)
    scores = np.array([0.9, 0.8, 0.7])
    assert list(nms(boxes, scores, 0.5)) == [0, 2]


def test_batched_nms_keeps_other_classes():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], np.float32)
    scores = np.array([0.9, 0.8])
    assert sorted(batched_nms(boxes, scores, np.array([0, 1]), 0.5)) == [0, 1]
    assert list(batched_nms(boxes, scores, np.array([0, 0]), 0.5)) == [0]


def test_postprocess_maps_back_to_image():
    img = np.zeros((300, 600, 3), np.uint8)
    _, meta = letterbox(img, 640)
    # one box covering x 100..200, y 50..150 in the original image
    x1, y1, x2, y2 = (np.array([100, 50, 200, 150]) * meta.scale
                      + np.array([meta.pad[0], meta.pad[1]] * 2))
    raw = np.zeros((84, 3), np.float32)
    raw[:4, 0] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
    raw[4 + 16, 0] = 0.9  # class 16 = dog in COCO order
    b, s, c = postprocess(raw, meta, conf_thres=0.5)
    assert len(b) == 1 and c[0] == 16 and s[0] == pytest.approx(0.9)
    np.testing.assert_allclose(b[0], [100, 50, 200, 150], atol=0.5)
