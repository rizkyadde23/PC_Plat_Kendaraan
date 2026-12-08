# tests/unit/test_quality.py
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpro.core.quality import assess_result_quality

IMAGE_SHAPE = [427, 640, 3]
INSIDE_BBOX = [120.0, 100.0, 420.0, 260.0]
EDGE_BBOX = [0.5, 0.5, 640.0, 427.0]


def _ocr(text: str, valid: bool, status: str = "ok"):
    return {"status": status, "text_normalized": text, "plate_valid": valid}


def test_valid_ocr_inside_frame_is_valid():
    q = assess_result_quality(_ocr("B 1545 CLL", True), [{"bbox_xyxy": INSIDE_BBOX}], IMAGE_SHAPE)
    assert q["level"] == "valid"
    assert q["plate_may_be_clipped"] is False
    assert q["touching_sides"] == []


def test_invalid_ocr_with_edge_touching_bbox_is_clipped():
    q = assess_result_quality(_ocr("1545 CLL", False), [{"bbox_xyxy": EDGE_BBOX}], IMAGE_SHAPE)
    assert q["level"] == "clipped"
    assert q["plate_may_be_clipped"] is True
    assert {"left", "top", "right", "bottom"} <= set(q["touching_sides"])
    assert q["reasons"]


def test_valid_but_edge_touching_is_clipped_not_valid():
    # Real case: right side of plate cut by photo frame can still produce a format-valid but incomplete read.
    q = assess_result_quality(_ocr("B 1545 CL", True), [{"bbox_xyxy": EDGE_BBOX}], IMAGE_SHAPE)
    assert q["level"] == "clipped"
    assert q["plate_may_be_clipped"] is True


def test_invalid_ocr_inside_frame_is_uncertain():
    q = assess_result_quality(_ocr("1545 CLL", False), [{"bbox_xyxy": INSIDE_BBOX}], IMAGE_SHAPE)
    assert q["level"] == "uncertain"
    assert q["plate_may_be_clipped"] is False


def test_empty_result_is_failed():
    q = assess_result_quality(None, [], IMAGE_SHAPE)
    assert q["level"] == "failed"
    assert q["reasons"]


def test_no_detection_status_is_failed():
    q = assess_result_quality({"status": "no_detection", "text_normalized": "", "plate_valid": False}, [], IMAGE_SHAPE)
    assert q["level"] == "failed"
