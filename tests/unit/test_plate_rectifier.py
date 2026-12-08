# tests/unit/test_plate_rectifier.py
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpro.preprocessing.plate_rectifier import PlateRectifier


def _synthetic_plate(angle: float, w: int = 360, h: int = 120) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (255, 255, 255), -1)
    cv2.putText(img, "B 1545 CLL", (16, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 0, 0), 3, cv2.LINE_AA)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))


def test_deskew_makes_tilted_text_horizontal():
    out = PlateRectifier.deskew(_synthetic_plate(12.0))
    residual = PlateRectifier.estimate_skew_angle(out["image"])
    assert abs(residual) <= 2.5
    assert out["method"] in {"text_line", "min_area_rect"}


def test_deskew_is_noop_for_upright_plate():
    upright = _synthetic_plate(0.0)
    out = PlateRectifier.deskew(upright)
    assert out["method"] == "none"
    assert np.array_equal(out["image"], upright)


def test_estimate_skew_angle_is_clamped():
    angle = PlateRectifier.estimate_skew_angle(_synthetic_plate(40.0), max_angle=25.0)
    assert abs(angle) <= 25.0


def test_deskew_handles_tiny_image_without_crash():
    out = PlateRectifier.deskew(np.full((12, 20, 3), 255, np.uint8))
    assert out["image"].shape == (12, 20, 3)
    assert out["method"] == "none"
