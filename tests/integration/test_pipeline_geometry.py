# tests/integration/test_pipeline_geometry.py
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpro.core.pipeline import PlateRecognitionPipeline


class FakeDetector:
    def predict(self, image, **kwargs):
        h, w = image.shape[:2]
        return [{"source": None, "image_shape": [h, w, 3], "detections": [
            {"bbox_xyxy": [10, 10, 200, 80], "confidence": 0.9, "class_id": 0, "class_name": "License-Plate"}
        ]}]

    @staticmethod
    def annotate(image, detections):
        return image.copy()


def _ocr_payload(text: str, conf: float):
    return {
        "status": "ok",
        "text_raw": text,
        "confidence": conf,
        "candidates": [{"text": text, "confidence": conf, "bbox": None}],
        "filtered_candidates": [{"text": text, "confidence": conf, "bbox": None}],
    }


class ProgressiveOCR:
    """Attempt pertama kehilangan prefix B; attempt berikutnya benar."""

    def __init__(self):
        self.calls = 0

    def read(self, image):
        self.calls += 1
        if self.calls == 1:
            return _ocr_payload("1545 CLL", 0.60)
        return _ocr_payload("B 1545 CLL", 0.55)


class AlwaysWrongOCR:
    def __init__(self):
        self.calls = 0

    def read(self, image):
        self.calls += 1
        return _ocr_payload("1545 CLL", 0.60)


def _config():
    return {
        "detector": {"weights": "dummy.pt", "device": "cpu", "conf": 0.25, "iou": 0.45, "imgsz": 640, "max_det": 10},
        "crop": {"strategy": "top_confidence", "padding_ratio": 0.03, "min_size": 1},
        "preprocessing": {"config_path": "configs/preprocessing.yaml", "default_variant": "original_crop"},
        "ocr": {"config_path": "configs/ocr.yaml"},
        "ocr_fallback": {
            "enabled": True,
            "max_attempts": 4,
            "early_stop_on_valid": True,
            "upscale": 2.0,
            "border_px": 8,
            "sweep_angles": [-12, 12],
            "auto_deskew": True,
        },
        "pipeline": {"device": "cpu"},
    }


def test_pipeline_retries_geometry_and_picks_valid_result(monkeypatch):
    import alpro.core.pipeline as pmod

    fake = ProgressiveOCR()
    monkeypatch.setattr(pmod, "PlateDetector", lambda *a, **k: FakeDetector())
    monkeypatch.setattr(pmod, "OCREngine", lambda *a, **k: fake)

    pipe = PlateRecognitionPipeline(config=_config(), config_path="configs/pipeline.yaml")
    img = np.full((140, 300, 3), 255, dtype=np.uint8)
    result = pipe.process_image(img, variant="original_crop", return_images=False)

    assert result.status == "ok"
    assert result.ocr["text_normalized"] == "B 1545 CLL"
    assert result.ocr["plate_valid"] is True
    assert len(result.ocr["attempts"]) >= 2
    assert result.ocr["attempts"][0]["plate_valid"] is False


def test_pipeline_respects_max_attempts(monkeypatch):
    import alpro.core.pipeline as pmod

    fake = AlwaysWrongOCR()
    monkeypatch.setattr(pmod, "PlateDetector", lambda *a, **k: FakeDetector())
    monkeypatch.setattr(pmod, "OCREngine", lambda *a, **k: fake)

    pipe = PlateRecognitionPipeline(config=_config(), config_path="configs/pipeline.yaml")
    img = np.full((140, 300, 3), 255, dtype=np.uint8)
    result = pipe.process_image(img, variant="original_crop", return_images=False)

    assert len(result.ocr["attempts"]) <= 4
    assert fake.calls <= 4
