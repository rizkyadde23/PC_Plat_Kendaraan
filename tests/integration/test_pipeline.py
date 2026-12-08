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
            {"bbox_xyxy": [10, 10, 100, 50], "confidence": 0.9, "class_id": 0, "class_name": "License-Plate"}
        ]}]

    @staticmethod
    def annotate(image, detections):
        return image.copy()


class FakeOCR:
    def read(self, image):
        return {
            "status": "ok",
            "text_raw": "b 1234 xyz",
            "confidence": 0.88,
            "candidates": [{"text": "b 1234 xyz", "confidence": 0.88, "bbox": None}],
            "filtered_candidates": [{"text": "b 1234 xyz", "confidence": 0.88, "bbox": None}],
        }


class NoisyOCR:
    def read(self, image):
        # Simulates small/noisy texts around plate and a misread character in number segment.
        return {
            "status": "ok",
            "text_raw": "id b 1l34 xyz 07 25",
            "confidence": 0.55,
            "candidates": [
                {"text": "ID", "confidence": 0.95, "bbox": [[2, 2], [20, 2], [20, 10], [2, 10]]},
                {"text": "B 1L34 XYZ", "confidence": 0.82, "bbox": [[10, 20], [180, 20], [180, 60], [10, 60]]},
                {"text": "07.25", "confidence": 0.93, "bbox": [[150, 70], [190, 70], [190, 85], [150, 85]]},
            ],
            "filtered_candidates": [
                {"text": "ID", "confidence": 0.95, "bbox": [[2, 2], [20, 2], [20, 10], [2, 10]]},
                {"text": "B 1L34 XYZ", "confidence": 0.82, "bbox": [[10, 20], [180, 20], [180, 60], [10, 60]]},
                {"text": "07.25", "confidence": 0.93, "bbox": [[150, 70], [190, 70], [190, 85], [150, 85]]},
            ],
        }


def _base_config():
    return {
        "detector": {"weights": "dummy.pt", "device": "cpu", "conf": 0.25, "iou": 0.45, "imgsz": 640, "max_det": 10},
        "crop": {"strategy": "top_confidence", "padding_ratio": 0.05, "min_size": 1},
        "preprocessing": {"config_path": "configs/preprocessing.yaml", "default_variant": "original_crop"},
        "ocr": {"config_path": "configs/ocr.yaml"},
        "ocr_fallback": {"enabled": False},
        "output": {"save_by_default": False, "dir": "outputs/predictions/pipeline"},
        "pipeline": {"device": "cpu"},
    }


def test_pipeline_end_to_end_mocked(monkeypatch):
    # avoid loading real models
    import alpro.core.pipeline as pmod

    monkeypatch.setattr(pmod, "PlateDetector", lambda *args, **kwargs: FakeDetector())
    monkeypatch.setattr(pmod, "OCREngine", lambda *args, **kwargs: FakeOCR())

    pipe = PlateRecognitionPipeline(config=_base_config(), config_path="configs/pipeline.yaml")
    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    result = pipe.process_image(img, variant="original_crop", return_images=True)

    assert result.status == "ok"
    # engine raw is preserved; text_raw is the selected plate-focused candidate
    assert result.ocr["text_raw_engine"] == "b 1234 xyz"
    assert result.ocr["text_normalized"] == "B 1234 XYZ"
    assert result.ocr["plate_valid"] is True
    assert result.selected_detection is not None
    assert isinstance(result.crop.get("image"), np.ndarray)
    assert isinstance(result.preprocessing.get("image"), np.ndarray)


def test_pipeline_no_detection_mocked(monkeypatch):
    import alpro.core.pipeline as pmod

    class NoDet:
        def predict(self, image, **kwargs):
            h, w = image.shape[:2]
            return [{"source": None, "image_shape": [h, w, 3], "detections": []}]

        @staticmethod
        def annotate(image, detections):
            return image.copy()

    monkeypatch.setattr(pmod, "PlateDetector", lambda *args, **kwargs: NoDet())
    monkeypatch.setattr(pmod, "OCREngine", lambda *args, **kwargs: FakeOCR())

    pipe = PlateRecognitionPipeline(config=_base_config(), config_path="configs/pipeline.yaml")
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    result = pipe.process_image(img)
    assert result.status == "no_detection"
    assert result.ocr is None


def test_pipeline_selects_plate_candidate_and_normalizes_contextually(monkeypatch):
    import alpro.core.pipeline as pmod

    monkeypatch.setattr(pmod, "PlateDetector", lambda *args, **kwargs: FakeDetector())
    monkeypatch.setattr(pmod, "OCREngine", lambda *args, **kwargs: NoisyOCR())

    pipe = PlateRecognitionPipeline(config=_base_config(), config_path="configs/pipeline.yaml")
    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    result = pipe.process_image(img, variant="original_crop", return_images=False)

    assert result.status == "ok"
    assert result.ocr["text_normalized"] == "B 1434 XYZ"
    assert result.ocr["text_raw"] == "B 1L34 XYZ"
    # raw candidates are preserved for debugging
    assert len(result.ocr["candidates"]) >= 3


class EdgeDetector:
    """BBox menyentuh seluruh tepi gambar (kasus plat terpotong frame)."""

    def predict(self, image, **kwargs):
        h, w = image.shape[:2]
        return [{"source": None, "image_shape": [h, w, 3], "detections": [
            {"bbox_xyxy": [0.5, 4.0, float(w), float(h)], "confidence": 0.83, "class_id": 0, "class_name": "License-Plate"}
        ]}]

    @staticmethod
    def annotate(image, detections):
        return image.copy()


class PrefixMissingOCR:
    def read(self, image):
        return {
            "status": "ok",
            "text_raw": "1545 CLL",
            "confidence": 0.60,
            "candidates": [{"text": "1545 CLL", "confidence": 0.60, "bbox": None}],
            "filtered_candidates": [{"text": "1545 CLL", "confidence": 0.60, "bbox": None}],
        }


def test_pipeline_marks_clipped_plate_in_quality(monkeypatch):
    import alpro.core.pipeline as pmod

    monkeypatch.setattr(pmod, "PlateDetector", lambda *a, **k: EdgeDetector())
    monkeypatch.setattr(pmod, "OCREngine", lambda *a, **k: PrefixMissingOCR())

    pipe = PlateRecognitionPipeline(config=_base_config(), config_path="configs/pipeline.yaml")
    img = np.full((427, 640, 3), 255, dtype=np.uint8)
    result = pipe.process_image(img, variant="original_crop", return_images=False)

    quality = result.meta.get("quality") or {}
    assert quality.get("level") == "clipped"
    assert quality.get("plate_may_be_clipped") is True
    assert any("tepi" in w.lower() for w in result.warnings)
