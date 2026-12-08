"""Result quality assessment for ALPRO pipeline outputs.

Separates "valid plate text" from "uncertain" and "likely clipped" cases so the
UI and pipeline do not present guessed/incomplete reads as confident results.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


FAILED_STATUSES = {
    "no_detection",
    "load_error",
    "detect_error",
    "crop_failed",
    "preprocess_error",
    "ocr_error",
    "invalid_image",
}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _touching_sides(detections: Sequence[Dict[str, Any]], image_shape: Optional[Sequence[int]], tol: float) -> List[str]:
    if not detections or not image_shape or len(image_shape) < 2:
        return []
    h = int(image_shape[0])
    w = int(image_shape[1])
    sides: set[str] = set()
    for det in detections:
        bbox = det.get("bbox_xyxy") if isinstance(det, dict) else None
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [_as_float(v, -9999.0) for v in bbox]
        if x1 <= tol:
            sides.add("left")
        if y1 <= tol:
            sides.add("top")
        if x2 >= (w - tol):
            sides.add("right")
        if y2 >= (h - tol):
            sides.add("bottom")
    order = ["left", "top", "right", "bottom"]
    return [s for s in order if s in sides]


def assess_result_quality(
    ocr: Optional[Dict[str, Any]],
    detections: Sequence[Dict[str, Any]],
    image_shape: Optional[Sequence[int]],
    *,
    edge_tolerance_px: float = 2.0,
) -> Dict[str, Any]:
    """Assess OCR/pipeline result quality.

    Returns keys: level, reasons, plate_may_be_clipped, touching_sides.
    """
    ocr = ocr if isinstance(ocr, dict) else None
    status = str((ocr or {}).get("status", "failed") or "failed")
    text = str((ocr or {}).get("text_normalized", "") or "").strip()
    plate_valid = bool((ocr or {}).get("plate_valid", False))

    if ocr is None or status in FAILED_STATUSES:
        return {
            "level": "failed",
            "reasons": ["Pipeline tidak menghasilkan teks plat."],
            "plate_may_be_clipped": False,
            "touching_sides": [],
        }

    touching_sides = _touching_sides(detections or [], image_shape, float(edge_tolerance_px))

    # Clipped takes precedence: a format-valid string can still be missing edge chars.
    if touching_sides and (text or status in {"ok", "empty_ocr"}):
        return {
            "level": "clipped",
            "reasons": ["Plat menyentuh tepi gambar; sebagian karakter mungkin terpotong."],
            "plate_may_be_clipped": True,
            "touching_sides": touching_sides,
        }

    if plate_valid and text:
        return {
            "level": "valid",
            "reasons": [],
            "plate_may_be_clipped": False,
            "touching_sides": [],
        }

    if text:
        return {
            "level": "uncertain",
            "reasons": ["Format plat belum tervalidasi; perlu cek manual."],
            "plate_may_be_clipped": False,
            "touching_sides": [],
        }

    return {
        "level": "failed",
        "reasons": ["Pipeline tidak menghasilkan teks plat."],
        "plate_may_be_clipped": False,
        "touching_sides": [],
    }
