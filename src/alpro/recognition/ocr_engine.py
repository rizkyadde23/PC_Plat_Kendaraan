"""EasyOCR-based OCR engine wrapper for ALPRO.

Menyimpan kandidat mentah OCR agar dapat ditelusuri.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    import easyocr
except Exception as e:  # pragma: no cover
    easyocr = None  # type: ignore
    _EASYOCR_IMPORT_ERROR = e
else:
    _EASYOCR_IMPORT_ERROR = None


ImageInput = np.ndarray


def _ensure_easyocr() -> None:
    if easyocr is None:
        raise ImportError(
            "EasyOCR tidak tersedia. Pastikan dependensi terpasang."
        ) from _EASYOCR_IMPORT_ERROR


class OCREngine:
    """Wrapper OCR engine dengan status terstruktur."""

    def __init__(
        self,
        lang: Optional[Sequence[str]] = None,
        gpu: bool = False,
        detail: int = 1,
        paragraph: bool = False,
        decoder: Optional[str] = None,
        beamWidth: int = 5,
        batch_size: int = 1,
        min_confidence: float = 0.0,
        allowlist: Optional[str] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -",
        min_candidate_height_ratio: float = 0.18,
        min_candidate_area_ratio: float = 0.01,
    ) -> None:
        _ensure_easyocr()
        self.lang = list(lang or ["en"])
        self.gpu = bool(gpu)
        self.detail = int(detail)
        self.paragraph = bool(paragraph)
        self.decoder = decoder
        self.beamWidth = int(beamWidth)
        self.batch_size = int(batch_size)
        self.min_confidence = float(min_confidence)
        self.allowlist = allowlist
        self.min_candidate_height_ratio = float(min_candidate_height_ratio)
        self.min_candidate_area_ratio = float(min_candidate_area_ratio)
        self._reader = easyocr.Reader(self.lang, gpu=self.gpu)

    def read(self, image: ImageInput) -> Dict[str, Any]:
        """Jalankan OCR pada image crop.

        Returns dict terstruktur:
        - status: ok | empty_ocr | invalid_image | ocr_error
        - text_raw: gabungan kandidat (diurutkan seperti output EasyOCR)
        - confidence: rata-rata confidence kandidat (0 jika kosong)
        - candidates: daftar kandidat mentah
        """
        if not isinstance(image, np.ndarray) or image.size == 0:
            return {
                "status": "invalid_image",
                "text_raw": "",
                "confidence": 0.0,
                "candidates": [],
                "error": "image kosong/tidak valid",
            }

        try:
            # EasyOCR supports grayscale or BGR/BGRA; pass as-is.
            read_kwargs: Dict[str, Any] = {
                "detail": self.detail,
                "paragraph": self.paragraph,
                "batch_size": self.batch_size,
            }
            if self.allowlist:
                read_kwargs["allowlist"] = self.allowlist
            if self.decoder is not None:
                read_kwargs["decoder"] = self.decoder
                read_kwargs["beamWidth"] = self.beamWidth
            raw_results = self._reader.readtext(image, **read_kwargs)
        except Exception as e:
            return {
                "status": "ocr_error",
                "text_raw": "",
                "confidence": 0.0,
                "candidates": [],
                "error": str(e),
            }

        candidates = self._normalize_candidates(raw_results)
        filtered = [c for c in candidates if float(c.get("confidence", 0.0)) >= self.min_confidence]
        filtered = self._filter_candidates(filtered, image_shape=image.shape)

        if not filtered:
            return {
                "status": "empty_ocr",
                "text_raw": "",
                "confidence": 0.0,
                "candidates": candidates,
                "filtered_candidates": filtered,
            }

        # Keep raw candidate texts available, but choose a compact merged text from filtered candidates.
        text_raw = " ".join(str(c.get("text", "")).strip() for c in filtered if str(c.get("text", "")).strip()).strip()
        confs = [float(c.get("confidence", 0.0)) for c in filtered]
        avg_conf = float(sum(confs) / len(confs)) if confs else 0.0
        return {
            "status": "ok" if text_raw else "empty_ocr",
            "text_raw": text_raw,
            "confidence": avg_conf,
            "candidates": candidates,
            "filtered_candidates": filtered,
        }

    def _filter_candidates(self, candidates: List[Dict[str, Any]], image_shape: Sequence[int]) -> List[Dict[str, Any]]:
        """Filter obvious noise (tiny text, edge junk) and sort by reading order."""
        if not candidates:
            return []
        h = int(image_shape[0]) if len(image_shape) > 0 else 0
        w = int(image_shape[1]) if len(image_shape) > 1 else 0
        img_area = max(1, h * w)
        kept: List[Dict[str, Any]] = []
        for c in candidates:
            text = str(c.get("text", "")).strip()
            if not text:
                continue
            bbox = c.get("bbox")
            meta = self._bbox_meta(bbox)
            if meta is None:
                # keep text-only candidates; normalizer/validator will decide later
                cc = dict(c)
                cc["_meta"] = {"no_bbox": True}
                kept.append(cc)
                continue
            bh = meta["height"]
            bw = meta["width"]
            area = meta["area"]
            # Remove tiny/edge artifacts that often come from stickers/expiration marks.
            if h > 0 and bh < max(8, self.min_candidate_height_ratio * h):
                continue
            if area < self.min_candidate_area_ratio * img_area:
                continue
            # Ignore very thin vertical strips/noise
            if bw < max(8, 0.06 * w):
                continue
            cc = dict(c)
            cc["_meta"] = meta
            kept.append(cc)

        if not kept:
            # Fallback: don't over-filter if everything was removed
            kept = [dict(c) for c in candidates if str(c.get("text", "")).strip()]

        # Sort by reading line (clustered by Y) then left-to-right.
        # Important: do NOT sort by exact cy first; small OCR bbox jitter can swap order.
        kept = self._sort_by_lines(kept)
        return kept

    @staticmethod
    def _sort_by_lines(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        # If bbox metadata missing, keep stable order by confidence/text length fallback.
        if not any(isinstance(c.get("_meta"), dict) and "cy" in c.get("_meta", {}) for c in candidates):
            return candidates

        items = list(candidates)

        def _line_tol(a: Dict[str, Any], b: Dict[str, Any]) -> float:
            ha = float((a.get("_meta") or {}).get("height", 0.0) or 0.0)
            hb = float((b.get("_meta") or {}).get("height", 0.0) or 0.0)
            base = min(ha, hb) if ha > 0 and hb > 0 else max(ha, hb)
            return max(10.0, base * 0.45)

        # Group by Y center proximity (tight enough to separate plate line from expiry sticker line).
        lines: List[Dict[str, Any]] = []
        for c in sorted(items, key=lambda x: float((x.get("_meta") or {}).get("cy", 1e9))):
            meta = c.get("_meta") or {}
            cy = float(meta.get("cy", 1e9))
            placed = False
            for line in lines:
                rep = line["items"][0]
                if abs(cy - float(line["cy"])) <= _line_tol(c, rep):
                    line["items"].append(c)
                    # running average center
                    line["cy"] = (line["cy"] * (len(line["items"]) - 1) + cy) / len(line["items"])
                    placed = True
                    break
            if not placed:
                lines.append({"cy": cy, "items": [c]})

        # Sort lines top-to-bottom, items left-to-right.
        lines.sort(key=lambda ln: ln["cy"])
        ordered: List[Dict[str, Any]] = []
        for ln in lines:
            ln_items = ln["items"]
            ln_items.sort(key=lambda c: (float((c.get("_meta") or {}).get("x1", 1e9)), float((c.get("_meta") or {}).get("cy", 1e9)), -float(c.get("confidence", 0.0))))
            ordered.extend(ln_items)
        return ordered

    @staticmethod
    def _bbox_meta(bbox: Any) -> Optional[Dict[str, float]]:
        try:
            pts = np.array(bbox, dtype=float)
            if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] < 2:
                return None
            xs = pts[:, 0]
            ys = pts[:, 1]
            x1, x2 = float(xs.min()), float(xs.max())
            y1, y2 = float(ys.min()), float(ys.max())
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            return {
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "width": w, "height": h, "area": w * h,
                "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0,
            }
        except Exception:
            return None

    @staticmethod
    def _normalize_candidates(raw_results: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not isinstance(raw_results, list):
            return out
        for item in raw_results:
            # detail=1: [bbox, text, confidence]
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                bbox, text, conf = item[0], item[1], item[2]
                bbox_list = None
                try:
                    bbox_list = [[float(x), float(y)] for x, y in bbox]
                except Exception:
                    bbox_list = bbox
                try:
                    conf_f = float(conf)
                except Exception:
                    conf_f = 0.0
                out.append({
                    "bbox": bbox_list,
                    "text": "" if text is None else str(text),
                    "confidence": conf_f,
                })
            # detail=0 or paragraph-like simple text
            elif isinstance(item, str):
                out.append({"bbox": None, "text": item, "confidence": 0.0})
            elif isinstance(item, dict):
                out.append({
                    "bbox": item.get("bbox"),
                    "text": "" if item.get("text") is None else str(item.get("text")),
                    "confidence": float(item.get("confidence", 0.0) or 0.0),
                })
        return out
