"""End-to-end ALPRO pipeline (Milestone 8).

Orkestrasi: load/validate -> detect -> crop -> preprocess -> OCR -> normalize.
Tidak bergantung pada UI. Komponen berat di-load lazy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

from alpro.config.settings import deep_merge, load_pipeline_config, load_yaml, resolve_path
from alpro.core.quality import assess_result_quality
from alpro.core.result import PipelineResult
from alpro.detection.plate_detector import PlateDetector
from alpro.preprocessing import ImageLoader, PlateCropper, ImagePreprocessor, PlateRectifier
from alpro.recognition import OCREngine, TextNormalizer


ImageInput = Union[str, Path, np.ndarray]


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


class PlateRecognitionPipeline:
    """Pipeline inferensi end-to-end untuk ALPRO."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, config_path: Union[str, Path] = "configs/pipeline.yaml"):
        base = load_pipeline_config(config_path)
        self.config = deep_merge(base, config or {})
        self._detector: Optional[PlateDetector] = None
        self._ocr: Optional[OCREngine] = None
        self._preprocess_cfg: Optional[Dict[str, Any]] = None

    @property
    def preprocess_config(self) -> Dict[str, Any]:
        if self._preprocess_cfg is None:
            pre_cfg_path = self.config.get("preprocessing", {}).get("config_path", "configs/preprocessing.yaml")
            self._preprocess_cfg = load_yaml(pre_cfg_path)
        return self._preprocess_cfg

    def get_preprocessing_variants(self) -> List[str]:
        variants = self.preprocess_config.get("variants", [])
        names = []
        if isinstance(variants, list):
            for v in variants:
                if isinstance(v, dict) and v.get("name"):
                    names.append(str(v["name"]))
        return names or ["original_crop"]

    def get_variant_steps(self, variant_name: Optional[str]) -> List[Dict[str, Any]]:
        name = variant_name or self.config.get("preprocessing", {}).get("default_variant", "original_crop")
        variants = self.preprocess_config.get("variants", [])
        if isinstance(variants, list):
            for v in variants:
                if isinstance(v, dict) and str(v.get("name")) == str(name):
                    steps = v.get("steps", [])
                    return steps if isinstance(steps, list) else []
        # fallback original
        return []

    def _get_detector(self) -> PlateDetector:
        if self._detector is None:
            dcfg = self.config.get("detector", {})
            self._detector = PlateDetector(
                weights=dcfg.get("weights", "yolov8n.pt"),
                device=str(dcfg.get("device", self.config.get("pipeline", {}).get("device", "cpu"))),
                conf=float(dcfg.get("conf", 0.25)),
                iou=float(dcfg.get("iou", 0.45)),
                imgsz=int(dcfg.get("imgsz", 640)),
                max_det=int(dcfg.get("max_det", 10)),
            )
        return self._detector

    def _get_ocr(self) -> OCREngine:
        if self._ocr is None:
            ocr_cfg_path = self.config.get("ocr", {}).get("config_path", "configs/ocr.yaml")
            ocr_cfg = load_yaml(ocr_cfg_path)
            eng = ocr_cfg.get("engine", {}) if isinstance(ocr_cfg.get("engine"), dict) else {}
            self._ocr = OCREngine(
                lang=eng.get("lang", ["en"]),
                gpu=bool(eng.get("gpu", False)),
                detail=int(eng.get("detail", 1)),
                paragraph=bool(eng.get("paragraph", False)),
                decoder=eng.get("decoder"),
                beamWidth=int(eng.get("beamWidth", 5)),
                batch_size=int(eng.get("batch_size", 1)),
                min_confidence=float(eng.get("min_confidence", 0.0)),
                allowlist=eng.get("allowlist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -"),
                min_candidate_height_ratio=float(eng.get("min_candidate_height_ratio", 0.18)),
                min_candidate_area_ratio=float(eng.get("min_candidate_area_ratio", 0.01)),
            )
            self._normalizer_cfg = ocr_cfg.get("normalization", {}) if isinstance(ocr_cfg.get("normalization"), dict) else {}
        return self._ocr

    def _get_normalizer(self) -> TextNormalizer:
        # ensure OCR config loaded for normalizer config
        if not hasattr(self, "_normalizer_cfg"):
            ocr_cfg_path = self.config.get("ocr", {}).get("config_path", "configs/ocr.yaml")
            ocr_cfg = load_yaml(ocr_cfg_path)
            self._normalizer_cfg = ocr_cfg.get("normalization", {}) if isinstance(ocr_cfg.get("normalization"), dict) else {}
        return TextNormalizer(self._normalizer_cfg)

    def process_image(
        self,
        source: ImageInput,
        *,
        variant: Optional[str] = None,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        padding_ratio: Optional[float] = None,
        crop_strategy: Optional[str] = None,
        return_images: bool = True,
    ) -> PipelineResult:
        t0 = _now_ms()
        res = PipelineResult(status="started", source=str(source) if isinstance(source, (str, Path)) else None)
        timings: Dict[str, float] = {}

        # 1) load
        t = _now_ms()
        try:
            loaded = ImageLoader.load(source)
            image = loaded["image"]
            res.image_shape = loaded.get("shape")
            if loaded.get("path"):
                res.source = loaded.get("path")
        except Exception as e:
            res.status = "load_error"
            res.errors.append(f"load: {e}")
            res.timings_ms["total"] = _now_ms() - t0
            return res
        timings["load_ms"] = _now_ms() - t

        # 2) detect
        t = _now_ms()
        try:
            detector = self._get_detector()
            dcfg = self.config.get("detector", {})
            det_out = detector.predict(
                image,
                conf=float(dcfg.get("conf", 0.25) if conf is None else conf),
                iou=float(dcfg.get("iou", 0.45) if iou is None else iou),
                imgsz=int(dcfg.get("imgsz", 640) if imgsz is None else imgsz),
                device=str(dcfg.get("device", self.config.get("pipeline", {}).get("device", "cpu"))),
                verbose=False,
            )[0]
            detections = det_out.get("detections", [])
            res.detections = detections
            res.meta["annotated_available"] = True
            if return_images:
                res.meta["annotated_image"] = detector.annotate(image, detections)
        except Exception as e:
            res.status = "detect_error"
            res.errors.append(f"detect: {e}")
            res.timings_ms = timings
            res.timings_ms["total"] = _now_ms() - t0
            return res
        timings["detect_ms"] = _now_ms() - t

        # 3) crop
        t = _now_ms()
        ccfg = self.config.get("crop", {})
        crop_out = PlateCropper.crop_detections(
            image,
            detections,
            padding_ratio=float(ccfg.get("padding_ratio", 0.05) if padding_ratio is None else padding_ratio),
            strategy=str(ccfg.get("strategy", "top_confidence") if crop_strategy is None else crop_strategy),
            min_size=int(ccfg.get("min_size", 8)),
        )
        res.meta["crop_summary"] = {k: v for k, v in crop_out.items() if k != "crops"}
        crops = crop_out.get("crops", [])
        ok_crops = [c for c in crops if c.get("status") == "ok" and c.get("crop") is not None]
        if not ok_crops:
            res.status = str(crop_out.get("status", "no_detection"))
            if not detections:
                res.warnings.append("Tidak ada deteksi plat.")
            else:
                res.warnings.append("Deteksi ada tetapi crop gagal.")
            res.timings_ms = timings
            res.timings_ms["total"] = _now_ms() - t0
            return res

        chosen = ok_crops[0]
        res.selected_detection = chosen.get("detection")
        crop_payload = {k: v for k, v in chosen.items() if k != "crop"}
        if return_images:
            crop_payload["image"] = chosen["crop"]
        res.crop = crop_payload
        timings["crop_ms"] = _now_ms() - t

        # 4) preprocess
        t = _now_ms()
        try:
            variant_name = variant or self.config.get("preprocessing", {}).get("default_variant", "original_crop")
            steps = self.get_variant_steps(variant_name)
            pre = ImagePreprocessor({"pipeline": {"steps": steps}})
            pre_out = pre.process(chosen["crop"], return_intermediate=bool(return_images), output_mode="bgr")
            pre_payload = {
                "variant": variant_name,
                "steps": pre_out.get("steps", []),
            }
            if return_images:
                pre_payload["image"] = pre_out.get("image")
                pre_payload["intermediate"] = pre_out.get("intermediate", {})
            res.preprocessing = pre_payload
            pre_image = pre_out.get("image")
        except Exception as e:
            res.status = "preprocess_error"
            res.errors.append(f"preprocess: {e}")
            res.timings_ms = timings
            res.timings_ms["total"] = _now_ms() - t0
            return res
        timings["preprocess_ms"] = _now_ms() - t

        # 5) OCR + normalize (with safe multi-variant fallback when result is weak/invalid)
        t = _now_ms()
        try:
            ocr = self._get_ocr()
            normalizer = self._get_normalizer()
            fb = self.config.get("ocr_fallback", {}) or {}
            fb_enabled = bool(fb.get("enabled", True))
            max_attempts = int(fb.get("max_attempts", 8))
            if max_attempts < 1:
                max_attempts = 1
            early_stop = bool(fb.get("early_stop_on_valid", True))
            fb_upscale = float(fb.get("upscale", 2.0))
            fb_border = int(fb.get("border_px", 12))
            sweep_angles = fb.get("sweep_angles", [-12, -6, 6, 12]) or []
            auto_deskew = bool(fb.get("auto_deskew", True))

            def _prepare_ocr_image(img: np.ndarray, *, scale: float = 1.0, border: int = 0, rotate_deg: float = 0.0) -> np.ndarray:
                out = img
                if scale and scale != 1.0:
                    out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                if rotate_deg and abs(float(rotate_deg)) > 0.01:
                    out = PlateRectifier.rotate(out, float(rotate_deg))
                if border and border > 0:
                    # white border helps edge characters near crop boundary (e.g. leading 'B')
                    out = cv2.copyMakeBorder(out, border, border, border, border, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                return out

            def _run_ocr_for_image(var_name: str, image_for_ocr: np.ndarray, *, rotate_deg: float = 0.0, scale: float = 1.0, border: int = 0) -> Dict[str, Any]:
                ocr_local = ocr.read(image_for_ocr)
                filtered_candidates = ocr_local.get("filtered_candidates", []) or []
                raw_joined_filtered = " ".join(
                    str(c.get("text", "")).strip() for c in filtered_candidates if str(c.get("text", "")).strip()
                ).strip()
                raw_for_norm = raw_joined_filtered or str(ocr_local.get("text_raw", "") or "")
                norm_local = normalizer.normalize(raw_for_norm)
                ocr_status_local = str(ocr_local.get("status", "unknown"))
                final_text_local = norm_local.text_normalized
                if ocr_status_local == "ok" and not final_text_local:
                    ocr_status_local = "empty_ocr"
                selected_raw_local = (
                    (norm_local.applied_rules.get("candidate_selection") or {}).get("selected_from")
                    or (norm_local.applied_rules.get("candidate_selection") or {}).get("selected_candidate")
                    or raw_for_norm
                )
                payload = {
                    "status": ocr_status_local,
                    "text_raw": selected_raw_local,
                    "text_raw_joined_filtered": raw_joined_filtered,
                    "text_raw_engine": ocr_local.get("text_raw", ""),
                    "text_normalized": final_text_local,
                    "confidence": float(ocr_local.get("confidence", 0.0) or 0.0),
                    "candidates": ocr_local.get("candidates", []),
                    "filtered_candidates": filtered_candidates,
                    "normalization_rules": norm_local.applied_rules,
                    "plate_valid": bool((norm_local.applied_rules.get("plate_validation") or {}).get("is_valid", False)),
                    "error": ocr_local.get("error"),
                    "_variant": var_name,
                }
                # scoring: valid plate > has text > confidence
                score = (
                    1 if payload["plate_valid"] else 0,
                    1 if payload["status"] == "ok" and payload["text_normalized"] else 0,
                    1 if payload["text_normalized"] else 0,
                    float(payload["confidence"]),
                )
                attempt_meta = {
                    "variant": var_name,
                    "rotate_deg": float(rotate_deg),
                    "scale": float(scale),
                    "border": int(border),
                    "status": payload["status"],
                    "text_normalized": payload["text_normalized"],
                    "plate_valid": payload["plate_valid"],
                    "confidence": float(payload["confidence"]),
                    "score": list(score),
                }
                return {"payload": payload, "score": score, "attempt": attempt_meta}

            def _run_ocr_for_variant(var_name: str, steps_list: List[Dict[str, Any]], *, scale: float = 1.0, border: int = 0, rotate_deg: float = 0.0) -> Dict[str, Any]:
                pre_local = ImagePreprocessor({"pipeline": {"steps": steps_list}})
                pre_local_out = pre_local.process(chosen["crop"], return_intermediate=False, output_mode="bgr")
                image_for_ocr = _prepare_ocr_image(pre_local_out.get("image"), scale=scale, border=border, rotate_deg=rotate_deg)
                label = var_name
                if scale != 1.0 or border or rotate_deg:
                    label = f"{var_name}@scale={scale:g},border={border},rot={float(rotate_deg):g}"
                result_try = _run_ocr_for_image(label, image_for_ocr, rotate_deg=rotate_deg, scale=scale, border=border)
                result_try["payload"]["_base_variant"] = var_name
                return result_try

            primary_variant = variant_name
            primary_steps = steps
            primary = _run_ocr_for_variant(primary_variant, primary_steps)
            chosen_ocr = primary
            attempts: List[Dict[str, Any]] = [primary["attempt"]]

            def _is_valid(payload: Dict[str, Any]) -> bool:
                return bool(payload.get("plate_valid")) and str(payload.get("status")) == "ok"

            need_fallback = fb_enabled and (not _is_valid(primary["payload"]))
            if need_fallback:
                # (2) plain preprocessing variants
                variant_specs: List[Dict[str, Any]] = []
                for v in ["original_crop", "gray_clahe", "sharpen", "adaptive_threshold", "otsu_binary"]:
                    variant_specs.append({"variant": v, "scale": 1.0, "border": 0, "rotate_deg": 0.0, "mode": "plain"})

                # (3) auto deskew on upscale+border (primary crop base)
                if auto_deskew:
                    variant_specs.append({"variant": primary_variant, "scale": fb_upscale, "border": fb_border, "rotate_deg": 0.0, "mode": "deskew"})

                # (4) fixed angle sweep on upscale+border with primary variant
                for ang in sweep_angles:
                    try:
                        ang_f = float(ang)
                    except Exception:
                        continue
                    variant_specs.append({"variant": primary_variant, "scale": fb_upscale, "border": fb_border, "rotate_deg": ang_f, "mode": "rotate"})

                seen_specs = set()
                for spec in variant_specs:
                    if len(attempts) >= max_attempts:
                        break
                    key = (spec["mode"], spec["variant"], float(spec["scale"]), int(spec["border"]), round(float(spec["rotate_deg"]), 2))
                    if key in seen_specs:
                        continue
                    seen_specs.add(key)
                    try:
                        fv = str(spec["variant"])
                        fv_steps = self.get_variant_steps(fv)
                        if spec["mode"] == "deskew":
                            pre_local = ImagePreprocessor({"pipeline": {"steps": fv_steps}})
                            pre_local_out = pre_local.process(chosen["crop"], return_intermediate=False, output_mode="bgr")
                            deskewed = PlateRectifier.deskew(pre_local_out.get("image"))
                            deskew_img = deskewed.get("image")
                            deskew_angle = float(deskewed.get("angle", 0.0) or 0.0)
                            image_for_ocr = _prepare_ocr_image(deskew_img, scale=float(spec["scale"]), border=int(spec["border"]), rotate_deg=0.0)
                            label = f"{fv}@deskew,scale={float(spec['scale']):g},border={int(spec['border'])},rot={deskew_angle:g}"
                            cand = _run_ocr_for_image(label, image_for_ocr, rotate_deg=deskew_angle, scale=float(spec["scale"]), border=int(spec["border"]))
                            cand["payload"]["_base_variant"] = fv
                        else:
                            cand = _run_ocr_for_variant(
                                fv,
                                fv_steps,
                                scale=float(spec["scale"]),
                                border=int(spec["border"]),
                                rotate_deg=float(spec["rotate_deg"]),
                            )
                        attempts.append(cand["attempt"])
                        if cand["score"] > chosen_ocr["score"]:
                            chosen_ocr = cand
                        if early_stop and _is_valid(cand["payload"]):
                            break
                    except Exception:
                        continue

            ocr_payload = chosen_ocr["payload"]
            ocr_payload["attempts"] = attempts
            ocr_payload["selected_variant"] = ocr_payload.pop("_variant", primary_variant)
            res.ocr = ocr_payload
            # Keep preprocessing metadata aligned with selected OCR variant for traceability
            if res.preprocessing is None:
                res.preprocessing = {"variant": ocr_payload.get("_base_variant", ocr_payload["selected_variant"]), "steps": []}
            else:
                res.preprocessing["variant"] = ocr_payload.get("_base_variant", ocr_payload["selected_variant"])
            res.meta["ocr_selected_variant"] = ocr_payload["selected_variant"]
        except Exception as e:
            res.status = "ocr_error"
            res.errors.append(f"ocr: {e}")
            res.timings_ms = timings
            res.timings_ms["total"] = _now_ms() - t0
            return res
        timings["ocr_ms"] = _now_ms() - t

        res.status = "ok" if res.ocr.get("status") == "ok" else str(res.ocr.get("status", "ok"))
        if res.status == "empty_ocr":
            res.warnings.append("OCR tidak menghasilkan teks plat yang valid.")
        if res.status == "ok" and not res.ocr.get("plate_valid", False):
            res.warnings.append("Hasil OCR belum lolos validasi pola plat; perlu cek manual.")

        det_for_quality = [res.selected_detection] if isinstance(res.selected_detection, dict) else res.detections
        res.meta["quality"] = assess_result_quality(res.ocr, det_for_quality, res.image_shape)
        if res.meta["quality"].get("level") == "clipped":
            # Do not present clipped-frame reads as validated; edge chars may be missing/hallucinated.
            if isinstance(res.ocr, dict):
                res.ocr["plate_valid"] = False
            res.warnings.append("Plat menyentuh tepi gambar; sebagian karakter mungkin terpotong.")

        res.timings_ms = timings
        res.timings_ms["total"] = _now_ms() - t0
        res.meta["variant"] = variant_name
        return res

    def save_result(self, result: PipelineResult, out_dir: Union[str, Path]) -> Dict[str, str]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, str] = {}
        # save json without heavy arrays
        json_path = out / "result.json"
        json_path.write_text(json.dumps(result.to_dict(include_images=False), ensure_ascii=False, indent=2), encoding="utf-8")
        paths["result_json"] = str(json_path)

        def _save_img(name: str, img: Any) -> None:
            if isinstance(img, np.ndarray) and img.size > 0:
                p = out / name
                cv2.imwrite(str(p), img)
                paths[name] = str(p)

        ann = result.meta.get("annotated_image") if isinstance(result.meta, dict) else None
        _save_img("annotated.jpg", ann)
        if isinstance(result.crop, dict):
            _save_img("crop.jpg", result.crop.get("image"))
        if isinstance(result.preprocessing, dict):
            _save_img("preprocessed.jpg", result.preprocessing.get("image"))
            inter = result.preprocessing.get("intermediate")
            if isinstance(inter, dict):
                inter_dir = out / "intermediate"
                inter_dir.mkdir(parents=True, exist_ok=True)
                for k, v in inter.items():
                    if isinstance(v, np.ndarray):
                        p = inter_dir / f"{k}.jpg"
                        cv2.imwrite(str(p), v)
                        paths[f"intermediate/{k}.jpg"] = str(p)
        return paths
