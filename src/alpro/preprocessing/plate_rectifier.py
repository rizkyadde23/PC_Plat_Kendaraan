"""Plate geometry normalization (deskew) for ALPRO.

Pure OpenCV/NumPy module: estimates skew angle of a cropped plate image and
rotates it so text lines become horizontal. Used by the pipeline before OCR.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class PlateRectifier:
    """Deskew/rotate cropped plate images.

    All methods are static so the module is easy to reuse and test without
    constructing pipeline objects.
    """

    @staticmethod
    def rotate(image: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate image around center. Positive angle = counter-clockwise.

        Uses white border to avoid introducing dark edges that confuse OCR.
        """
        if image is None or image.size == 0:
            return image
        if abs(float(angle_deg)) < 1e-3:
            return image.copy()
        h, w = image.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle_deg), 1.0)
        return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @classmethod
    def estimate_skew_angle(cls, image: np.ndarray, max_angle: float = 25.0) -> float:
        """Estimate rotation angle (degrees) to make plate text horizontal.

        Returns 0.0 when uncertain. Result is clamped to +/-max_angle.
        """
        if image is None or image.size == 0:
            return 0.0
        h, w = image.shape[:2]
        if h < 15 or w < 30:
            return 0.0

        gray = cls._to_gray(image)
        # Slight blur stabilizes thresholding on noisy crops.
        blur = cv2.GaussianBlur(gray, (3, 3), 0)

        best: Optional[Tuple[float, int, str]] = None  # (angle, score, method)
        for inv in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
            _, bw = cv2.threshold(blur, 0, 255, inv + cv2.THRESH_OTSU)
            # connect glyphs a bit horizontally so a text line forms a band
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)

            contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            points: List[Tuple[float, float]] = []
            heights: List[float] = []
            boxes: List[Tuple[float, float, float, float]] = []  # x,y,w,h
            for cnt in contours:
                x, y, bw_, bh_ = cv2.boundingRect(cnt)
                area = float(bw_ * bh_)
                if area < 20:
                    continue
                # ignore huge border-like blobs
                if bw_ > 0.98 * w and bh_ > 0.98 * h:
                    continue
                heights.append(float(bh_))
                boxes.append((float(x), float(y), float(bw_), float(bh_)))
            if not heights:
                continue
            med_h = float(np.median(np.array(heights, dtype=np.float32)))
            if med_h <= 0:
                continue
            for (x, y, bw_, bh_) in boxes:
                # text-like blob: reasonable height and not a thin horizontal line across whole image
                if bh_ < 0.25 * med_h or bh_ > 2.2 * med_h:
                    continue
                if bw_ < 0.3 * bh_:
                    continue
                if bw_ > 0.98 * w and bh_ < 0.4 * h:
                    continue
                cx = x + bw_ / 2.0
                cy = y + bh_ / 2.0
                points.append((cx, cy))

            if len(points) >= 3:
                xs = np.array([p[0] for p in points], dtype=np.float32)
                ys = np.array([p[1] for p in points], dtype=np.float32)
                # Fit y = a*x + b; slope a -> angle
                slope, _intercept = np.polyfit(xs.astype(np.float64), ys.astype(np.float64), 1)
                angle = float(np.degrees(np.arctan(float(slope))))
                score = len(points)
                cand = (angle, score, "text_line")
                if best is None or score > best[1]:
                    best = cand
                continue

            # fallback: minAreaRect on largest contour in this polarity
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                if cv2.contourArea(cnt) >= max(80.0, 0.01 * w * h):
                    rect = cv2.minAreaRect(cnt)
                    (_cx, _cy), (rw, rh), rect_angle = rect
                    # normalize OpenCV minAreaRect angle to [-45, 45]
                    ang = float(rect_angle)
                    if rw < rh:
                        ang = ang + 90.0
                    while ang > 45.0:
                        ang -= 90.0
                    while ang < -45.0:
                        ang += 90.0
                    # minAreaRect angle is box orientation; for near-horizontal plate this is small
                    cand = (ang, 1, "min_area_rect")
                    if best is None or (best[2] != "text_line" and cand[1] >= best[1]):
                        best = cand

        if best is None:
            return 0.0
        angle = float(best[0])
        # clamp
        max_angle = abs(float(max_angle))
        if angle > max_angle:
            angle = max_angle
        if angle < -max_angle:
            angle = -max_angle
        # ignore tiny noise
        if abs(angle) < 0.5:
            return 0.0
        return angle

    @classmethod
    def deskew(cls, image: np.ndarray, max_angle: float = 25.0) -> Dict[str, Any]:
        """Deskew a plate crop.

        Returns dict: image, angle, method, residual_angle.
        Never makes the image more tilted than before (anti-regression guard).
        """
        if image is None or image.size == 0:
            return {"image": image, "angle": 0.0, "method": "none", "residual_angle": 0.0}

        angle = cls.estimate_skew_angle(image, max_angle=max_angle)

        # Build candidate angles. Slope sign can be ambiguous depending on coordinate
        # convention, so try both directions; also try a small sweep when estimate is tiny.
        candidates: List[float] = [0.0]
        if abs(angle) >= 0.5:
            candidates.extend([angle, -angle])
        # Small sweep helps when centroid-fit underestimates on short text.
        for a in (-12.0, -8.0, -4.0, 4.0, 8.0, 12.0):
            if abs(a) <= abs(float(max_angle)):
                candidates.append(a)

        # Deduplicate while preserving order
        uniq: List[float] = []
        for a in candidates:
            if not any(abs(a - b) < 0.51 for b in uniq):
                uniq.append(float(a))

        orig_residual = abs(cls.estimate_skew_angle(image, max_angle=max_angle))
        best_img = image.copy()
        best_angle = 0.0
        best_residual = orig_residual if orig_residual > 0 else 999.0
        # measure baseline as "how tilted" using also abs(angle) hint
        baseline = max(orig_residual, abs(angle))

        for a in uniq:
            if abs(a) < 0.5:
                rotated = image.copy()
            else:
                rotated = cls.rotate(image, a)
            residual = cls.estimate_skew_angle(rotated, max_angle=max_angle)
            score = abs(residual)
            # prefer smallest residual; tie-breaker: smaller applied angle
            if score < best_residual - 0.1 or (abs(score - best_residual) <= 0.1 and abs(a) < abs(best_angle)):
                best_residual = score
                best_img = rotated
                best_angle = a

        # Guard: accept only if meaningfully better than baseline, or angle is basically zero
        if abs(best_angle) < 1.0:
            return {"image": image.copy(), "angle": 0.0, "method": "none", "residual_angle": float(orig_residual if orig_residual < 999 else 0.0)}

        if best_residual > baseline + 0.5:
            return {"image": image.copy(), "angle": 0.0, "method": "none", "residual_angle": float(orig_residual if orig_residual < 999 else 0.0)}

        # determine method label
        method = "min_area_rect"
        gray = cls._to_gray(image)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        for inv in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
            _, bw = cv2.threshold(blur, 0, 255, inv + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
            bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)
            contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pts = 0
            for cnt in contours:
                x, y, bw_, bh_ = cv2.boundingRect(cnt)
                if bw_ * bh_ < 20:
                    continue
                if bw_ >= 0.3 * bh_ and bh_ > 3:
                    pts += 1
            if pts >= 3:
                method = "text_line"
                break

        return {
            "image": best_img,
            "angle": float(best_angle),
            "method": method,
            "residual_angle": float(best_residual),
        }
