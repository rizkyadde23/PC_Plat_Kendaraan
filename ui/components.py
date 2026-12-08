"""Reusable UI components for ALPRO Streamlit app."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st


STATUS_LABELS = {
    "ok": "Berhasil",
    "no_detection": "Plat Tidak Terdeteksi",
    "load_error": "Gagal Membaca Gambar",
    "detect_error": "Gagal Deteksi",
    "crop_failed": "Gagal Crop Plat",
    "preprocess_error": "Gagal Preprocessing",
    "ocr_error": "Gagal OCR",
    "empty_ocr": "OCR Kosong",
}


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    if image is None:
        return image
    if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def status_label(status: Optional[str]) -> str:
    key = str(status or "-")
    return STATUS_LABELS.get(key, key.replace("_", " ").title())


def status_badge(status: Optional[str]) -> str:
    key = str(status or "")
    if key == "ok":
        cls, text = "alpro-badge-success", "License Plate Detected"
    elif key in {"no_detection", "empty_ocr"}:
        cls, text = "alpro-badge-warn", status_label(key)
    elif key in {"load_error", "detect_error", "crop_failed", "preprocess_error", "ocr_error"}:
        cls, text = "alpro-badge-error", status_label(key)
    else:
        cls, text = "alpro-badge-info", status_label(key)
    return f'<span class="alpro-badge-status {cls}">{text}</span>'


def render_sidebar_brand() -> None:
    st.markdown(
        """
<div style="padding:0.25rem 0 0.75rem 0;">
  <div style="font-size:1.35rem;font-weight:800;color:#0F172A;letter-spacing:-0.02em;">ALPRO</div>
  <div style="font-size:0.82rem;color:#64748B;line-height:1.45;margin-top:0.15rem;">Automatic License Plate Recognition Online</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_result_panel(result: Dict[str, Any]) -> None:
    status = str(result.get("status", "-"))
    ocr = result.get("ocr") or {}
    det = result.get("selected_detection") or {}
    detections = result.get("detections") or []
    text_norm = str(ocr.get("text_normalized", "")).strip()
    text_raw = str(ocr.get("text_raw", "")).strip()
    ocr_conf = float(ocr.get("confidence", 0.0) or 0.0)
    det_conf = float(det.get("confidence", 0.0) or 0.0)
    plate_valid = bool(ocr.get("plate_valid", False))
    quality = ((result.get("meta") or {}).get("quality") or {})
    quality_level = str(quality.get("level", "") or "")

    display_text = text_norm or "Tidak terbaca"
    badge = status_badge(status)
    ocr_status = status_label(str(ocr.get("status", status)))

    st.markdown(
        f"""
<div class="alpro-result-panel">
  <div class="alpro-result-label">Recognition Result</div>
  <div class="alpro-plate-text">{display_text}</div>
  <div style="display:flex;gap:0.5rem;flex-wrap:wrap;align-items:center;">{badge}</div>
  <div class="alpro-result-meta">
    <div class="alpro-meta-item strong"><div class="k">OCR Confidence</div><div class="v">{ocr_conf:.2%}</div></div>
    <div class="alpro-meta-item strong"><div class="k">Detection Confidence</div><div class="v">{det_conf:.2%}</div></div>
    <div class="alpro-meta-item"><div class="k">Detected Plates</div><div class="v">{len(detections)}</div></div>
    <div class="alpro-meta-item"><div class="k">OCR Status</div><div class="v">{ocr_status}</div></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if text_norm and plate_valid and quality_level != "clipped":
        st.caption("Teks yang ditampilkan adalah hasil OCR terpilih + normalisasi/validasi pola plat (bukan gabungan semua teks kecil).")
    elif text_norm and not plate_valid:
        st.caption("Teks ditampilkan dari kandidat OCR terbaik, tetapi format plat belum tervalidasi penuh.")
    elif text_raw:
        st.caption("OCR mendeteksi teks, tetapi belum ada hasil plat yang lolos normalisasi/validasi.")

    if status == "no_detection":
        st.warning("Plat nomor tidak terdeteksi pada gambar ini. Coba gunakan gambar yang lebih jelas, atau sesuaikan confidence threshold di Configuration.")
    elif status == "empty_ocr":
        st.warning("Plat terdeteksi, tetapi OCR belum menghasilkan teks plat yang valid. Coba ubah mode preprocessing atau gunakan gambar lebih jelas.")
    elif status not in {"ok"}:
        msg = (result.get("errors") or ["Terjadi kendala saat memproses gambar."])[0]
        st.error(f"Pemrosesan tidak berhasil: {msg}")
    elif quality_level == "clipped":
        st.warning("Plat menyentuh tepi gambar; hasil mungkin tidak lengkap. Gunakan foto yang menampilkan seluruh plat.")
    elif quality_level == "uncertain" and text_norm:
        st.warning("Format hasil belum tervalidasi penuh (mis. karakter mirip seperti 4/L atau 0/8). Cek gambar/crop untuk kepastian.")

    for w in result.get("warnings", []):
        msg = str(w).strip()
        if not msg or msg in {"OCR tidak menghasilkan teks.", "OCR tidak menghasilkan teks plat yang valid."}:
            continue
        if quality_level == "clipped" and "tepi gambar" in msg.lower():
            continue
        st.info(msg)


def render_pipeline_flow(result: Optional[object] = None) -> None:
    """Render a horizontal pipeline diagram showing the ALPRO plate recognition steps.

    Steps (1–6):
        1. Muat Gambar / Upload
        2. Deteksi Plat / YOLO
        3. Crop Plat / Padding & Rectify
        4. Preprocessing / OpenCV
        5. OCR + Normalisasi / EasyOCR
        6. Hasil / Output

    Markers turn green when the pipeline completes successfully
    (result.status == "ok"); otherwise they remain neutral gray.
    """
    has_ok = bool(result and getattr(result, "status", None) == "ok")
    steps: List[Tuple[str, str]] = [
        ("Muat Gambar", "Upload gambar"),
        ("Deteksi Plat", "YOLO detection"),
        ("Crop Plat", "Padding & rectify"),
        ("Preprocessing", "OpenCV variants"),
        ("OCR + Normalisasi", "EasyOCR + format"),
        ("Hasil", "Recognition output"),
    ]

    marker_color = "#2563eb" if has_ok else "#e2e8f0"

    pipeline_items = ""
    for i, (label, desc) in enumerate(steps, start=1):
        pipeline_items += f"""
        <li class="alpro-pipeline-step">
          <div class="alpro-pipeline-marker" style="background-color: {marker_color};">{i}</div>
          <div>
            <div class="alpro-pipeline-step-label">{label}</div>
            <div class="alpro-pipeline-step-desc">{desc}</div>
          </div>
        </li>"""

    track_html = f"""
    <section class="alpro-pipeline" aria-label="Grafis proses pipeline ALPRO">
      <header class="alpro-pipeline-head">
        <div class="alpro-pipeline-kicker">Pipeline Proses</div>
        <h4>Dari gambar ke nomor plat</h4>
        <p>Setiap gambar melewati deteksi, crop, preprocessing, OCR, dan normalisasi sebelum hasil ditampilkan.</p>
      </header>
      <ol class="alpro-pipeline-track">
        {pipeline_items}
      </ol>
    </section>"""

    st.html(track_html)


def render_image_card(title: str, image: Any, caption: str = "") -> bool:
    if image is None or not isinstance(image, np.ndarray):
        return False
    st.markdown(f"**{title}**")
    st.image(bgr_to_rgb(image), caption=caption, use_container_width=True)
    return True


def render_preprocessing_steps(intermediate: Dict[str, Any]) -> None:
    items = [(k, v) for k, v in (intermediate or {}).items() if isinstance(v, np.ndarray)]
    if not items:
        st.caption("Tidak ada langkah preprocessing antara untuk mode ini.")
        return
    cols = st.columns(2)
    for i, (name, img) in enumerate(items):
        with cols[i % 2]:
            st.markdown(f"**{name}**")
            st.image(bgr_to_rgb(img), use_container_width=True)
