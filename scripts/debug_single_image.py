"""Debug one image through the ALPRO pipeline and save artifacts.

Usage:
  .\.venv\Scripts\python.exe scripts/debug_single_image.py --image "path.jpg" --out outputs/debug/case
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpro.config.settings import load_pipeline_config
from alpro.core.pipeline import PlateRecognitionPipeline


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to input image")
    ap.add_argument("--out", required=True, help="Output directory for debug artifacts")
    ap.add_argument("--variant", default="original_crop", help="Preprocessing variant")
    ap.add_argument("--padding", type=float, default=None, help="Override crop.padding_ratio")
    args = ap.parse_args()

    cfg = load_pipeline_config("configs/pipeline.yaml")
    if args.padding is not None:
        cfg.setdefault("crop", {})["padding_ratio"] = float(args.padding)

    pipeline = PlateRecognitionPipeline(config=cfg, config_path="configs/pipeline.yaml")
    result = pipeline.process_image(args.image, variant=args.variant, return_images=True)
    out_paths = pipeline.save_result(result, args.out)

    payload = {
        "status": result.status,
        "image_path": str(args.image),
        "ocr": result.ocr,
        "quality": (result.meta or {}).get("quality"),
        "warnings": result.warnings,
        "errors": result.errors,
        "timings_ms": result.timings_ms,
        "selected_detection": result.selected_detection,
        "output_paths": out_paths,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
