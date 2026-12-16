"""Inspect every washer in one photo.

    python predict_multi.py frame.jpg                    # locate + inspect, budget 4 s
    python predict_multi.py frame.jpg --locate-only      # just find and count washers
    python predict_multi.py frame.jpg --workers 4 --budget 4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2


def main(argv=None, locator=None, inspector=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--model", default=None, help="multi-washer ONNX model (default models/multi_detector.onnx)")
    ap.add_argument("--budget", type=float, default=4.0, help="seconds allowed for the whole frame")
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--locate-only", action="store_true")
    ap.add_argument("--out", default=None, help="annotated image path (default <image>_result.jpg)")
    a = ap.parse_args(argv)
    from src.multi.pipeline import MultiInspector
    from src.multi.render import annotate, summary_text, to_dict
    bgr = cv2.imread(a.image)
    if bgr is None:
        raise SystemExit(f"Cannot read image: {a.image}")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if locator is None:
        from src.multi.detector import MultiWasherDetector
        locator = MultiWasherDetector(a.model)
    if inspector is None and not a.locate_only:
        from src.engine import Inspector
        inspector = Inspector()
    result = MultiInspector(locator, inspector, workers=a.workers).inspect(img, budget=a.budget, classify=not a.locate_only)
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + "_result.jpg")
    cv2.imwrite(str(out), cv2.cvtColor(annotate(img, result), cv2.COLOR_RGB2BGR))
    out.with_suffix(".json").write_text(json.dumps(to_dict(result), indent=1), encoding="utf-8")
    print(summary_text(result))
    print("saved", out)
    return result


if __name__ == "__main__":
    main()
