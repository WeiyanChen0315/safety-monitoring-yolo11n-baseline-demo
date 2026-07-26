from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1]))

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yolo11n-baseline-best.pt"
IMAGE_PATH = ROOT / "demo_inputs" / "external-construction-worker.jpg"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "external-test"
EXPECTED_NAMES = {
    0: "helmet",
    1: "no-helmet",
    2: "no-vest",
    3: "person",
    4: "vest",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-image YOLO CPU inference.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    pred_image_path = output_dir / "external-construction-worker-pred.jpg"
    pred_json_path = output_dir / "predictions.json"

    require_file(MODEL_PATH, "Model")
    require_file(IMAGE_PATH, "Input image")
    output_dir.mkdir(parents=True, exist_ok=True)

    load_start = time.perf_counter()
    model = YOLO(MODEL_PATH)
    load_seconds = time.perf_counter() - load_start

    if model.names != EXPECTED_NAMES:
        raise RuntimeError(f"Unexpected model classes: {model.names}")

    infer_start = time.perf_counter()
    results = model.predict(
        source=str(IMAGE_PATH),
        imgsz=args.imgsz,
        conf=args.conf,
        device="cpu",
        verbose=False,
    )
    inference_seconds = time.perf_counter() - infer_start

    if not results:
        raise RuntimeError("YOLO returned no result object.")

    result = results[0]
    boxes = []
    counts: Counter[str] = Counter()

    for box in result.boxes:
        class_id = int(box.cls.item())
        class_name = model.names[class_id]
        confidence = float(box.conf.item())
        xyxy = [float(value) for value in box.xyxy[0].tolist()]
        counts[class_name] += 1
        boxes.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "xyxy": xyxy,
            }
        )

    annotated = result.plot()
    if not cv2.imwrite(str(pred_image_path), annotated):
        raise RuntimeError(f"Failed to save annotated image: {pred_image_path}")

    payload = {
        "model_path": str(MODEL_PATH),
        "image_path": str(IMAGE_PATH),
        "device": "cpu",
        "imgsz": args.imgsz,
        "conf": args.conf,
        "model_load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "total_detections": len(boxes),
        "class_counts": dict(sorted(counts.items())),
        "detections": boxes,
        "outputs": {
            "annotated_image": str(pred_image_path),
            "predictions_json": str(pred_json_path),
        },
    }

    pred_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Model load seconds: {load_seconds:.4f}")
    print(f"Inference seconds: {inference_seconds:.4f}")
    print(f"Total detections: {len(boxes)}")
    if boxes:
        for item in boxes:
            print(f"- {item['class_name']} conf={item['confidence']:.4f} xyxy={item['xyxy']}")
    else:
        print("- No detections")
    print(f"Annotated image: {pred_image_path}")
    print(f"Predictions JSON: {pred_json_path}")


if __name__ == "__main__":
    main()
