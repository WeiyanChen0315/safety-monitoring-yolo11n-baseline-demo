from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent))

import cv2
import gradio as gr
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "yolo11n-baseline-best.pt"
OUTPUT_DIR = ROOT / "outputs" / "gradio-demo"
EXPECTED_NAMES = {
    0: "helmet",
    1: "no-helmet",
    2: "no-vest",
    3: "person",
    4: "vest",
}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png"}

MODEL: YOLO | None = None
MODEL_LOAD_SECONDS: float | None = None


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def get_model() -> tuple[YOLO, float]:
    global MODEL, MODEL_LOAD_SECONDS

    if MODEL is None:
        require_file(MODEL_PATH, "Model")
        started = time.perf_counter()
        MODEL = YOLO(MODEL_PATH)
        MODEL_LOAD_SECONDS = time.perf_counter() - started
        if MODEL.names != EXPECTED_NAMES:
            raise RuntimeError(f"Unexpected model classes: {MODEL.names}")

    return MODEL, float(MODEL_LOAD_SECONDS or 0.0)


def detect(image_path: str | None, conf: float) -> tuple[str | None, int, dict[str, int], list[list[Any]], str]:
    if not image_path:
        raise gr.Error("Please upload a jpg, jpeg, or png image first.")

    source_path = Path(image_path)
    if source_path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise gr.Error("Only jpg, jpeg, and png images are supported.")

    require_file(source_path, "Uploaded image")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, load_seconds = get_model()
    started = time.perf_counter()
    results = model.predict(
        source=str(source_path),
        imgsz=640,
        conf=float(conf),
        device="cpu",
        verbose=False,
    )
    inference_seconds = time.perf_counter() - started

    if not results:
        raise gr.Error("YOLO returned no result object.")

    result = results[0]
    rows: list[list[Any]] = []
    boxes: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for box in result.boxes:
        class_id = int(box.cls.item())
        class_name = model.names[class_id]
        confidence = float(box.conf.item())
        xyxy = [round(float(value), 2) for value in box.xyxy[0].tolist()]
        counts[class_name] += 1
        rows.append([class_id, class_name, round(confidence, 4), xyxy])
        boxes.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "xyxy": xyxy,
            }
        )

    pred_image_path = OUTPUT_DIR / "latest-pred.jpg"
    pred_json_path = OUTPUT_DIR / "latest-predictions.json"
    annotated = result.plot()
    if not cv2.imwrite(str(pred_image_path), annotated):
        raise gr.Error(f"Failed to save annotated image: {pred_image_path}")

    payload = {
        "model_path": str(MODEL_PATH),
        "image_path": str(source_path),
        "device": "cpu",
        "imgsz": 640,
        "conf": float(conf),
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

    timings = (
        f"Model load: {load_seconds:.4f} s\n"
        f"Single-image inference: {inference_seconds:.4f} s\n"
        f"Device: CPU\n"
        f"Output: {pred_image_path}"
    )
    return str(pred_image_path), len(boxes), dict(sorted(counts.items())), rows, timings


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="YOLO11n Local CPU Safety Demo") as demo:
        gr.Markdown("# YOLO11n Local CPU Single-Image Detection Demo")
        gr.Markdown(
            "**警告：当前模型为研究与工程演示基线，no-helmet类别召回率较低，检测结果不能作为实际施工安全决策依据。**"
        )

        with gr.Row():
            input_image = gr.Image(
                label="Upload jpg, jpeg, or png",
                type="filepath",
                sources=["upload"],
            )
            output_image = gr.Image(label="Detection result", type="filepath")

        conf = gr.Slider(
            minimum=0.10,
            maximum=0.80,
            value=0.25,
            step=0.01,
            label="Confidence threshold",
        )
        run_button = gr.Button("Run Detection", variant="primary")

        with gr.Row():
            total = gr.Number(label="Total detections", precision=0)
            counts = gr.JSON(label="Class counts")

        details = gr.Dataframe(
            headers=["class_id", "class_name", "confidence", "xyxy"],
            datatype=["number", "str", "number", "str"],
            label="Detection boxes",
            wrap=True,
        )
        timings = gr.Textbox(label="Timing", lines=4)

        run_button.click(
            fn=detect,
            inputs=[input_image, conf],
            outputs=[output_image, total, counts, details, timings],
        )

    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", share=False)
