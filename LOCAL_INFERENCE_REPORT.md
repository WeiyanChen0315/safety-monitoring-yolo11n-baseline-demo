# YOLO11n Local CPU Inference Report

Date: 2026-07-26

## 1. Environment

- Project root: `D:\CV\safety-monitoring-platform`
- Project-local Python package: `D:\CV\safety-monitoring-platform\.local-python\python-3.10.11`
- Virtual environment: `D:\CV\safety-monitoring-platform\.venv`
- Python: `3.10.11`
- PyTorch: `2.1.2+cpu`
- Torchvision: `0.16.2+cpu`
- NumPy: `1.26.4`
- OpenCV: `4.10.0`
- Ultralytics: `8.4.106`
- CUDA available: `False`
- Tensor to NumPy test: passed

## 2. Model

- Model path: `D:\CV\safety-monitoring-platform\models\yolo11n-baseline-best.pt`
- Model size: `5,457,427 bytes`
- Model classes:
  - `0 helmet`
  - `1 no-helmet`
  - `2 no-vest`
  - `3 person`
  - `4 vest`

## 3. External Image Source

- File: `D:\CV\safety-monitoring-platform\demo_inputs\external-construction-worker.jpg`
- Original image URL: https://upload.wikimedia.org/wikipedia/commons/8/80/A_construction_worker_%282017%29.jpg
- Wikimedia Commons description page: https://commons.wikimedia.org/wiki/File:A_construction_worker_(2017).jpg
- Author: Rioneno
- License: CC BY-SA 4.0
- Download date: 2026-07-26
- Dataset status: this image is not from the current Roboflow train, validation, or test dataset. It was downloaded from Wikimedia Commons only for an external qualitative generalization test.

## 4. Inference Parameters

- `imgsz=640`
- `conf=0.25`
- `device=cpu`
- Input image was not modified.

## 5. Results

- Model load time: `0.0962 s`
- Single-image inference time: `1.0135 s`
- Total detections: `2`
- Class counts:
  - `no-vest`: `1`
  - `person`: `1`
- Detection details:
  - `no-vest`, confidence `0.2783`, xyxy `[2090.9656, 866.2885, 3786.5239, 2355.4412]`
  - `person`, confidence `0.2738`, xyxy `[1436.3840, 545.4523, 4222.9741, 3387.5461]`

## 6. Output Files

- Annotated image: `D:\CV\safety-monitoring-platform\outputs\external-test\external-construction-worker-pred.jpg`
- Machine-readable predictions: `D:\CV\safety-monitoring-platform\outputs\external-test\predictions.json`
- Dependency freeze: `D:\CV\safety-monitoring-platform\requirements-local.txt`
- Inference script: `D:\CV\safety-monitoring-platform\scripts\local_inference.py`

## 7. Objective Analysis

- Person: detected. This matches the visible main construction worker in the image.
- Helmet or no-helmet: neither `helmet` nor `no-helmet` was detected at `conf=0.25`. Visually, the main worker appears not to be wearing a hard helmet, but the model did not produce a head-safety detection above the threshold.
- Vest or no-vest: `no-vest` was detected once. Visually, the clothing does not look like a high-visibility safety vest, so this is broadly consistent with the image.
- Overall: the model produced low-confidence detections for `person` and `no-vest` on this external image. The result should be treated cautiously because both confidences are only slightly above `0.25`.

This is a one-image external qualitative test only. It cannot replace evaluation on a formal external test set.

## 8. Notes And Warnings

- The first Wikimedia download attempt returned HTTP 429. A second request to the same specified URL with an explicit User-Agent succeeded.
- Ultralytics created a project-local settings file under `D:\CV\safety-monitoring-platform\Ultralytics`. No system-level installation was performed.
- `conf=0.15` fallback was not run because `conf=0.25` produced detections.
