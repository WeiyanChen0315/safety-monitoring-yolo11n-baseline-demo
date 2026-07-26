# Safety Monitoring Platform - YOLO11n Baseline Demo

This repository is a local CPU baseline demo for construction safety object detection.

It uses a YOLO11n model to detect:

- `helmet`
- `no-helmet`
- `no-vest`
- `person`
- `vest`

> Warning: 当前模型为研究与工程演示基线，no-helmet类别召回率较低，检测结果不能作为实际施工安全决策依据。

## What Is Included

- `app.py`: local Gradio single-image detection demo
- `scripts/local_inference.py`: command-line single-image inference script
- `models/yolo11n-baseline-best.pt`: baseline YOLO11n model
- `demo_inputs/external-construction-worker.jpg`: Wikimedia Commons external test image
- `demo_inputs/SOURCE.md`: image source, author, license, and dataset note
- `sample_outputs/external-test/`: example qualitative output
- `LOCAL_INFERENCE_REPORT.md`: local CPU inference report
- `RUN_LOCAL_DEMO.md`: short local run guide
- `requirements.txt`: Python dependencies used by the local demo

## Quick Start On Windows

Create and activate a Python 3.10 virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the local demo:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open:

```text
http://127.0.0.1:7860
```

The app is configured with:

```python
server_name="127.0.0.1"
share=False
```

It is intended for local use only.

## Demo Features

- Upload `.jpg`, `.jpeg`, or `.png` images
- Adjust confidence threshold from `0.10` to `0.80`
- Run CPU inference
- View annotated detection image
- View total detections
- View per-class counts
- View each detection box with class, confidence, and coordinates
- View model loading time and single-image inference time

## Command-Line Inference

```powershell
.\.venv\Scripts\python.exe scripts\local_inference.py
```

The default command-line script uses:

- Image: `demo_inputs/external-construction-worker.jpg`
- Model: `models/yolo11n-baseline-best.pt`
- Device: CPU
- Image size: `640`
- Confidence threshold: `0.25`

## External Test Image

The included external image is from Wikimedia Commons:

- Original image URL: https://upload.wikimedia.org/wikipedia/commons/8/80/A_construction_worker_%282017%29.jpg
- Description page: https://commons.wikimedia.org/wiki/File:A_construction_worker_(2017).jpg
- Author: Rioneno
- License: CC BY-SA 4.0

This image is not from the current Roboflow train, validation, or test dataset. It is included only for qualitative external generalization testing.

## Baseline Result On Included Image

Using `conf=0.25`, `imgsz=640`, and CPU inference:

- `person`: 1 detection, confidence about `0.2738`
- `no-vest`: 1 detection, confidence about `0.2783`

This is a one-image qualitative test only. It cannot replace evaluation on a formal external test set.

