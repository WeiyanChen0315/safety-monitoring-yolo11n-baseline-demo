# Safety Monitoring Platform - YOLO11n Baseline Demo

中文 | [English](#english)

## 中文

这是一个基于 YOLO11n 的施工安全检测本地 CPU 基线演示项目。

它可以检测以下类别：

- `helmet`
- `no-helmet`
- `no-vest`
- `person`
- `vest`

> 警告：当前模型为研究与工程演示基线，no-helmet 类别召回率较低，检测结果不能作为实际施工安全决策依据。

## 项目内容

- `app.py`：本地 Gradio 单图检测 Demo
- `scripts/local_inference.py`：命令行单图推理脚本
- `models/yolo11n-baseline-best.pt`：YOLO11n baseline 模型
- `demo_inputs/external-construction-worker.jpg`：Wikimedia Commons 外部测试图片
- `demo_inputs/SOURCE.md`：图片来源、作者、许可和数据集说明
- `sample_outputs/external-test/`：示例定性输出结果
- `LOCAL_INFERENCE_REPORT.md`：本地 CPU 推理报告
- `RUN_LOCAL_DEMO.md`：本地运行说明
- `requirements.txt`：运行 Demo 所需依赖

## Windows 快速开始

建议使用 Python 3.10。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

启动本地 Demo：

```powershell
.\.venv\Scripts\python.exe app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

该 Demo 只监听本机：

```python
server_name="127.0.0.1"
share=False
```

## Demo 功能

- 上传 `.jpg`、`.jpeg` 或 `.png` 图片
- 调整置信度阈值，范围 `0.10` 到 `0.80`
- 使用 CPU 执行单图推理
- 显示带检测框的结果图片
- 显示检测总数
- 显示每类数量
- 显示每个检测框的类别、置信度和坐标
- 显示模型加载耗时和单图推理耗时

## 命令行推理

```powershell
.\.venv\Scripts\python.exe scripts\local_inference.py
```

默认参数：

- 图片：`demo_inputs/external-construction-worker.jpg`
- 模型：`models/yolo11n-baseline-best.pt`
- 设备：CPU
- 图片尺寸：`640`
- 置信度阈值：`0.25`

## 外部测试图片

示例图片来自 Wikimedia Commons：

- 原始图片地址：https://upload.wikimedia.org/wikipedia/commons/8/80/A_construction_worker_%282017%29.jpg
- 说明页：https://commons.wikimedia.org/wiki/File:A_construction_worker_(2017).jpg
- 作者：Rioneno
- 许可：CC BY-SA 4.0

该图片不属于当前 Roboflow 训练集、验证集或测试集，仅用于外部定性泛化测试。

## 基线测试结果

在 `conf=0.25`、`imgsz=640`、CPU 推理条件下，示例图片结果为：

- `person`：1 个检测框，置信度约 `0.2738`
- `no-vest`：1 个检测框，置信度约 `0.2783`

这只是一张外部图片的定性测试，不能代替正式外部测试集评价。

## English

This repository is a local CPU baseline demo for construction safety object detection using YOLO11n.

It detects the following classes:

- `helmet`
- `no-helmet`
- `no-vest`
- `person`
- `vest`

> Warning: This model is a research and engineering baseline demo. The recall of the `no-helmet` class is relatively low, and the detection results must not be used as the basis for real construction safety decisions.

## Contents

- `app.py`: local Gradio single-image detection demo
- `scripts/local_inference.py`: command-line single-image inference script
- `models/yolo11n-baseline-best.pt`: YOLO11n baseline model
- `demo_inputs/external-construction-worker.jpg`: external test image from Wikimedia Commons
- `demo_inputs/SOURCE.md`: image source, author, license, and dataset note
- `sample_outputs/external-test/`: example qualitative output
- `LOCAL_INFERENCE_REPORT.md`: local CPU inference report
- `RUN_LOCAL_DEMO.md`: local run guide
- `requirements.txt`: dependencies required by the demo

## Quick Start On Windows

Python 3.10 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the local demo:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open in your browser:

```text
http://127.0.0.1:7860
```

The app is configured for localhost only:

```python
server_name="127.0.0.1"
share=False
```

## Demo Features

- Upload `.jpg`, `.jpeg`, or `.png` images
- Adjust confidence threshold from `0.10` to `0.80`
- Run single-image CPU inference
- View the annotated detection image
- View total detections
- View per-class counts
- View each detection box with class, confidence, and coordinates
- View model loading time and single-image inference time

## Command-Line Inference

```powershell
.\.venv\Scripts\python.exe scripts\local_inference.py
```

Default settings:

- Image: `demo_inputs/external-construction-worker.jpg`
- Model: `models/yolo11n-baseline-best.pt`
- Device: CPU
- Image size: `640`
- Confidence threshold: `0.25`

## External Test Image

The included image is from Wikimedia Commons:

- Original image URL: https://upload.wikimedia.org/wikipedia/commons/8/80/A_construction_worker_%282017%29.jpg
- Description page: https://commons.wikimedia.org/wiki/File:A_construction_worker_(2017).jpg
- Author: Rioneno
- License: CC BY-SA 4.0

This image is not from the current Roboflow train, validation, or test dataset. It is included only for qualitative external generalization testing.

## Baseline Result

Using `conf=0.25`, `imgsz=640`, and CPU inference, the included image produced:

- `person`: 1 detection, confidence about `0.2738`
- `no-vest`: 1 detection, confidence about `0.2783`

This is a one-image qualitative test only. It cannot replace evaluation on a formal external test set.
