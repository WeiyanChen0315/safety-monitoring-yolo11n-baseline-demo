# Run Local Gradio Demo

This demo runs only on localhost and uses the existing project virtual environment.

## Start

From `D:\CV\safety-monitoring-platform`:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open:

```text
http://127.0.0.1:7860
```

## Use

1. Upload a `.jpg`, `.jpeg`, or `.png` image.
2. Adjust the confidence threshold if needed. The default is `0.25`.
3. Click `Run Detection`.
4. Review the annotated image, total detections, per-class counts, box details, and timing.

Outputs are written to:

```text
D:\CV\safety-monitoring-platform\outputs\gradio-demo
```

## Stop

In the terminal where the demo is running, press:

```text
Ctrl+C
```

The app is launched with:

```python
server_name="127.0.0.1"
share=False
```

It is not configured for public network exposure.
