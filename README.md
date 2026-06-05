# Object Detection and Tracking (Deep SORT)

This project runs real-time object detection and tracking with YOLOv8 and Deep SORT. It supports webcam or video file input and optional output saving. A Tkinter dialog collects settings before starting the video window.

## Features

- Webcam or video file input
- YOLOv8 detection
- Deep SORT tracking with IDs
- Minimal bounding box and label style
- Optional output video saving
- FPS and resolution preserved from the source

## Setup

1. Create a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

A dialog will appear where you can choose the source, class filter, and whether to save the output.

### Notes

- The default model is `yolov8n.pt`. It will download automatically on first run.
- If you enable output saving, the default path is `outputs/tracked.mp4`.
- If FPS is not reported by the webcam, a fallback of 30 FPS is used.
- Press `q` or `Esc` in the video window to stop.

## Example

1. Choose **Webcam** with index `0` and click **Start**.
2. Choose **Video file**, select `input_vid1.mp4`, enable **Save output**, and pick a destination.

## Troubleshooting

- If the preview window is blank, make sure the selected source is valid.
- If the output file is empty, ensure the codec is supported on your system.
- If you want higher detection quality, switch to a larger YOLOv8 model in `main.py` (e.g., `yolov8s.pt`).
