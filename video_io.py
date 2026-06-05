import os
from dataclasses import dataclass

import cv2


@dataclass
class VideoProps:
    fps: float
    width: int
    height: int


def open_video_source(source_type: str, webcam_index: int, file_path: str):
    if source_type == "webcam":
        return cv2.VideoCapture(webcam_index)
    return cv2.VideoCapture(file_path)


def read_video_properties(cap, fallback_fps: float = 30.0) -> VideoProps:
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 1.0:
        fps = fallback_fps
    return VideoProps(fps=fps, width=width, height=height)


def create_writer(output_path: str, fps: float, width: int, height: int, codec: str = "mp4v"):
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))
