import cv2
import torch

from detector import Detector
from tracker import Tracker
from ui_dialog import get_user_settings
from video_io import create_writer, open_video_source, read_video_properties
from visualize import draw_tracks


DEFAULT_CONFIDENCE = 0.25
DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_DEVICE = None


def _resolve_source_label(source_type: str, webcam_index: int, file_path: str) -> str:
    if source_type == "webcam":
        return f"webcam:{webcam_index}"
    return file_path


def _resolve_device(choice: str) -> str | None:
    if choice == "cpu":
        return "cpu"
    if choice == "gpu":
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def run() -> None:
    config = get_user_settings()
    if config is None:
        return

    cap = open_video_source(config.source_type, config.webcam_index, config.file_path)
    if not cap.isOpened():
        print("Failed to open video source.")
        return

    props = read_video_properties(cap, fallback_fps=30.0)
    pending_frame = None
    if props.width <= 0 or props.height <= 0:
        ok, frame = cap.read()
        if ok:
            pending_frame = frame
            props.width = frame.shape[1]
            props.height = frame.shape[0]
        else:
            print("Failed to read from video source.")
            cap.release()
            return

    writer = None
    if config.save_output:
        writer = create_writer(config.output_path, props.fps, props.width, props.height)
        if not writer.isOpened():
            print("Failed to open output writer.")
            writer = None

    device = _resolve_device(config.device_choice)
    if device == "cuda" and not torch.cuda.is_available():
        print("GPU selected but CUDA is not available. Falling back to CPU.")
        device = "cpu"

    detector = Detector(
        model_path=DEFAULT_MODEL,
        conf=DEFAULT_CONFIDENCE,
        device=device,
        class_filter=config.class_filter,
    )
    tracker = Tracker()

    window_name = "Object Detection and Tracking"
    source_label = _resolve_source_label(config.source_type, config.webcam_index, config.file_path)

    while True:
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            ok = True
        else:
            ok, frame = cap.read()
        if not ok:
            break

        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame)
        frame = draw_tracks(frame, tracks)

        cv2.imshow(window_name, frame)
        if writer is not None:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. Source: {source_label}")


if __name__ == "__main__":
    run()
