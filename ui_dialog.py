import os
import threading
from dataclasses import dataclass
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2


@dataclass
class AppConfig:
    source_type: str
    webcam_index: int
    file_path: str
    device_choice: str
    save_output: bool
    output_path: str
    class_filter: list[str]


def _parse_class_filter(value: str) -> list[str]:
    cleaned = value.strip().lower()
    if not cleaned or cleaned == "all":
        return []
    parts = [p.strip().lower() for p in cleaned.replace(";", ",").split(",")]
    return [p for p in parts if p]


class _PreviewController:
    def __init__(self) -> None:
        self._thread = None
        self._stop_event = threading.Event()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, source) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._preview_loop,
            args=(source, self._stop_event),
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if not self.is_running():
            return
        self._stop_event.set()

    @staticmethod
    def _preview_loop(source, stop_event: threading.Event) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return
        window_name = "Preview"
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                stop_event.set()
                break
        cap.release()
        cv2.destroyWindow(window_name)


def get_user_settings() -> AppConfig | None:
    root = tk.Tk()
    root.title("Object Detection and Tracking")
    root.resizable(False, False)

    source_type = tk.StringVar(value="webcam")
    webcam_index = tk.StringVar(value="0")
    file_path = tk.StringVar(value="")
    device_choice = tk.StringVar(value="auto")
    save_output = tk.BooleanVar(value=False)
    output_path = tk.StringVar(value=os.path.join("outputs", "tracked.mp4"))
    class_filter = tk.StringVar(value="all")

    preview = _PreviewController()
    canceled = {"value": False}

    def browse_video_file() -> None:
        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")],
        )
        if path:
            file_path.set(path)

    def browse_output_file() -> None:
        path = filedialog.asksaveasfilename(
            title="Save output as",
            defaultextension=".mp4",
            filetypes=[("MP4", "*.mp4"), ("AVI", "*.avi")],
        )
        if path:
            output_path.set(path)

    def validate_inputs() -> bool:
        if source_type.get() == "file" and not file_path.get().strip():
            messagebox.showerror("Missing file", "Please select a video file.")
            return False
        if save_output.get() and not output_path.get().strip():
            messagebox.showerror("Missing output", "Please select an output file.")
            return False
        if source_type.get() == "webcam":
            try:
                int(webcam_index.get())
            except ValueError:
                messagebox.showerror("Invalid webcam index", "Webcam index must be an integer.")
                return False
        return True

    def get_source_for_preview():
        if source_type.get() == "webcam":
            try:
                return int(webcam_index.get())
            except ValueError:
                return None
        return file_path.get().strip() or None

    def on_start_preview() -> None:
        source = get_source_for_preview()
        if source is None:
            messagebox.showerror("Preview error", "Please select a valid source first.")
            return
        preview.start(source)

    def on_stop_preview() -> None:
        preview.stop()

    def on_start() -> None:
        if not validate_inputs():
            return
        preview.stop()
        root.quit()

    def on_cancel() -> None:
        preview.stop()
        canceled["value"] = True
        root.quit()

    frame = tk.Frame(root, padx=12, pady=12)
    frame.pack(fill=tk.BOTH, expand=True)

    tk.Label(frame, text="Source").grid(row=0, column=0, sticky="w")

    tk.Radiobutton(frame, text="Webcam", variable=source_type, value="webcam").grid(
        row=1, column=0, sticky="w"
    )
    tk.Label(frame, text="Index").grid(row=1, column=1, sticky="e")
    tk.Entry(frame, textvariable=webcam_index, width=6).grid(row=1, column=2, sticky="w")

    tk.Radiobutton(frame, text="Video file", variable=source_type, value="file").grid(
        row=2, column=0, sticky="w"
    )
    tk.Entry(frame, textvariable=file_path, width=32).grid(row=2, column=1, columnspan=2, sticky="we")
    tk.Button(frame, text="Browse", command=browse_video_file).grid(row=2, column=3, padx=4)

    tk.Checkbutton(frame, text="Save output", variable=save_output).grid(row=3, column=0, sticky="w", pady=(8, 0))
    tk.Entry(frame, textvariable=output_path, width=32).grid(row=3, column=1, columnspan=2, sticky="we", pady=(8, 0))
    tk.Button(frame, text="Browse", command=browse_output_file).grid(row=3, column=3, padx=4, pady=(8, 0))

    tk.Label(frame, text="Device").grid(row=4, column=0, sticky="w", pady=(8, 0))
    tk.Radiobutton(frame, text="Auto", variable=device_choice, value="auto").grid(row=4, column=1, sticky="w", pady=(8, 0))
    tk.Radiobutton(frame, text="CPU", variable=device_choice, value="cpu").grid(row=4, column=2, sticky="w", pady=(8, 0))
    tk.Radiobutton(frame, text="GPU", variable=device_choice, value="gpu").grid(row=4, column=3, sticky="w", pady=(8, 0))

    tk.Label(frame, text="Classes (comma-separated)").grid(row=5, column=0, sticky="w", pady=(8, 0))
    tk.Entry(frame, textvariable=class_filter, width=32).grid(row=5, column=1, columnspan=2, sticky="we", pady=(8, 0))

    btn_row = tk.Frame(frame)
    btn_row.grid(row=6, column=0, columnspan=4, sticky="e", pady=(12, 0))
    tk.Button(btn_row, text="Preview", command=on_start_preview).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(btn_row, text="Stop Preview", command=on_stop_preview).pack(side=tk.LEFT, padx=(0, 12))
    tk.Button(btn_row, text="Start", command=on_start).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(btn_row, text="Cancel", command=on_cancel).pack(side=tk.LEFT)

    frame.columnconfigure(1, weight=1)
    frame.columnconfigure(2, weight=1)

    root.protocol("WM_DELETE_WINDOW", on_cancel)
    root.mainloop()
    root.destroy()

    if canceled["value"]:
        return None
    if not validate_inputs():
        return None

    config = AppConfig(
        source_type=source_type.get(),
        webcam_index=int(webcam_index.get()),
        file_path=file_path.get().strip(),
        device_choice=device_choice.get(),
        save_output=save_output.get(),
        output_path=output_path.get().strip() or os.path.join("outputs", "tracked.mp4"),
        class_filter=_parse_class_filter(class_filter.get()),
    )
    return config
