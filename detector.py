from dataclasses import dataclass
from ultralytics import YOLO


@dataclass
class Detection:
    bbox: list[float]
    confidence: float
    class_id: int
    class_name: str


class Detector:
    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.25, device: str | None = None, class_filter: list[str] | None = None):
        self.model = YOLO(model_path)
        self.conf = conf
        self.device = device
        self.class_filter = {c.lower() for c in (class_filter or [])}
        self._id_to_name = self.model.names
        self._allowed_ids = self._resolve_class_ids()

    def _resolve_class_ids(self) -> set[int] | None:
        if not self.class_filter:
            return None
        allowed = set()
        for class_id, name in self._id_to_name.items():
            if name.lower() in self.class_filter:
                allowed.add(int(class_id))
        return allowed

    def detect(self, frame) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for bbox, conf, cls_id in zip(xyxy, confs, clss):
            if self._allowed_ids is not None and int(cls_id) not in self._allowed_ids:
                continue
            class_name = str(self._id_to_name.get(int(cls_id), "object"))
            detections.append(
                Detection(
                    bbox=bbox.tolist(),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=class_name,
                )
            )
        return detections
