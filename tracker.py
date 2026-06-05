from dataclasses import dataclass

from deep_sort_realtime.deepsort_tracker import DeepSort

from detector import Detection


@dataclass
class Track:
    track_id: int
    bbox: list[float]
    class_name: str
    confidence: float


class Tracker:
    def __init__(self) -> None:
        self._tracker = DeepSort(
            max_age=30,
            n_init=3,
            nms_max_overlap=1.0,
        )

    def update(self, detections: list[Detection], frame) -> list[Track]:
        deep_sort_dets = []
        for det in detections:
            deep_sort_dets.append([det.bbox, det.confidence, det.class_name])

        tracks = self._tracker.update_tracks(deep_sort_dets, frame=frame)
        output: list[Track] = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            class_name = track.get_det_class() or "object"
            det_conf = getattr(track, "det_conf", None)
            output.append(
                Track(
                    track_id=int(track.track_id),
                    bbox=[float(x) for x in ltrb],
                    class_name=str(class_name),
                    confidence=float(det_conf) if det_conf is not None else 0.0,
                )
            )
        return output
