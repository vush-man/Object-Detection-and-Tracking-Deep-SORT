import cv2

from tracker import Track


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    r = (37 * track_id) % 200 + 30
    g = (17 * track_id) % 200 + 30
    b = (29 * track_id) % 200 + 30
    return int(b), int(g), int(r)


def draw_tracks(frame, tracks: list[Track]):
    for track in tracks:
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        color = _color_for_id(track.track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{track.track_id} {track.class_name}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
        text_w, text_h = text_size
        pad = 3
        text_x = x1
        text_y = max(y1 - 4, text_h + pad)
        cv2.rectangle(
            frame,
            (text_x, text_y - text_h - pad),
            (text_x + text_w + pad * 2, text_y + baseline),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (text_x + pad, text_y - pad),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return frame
