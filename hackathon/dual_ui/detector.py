# WHY: Open-vocabulary detection on the console's webcam frame, in its own
# process so torch never loads into the console. YOLO-World takes text classes,
# because COCO has no "wooden block" or "log".
#   uv run --python 3.12 --with ultralytics \
#     --with "clip @ git+https://github.com/ultralytics/CLIP.git" \
#     python hackathon/dual_ui/detector.py
#   then GET http://127.0.0.1:8802/detections
import argparse
import json
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from ultralytics import YOLOWorld

FRAME = Path(tempfile.gettempdir()) / "dual-ui-scene.jpg"
ADDRESS = ("127.0.0.1", 8802)
DEFAULT_CLASSES = ["wooden block", "wooden cube", "wooden bar", "red basket"]
# CONSTRAINT: 960 px finds the small blocks the 640 default misses, at ~45 ms on MPS.
IMAGE_SIZE = 960
IDLE_SECONDS = 0.02
FPS_SMOOTHING = 0.9

# CONSTRAINT: A box keeps its id while it overlaps its last position this much.
SAME_OBJECT_IOU = 0.3

LATEST: dict[str, object] = {"frame_at": None, "width": None, "height": None, "fps": 0.0, "detections": []}
LOCK = threading.Lock()


def overlap(a: list[float], b: list[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def keep_ids(previous: list[dict[str, object]], current: list[dict[str, object]], next_id: int) -> tuple[list[dict[str, object]], int]:
    # WHY: ByteTrack drops the low-confidence boxes these blocks get, so ids come
    # from overlap with the previous frame instead.
    unused = list(previous)
    labelled = []
    for detection in sorted(current, key=lambda d: -float(d["confidence"])):  # type: ignore[arg-type]
        match = max(
            (p for p in unused if p["label"] == detection["label"]),
            key=lambda p: overlap(p["box"], detection["box"]),  # type: ignore[arg-type]
            default=None,
        )
        if match is not None and overlap(match["box"], detection["box"]) >= SAME_OBJECT_IOU:  # type: ignore[arg-type]
            unused.remove(match)
            labelled.append({**detection, "id": match["id"]})
        else:
            labelled.append({**detection, "id": next_id})
            next_id += 1
    return labelled, next_id


def detect_forever(model: YOLOWorld, device: str, confidence: float) -> None:
    last_mtime = 0.0
    fps = 0.0
    previous: list[dict[str, object]] = []
    next_id = 1
    while True:
        try:
            mtime = FRAME.stat().st_mtime
        except OSError:
            time.sleep(0.2)
            continue
        if mtime == last_mtime:
            time.sleep(IDLE_SECONDS)
            continue
        last_mtime = mtime
        started = time.monotonic()
        try:
            result = model.predict(str(FRAME), conf=confidence, imgsz=IMAGE_SIZE, device=device, verbose=False)[0]
        except Exception as error:  # noqa: BLE001
            # WHY: ffmpeg may be mid-write; the next frame is a few ms away.
            print(f"skipped frame: {error}", flush=True)
            continue
        elapsed = time.monotonic() - started
        fps = FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * (1 / max(elapsed, 1e-3))
        boxes = result.boxes
        raw = [
            {
                "label": result.names[int(box.cls)],
                "confidence": round(float(box.conf), 3),
                "box": [round(v, 1) for v in box.xyxy[0].tolist()],
            }
            for box in (boxes if boxes is not None else [])
        ]
        detections, next_id = keep_ids(previous, raw, next_id)
        previous = detections
        height, width = result.orig_shape
        with LOCK:
            LATEST.update(frame_at=mtime, width=width, height=height, fps=round(fps, 1), detections=detections)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path.split("?")[0] != "/detections":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with LOCK:
            body = json.dumps(LATEST).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO-World detections for the table console")
    parser.add_argument("--model", default="yolov8s-worldv2.pt")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--confidence", type=float, default=0.05)
    arguments = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = YOLOWorld(arguments.model)
    model.set_classes(arguments.classes)
    threading.Thread(target=detect_forever, args=(model, device, arguments.confidence), daemon=True).start()
    print(f"Detector on http://{ADDRESS[0]}:{ADDRESS[1]}/detections ({device}, classes {arguments.classes})", flush=True)
    ThreadingHTTPServer(ADDRESS, Handler).serve_forever()


if __name__ == "__main__":
    main()
