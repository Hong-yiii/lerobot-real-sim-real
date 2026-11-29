# WHY: Finds the log, the cubes and the crate on the console's webcam frame, in
# its own process so torch never loads into the console. Measured on labelled
# table frames: YOLO-World and YOLOE text prompts never found the log; YOLOE with
# visual prompts (example boxes in reference/) found logs 2/2, crates 3/3, cubes
# 4/5 at ~40-65 ms but scored new arrangements at 0.04-0.08; wood-on-white-table
# segmentation with rotated rectangles found logs 2/3 and cubes 7/7 with no false
# boxes (~40 ms). Colour finds the wood; YOLOE finds the crate.
#   cd <scratch dir> && uv run --python 3.12 --with ultralytics --with "lap>=0.5.12" \
#     --with "clip @ git+https://github.com/ultralytics/CLIP.git" \
#     python <repo>/hackathon/dual_ui/detector.py
#   GET http://127.0.0.1:8802/detections and /frame?seq=N
import argparse
import json
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import torch
from tracking import Tracker, iou
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

FRAME = Path(tempfile.gettempdir()) / "dual-ui-scene.jpg"
REFERENCE = Path(__file__).with_name("reference")
ADDRESS = ("127.0.0.1", 8802)
IMAGE_SIZE = 960
# WHY: The crate barely moves; running YOLOE on every third frame keeps the colour
# pass (which finds the wood) at the full frame rate.
MODEL_EVERY_FRAMES = 3
CONFIDENCE = 0.15
IDLE_SECONDS = 0.005
KEPT_FRAMES = 3
FPS_SMOOTHING = 0.8
# CONSTRAINT: A classical box overlapping a YOLOE box this much is the same object.
SAME_OBJECT_IOU = 0.3
KERNEL = np.ones((5, 5), np.uint8)
CLOSE_KERNEL = np.ones((7, 7), np.uint8)
TABLE_CLOSE = np.ones((15, 15), np.uint8)
TABLE_ERODE = np.ones((9, 9), np.uint8)
WOOD_AREA = (1200, 16000)
WOOD_MIN_FILL = 0.5
# CONSTRAINT: Wood is pale; the red arm, gripper and hands are more saturated.
WOOD_MAX_SATURATION = 60
WOOD_MIN_VALUE = 110
LOG_ASPECT = 1.7

LATEST: dict[str, object] = {"seq": 0, "frame_at": None, "detected_at": None, "width": None, "height": None, "fps": 0.0, "detections": []}
FRAME_BYTES: dict[int, bytes] = {}
LOCK = threading.Lock()


def prompted_model(device: str) -> tuple[YOLOE, list[str]]:
    spec = json.loads((REFERENCE / "prompts.json").read_text())
    names = list(spec["prompts"])
    model = YOLOE("yoloe-11s-seg.pt")
    prompts = {"bboxes": np.array(list(spec["prompts"].values()), dtype=float), "cls": np.arange(len(names))}
    image = str(REFERENCE / spec["image"])
    # WHY: With refer_image the example boxes are encoded once and kept as the model's classes.
    model.predict(image, refer_image=image, visual_prompts=prompts, predictor=YOLOEVPSegPredictor, device=device, verbose=False)
    return model, names


def wood_on_table(image: np.ndarray) -> list[dict[str, object]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 2] > 195) & (hsv[..., 1] < 50)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(white, cv2.MORPH_CLOSE, TABLE_CLOSE))
    if count < 2:
        return []
    table = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    inside = np.zeros_like(table)
    cv2.fillConvexPoly(inside, cv2.convexHull(cv2.findNonZero(table)), 1)
    foreground = cv2.erode(inside, TABLE_ERODE) & (1 - white)
    foreground = cv2.morphologyEx(cv2.morphologyEx(foreground, cv2.MORPH_OPEN, KERNEL), cv2.MORPH_CLOSE, CLOSE_KERNEL)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not WOOD_AREA[0] <= area <= WOOD_AREA[1]:
            continue
        # WHY: A rotated rectangle measures a diagonal log's fill and length correctly.
        _, (width, height), _ = cv2.minAreaRect(contour)
        if area / max(1.0, width * height) < WOOD_MIN_FILL:
            continue
        mask = np.zeros(foreground.shape, np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
        pixels = hsv[mask > 0]
        if np.median(pixels[:, 1]) > WOOD_MAX_SATURATION or np.median(pixels[:, 2]) < WOOD_MIN_VALUE:
            continue
        aspect = max(width, height) / max(1.0, min(width, height))
        x, y, w, h = cv2.boundingRect(contour)
        label = "wooden bar" if aspect >= LOG_ASPECT else "wooden block"
        found.append({"label": label, "confidence": 0.5, "box": [float(x), float(y), float(x + w), float(y + h)], "by": "colour"})
    return found


def merged(model_boxes: list[dict[str, object]], colour_boxes: list[dict[str, object]]) -> list[dict[str, object]]:
    extra = [
        c for c in colour_boxes
        if all(iou(c["box"], m["box"]) < SAME_OBJECT_IOU for m in model_boxes)  # type: ignore[arg-type]
    ]
    return model_boxes + extra


def detect_forever(model: YOLOE, names: list[str], device: str) -> None:
    # INVARIANT: The loop outlives any one bad frame, or detection silently stops.
    while True:
        try:
            detect_frames(model, names, device)
        except Exception as error:  # noqa: BLE001
            print(f"detector error, restarting the loop: {type(error).__name__}: {error}", flush=True)
            time.sleep(0.1)


def detect_frames(model: YOLOE, names: list[str], device: str) -> None:
    last_mtime = 0.0
    fps = 0.0
    tracker = Tracker()
    frames = 0
    found: list[dict[str, object]] = []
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
        data = FRAME.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None:
            # WHY: ffmpeg may be mid-write; the next frame is a few ms away.
            continue
        started = time.monotonic()
        if frames % MODEL_EVERY_FRAMES == 0:
            result = model.predict(image, conf=CONFIDENCE, imgsz=IMAGE_SIZE, device=device, verbose=False)[0]
            found = [
                {"label": names[int(box.cls)], "confidence": round(float(box.conf), 3), "box": [round(v, 1) for v in box.xyxy[0].tolist()], "by": "yoloe"}
                for box in (result.boxes if result.boxes is not None else [])
            ]
        frames += 1
        detections = tracker.update(merged(found, wood_on_table(image)), now=mtime)
        elapsed = time.monotonic() - started
        fps = FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) * (1 / max(elapsed, 1e-3))
        height, width = image.shape[:2]
        with LOCK:
            seq = int(LATEST["seq"]) + 1  # type: ignore[call-overload]
            FRAME_BYTES[seq] = data
            for stale in [k for k in FRAME_BYTES if k <= seq - KEPT_FRAMES]:
                del FRAME_BYTES[stale]
            LATEST.update(seq=seq, frame_at=mtime, detected_at=time.time(), width=width, height=height, fps=round(fps, 1), detections=detections)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/detections":
            with LOCK:
                body = json.dumps(LATEST).encode()
            self.send(HTTPStatus.OK, body, "application/json")
        elif url.path == "/frame":
            # WHY: The page draws boxes on the exact frame they were found in.
            seq = int(parse_qs(url.query).get("seq", ["0"])[0])
            with LOCK:
                data = FRAME_BYTES.get(seq)
            if data is None:
                self.send(HTTPStatus.GONE, b"", "text/plain")
            else:
                self.send(HTTPStatus.OK, data, "image/jpeg")
        else:
            self.send(HTTPStatus.NOT_FOUND, b"", "text/plain")


def main() -> None:
    argparse.ArgumentParser(description="Table object detections for the console").parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, names = prompted_model(device)
    threading.Thread(target=detect_forever, args=(model, names, device), daemon=True).start()
    print(f"Detector on http://{ADDRESS[0]}:{ADDRESS[1]}/detections ({device}, visual prompts {names})", flush=True)
    ThreadingHTTPServer(ADDRESS, Handler).serve_forever()


if __name__ == "__main__":
    main()
