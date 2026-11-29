import asyncio
import io
import json
import os
import signal
import subprocess
import tempfile
import time
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from rua_sandbox import SCENE_CAMERAS, connect_sandbox, sandbox_profile

from hebbian_rua import HttpError
from hebbian_rua.client.station_types import CameraUnavailable

WIDTH, HEIGHT = 480, 384
CAMERA_LABELS = ("External camera", "Left wrist", "Right wrist")
FRAME_PERIOD = 0.4
BACKGROUND = "#17202b"
FOREGROUND = "#f2f6fa"


def read_snapshot(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def last_event(logs: Path) -> str:
    for filename in ("handoff-events.jsonl", "skill-events.jsonl", "tool-calls.jsonl"):
        path = logs / filename
        if path.is_file():
            for entry in reversed(path.read_text().splitlines()):
                try:
                    event = json.loads(entry)
                except json.JSONDecodeError:
                    continue
                return (event.get("step") or event.get("tool") or "Working").replace(
                    "_", " "
                )
    return "Candidate running"


def compose(
    frames: list[bytes | None], state: dict, event: str, result: dict, elapsed: float
) -> Image.Image:
    surface = Image.new("RGB", (2 * WIDTH, 2 * HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(surface)
    font = ImageFont.load_default(size=20)
    for frame, label, (x, y) in zip(
        frames,
        CAMERA_LABELS,
        ((0, 0), (0, HEIGHT), (WIDTH, HEIGHT)),
        strict=True,
    ):
        draw.text((x + 12, y + 2), label, font=font, fill=FOREGROUND)
        if frame is None:
            draw.text((x + 12, y + 60), "Frame unavailable", font=font, fill=FOREGROUND)
        else:
            with Image.open(io.BytesIO(frame)) as camera:
                surface.paste(camera.resize((WIDTH, HEIGHT - 24)), (x, y + 24))
    lines = ["Rua rollout", event.capitalize(), f"{elapsed:.1f} seconds since launch"]
    if "inter_arm_contact_steps" in state:
        lines.append(f"Arm contact steps  {state['inter_arm_contact_steps']}")
    bar = state.get("bodies", {}).get("bar")
    if bar:
        fingers = state.get("fingertip_points_m", {}).get("bar", {})
        lines.extend(
            [
                f"Bar centre above table  {bar['position_m'][2] * 100:.1f} cm",
                f"Right / left fingertip contacts  {sum(f.startswith('right_') for f in fingers)} / {sum(f.startswith('left_') for f in fingers)}",
            ]
        )
    if result:
        lines.append(f"Handoff {result['status']}")
    for row, line in enumerate(lines):
        draw.text((WIDTH + 14, 4 + row * 39), line, font=font, fill=FOREGROUND)
    return surface


async def frames_until_stopped(directory: Path) -> list[tuple[str, float]]:
    logs = Path(os.environ["RUA_RUN_DIR"])
    scene_file = os.environ.get("RUA_SCENE_STATE")
    finished = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, finished.set)
    start = time.monotonic()
    samples = []
    async with connect_sandbox() as station:
        names = SCENE_CAMERAS[sandbox_profile()]

        async def frame(name: str) -> bytes | None:
            try:
                async with asyncio.timeout(1.0):
                    return (await station.camera_jpeg(name)).jpeg
            except (CameraUnavailable, HttpError, TimeoutError):
                return None

        while True:
            stamp = time.monotonic() - start
            frames = list(await asyncio.gather(*(frame(name) for name in names)))
            state = read_snapshot(Path(scene_file)) if scene_file else {}
            result = read_snapshot(logs / "bar-handoff-result.json") or read_snapshot(
                logs / "handoff-result.json"
            )
            image = compose(frames, state, last_event(logs), result, stamp)
            name = f"{len(samples):05d}.jpg"
            image.save(directory / name, quality=84)
            samples.append((name, stamp))
            if finished.is_set():
                break
            try:
                await asyncio.wait_for(finished.wait(), timeout=FRAME_PERIOD)
            except TimeoutError:
                continue
    return samples


def main() -> None:
    logs = Path(os.environ["RUA_RUN_DIR"])
    with tempfile.TemporaryDirectory(prefix="rollout-", dir=logs) as temporary:
        frames = Path(temporary)
        samples = asyncio.run(frames_until_stopped(frames))
        lines = ["ffconcat version 1.0"]
        for (name, start), (_, end) in pairwise(samples):
            lines.extend((f"file '{name}'", f"duration {end - start:.6f}"))
        lines.extend(
            (f"file '{samples[-1][0]}'", "duration 1.0", f"file '{samples[-1][0]}'")
        )
        manifest = frames / "frames.ffconcat"
        manifest.write_text("\n".join(lines) + "\n")
        partial = logs / "rollout.partial.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-f",
                "concat",
                "-i",
                str(manifest),
                "-r",
                "10",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(partial),
            ],
            check=True,
        )
        partial.replace(logs / "rollout.mp4")


if __name__ == "__main__":
    main()
