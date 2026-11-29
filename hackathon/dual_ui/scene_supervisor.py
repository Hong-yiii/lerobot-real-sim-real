# ROBOT-SAFETY: The webcam is how people and the detector see the table. After a
# USB replug, ffmpeg keeps running on the vanished device and the last frame
# freezes on screen, so the supervisor restarts capture whenever the newest
# frame is stale or ffmpeg has exited.
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

CHECK_INTERVAL_S = 1.0
STARTUP_GRACE_S = 5.0


def capture_needs_restart(*, running: bool, frame_age_s: float | None, stale_after_s: float) -> bool:
    if not running:
        return True
    return frame_age_s is not None and frame_age_s > stale_after_s


def frame_age(frame: Path) -> float | None:
    try:
        return time.time() - frame.stat().st_mtime
    except FileNotFoundError:
        return None


def supervise(start: Callable[[], subprocess.Popen[bytes]], frame: Path, stale_after_s: float) -> None:
    def loop() -> None:
        capture = start()
        started = time.monotonic()
        while True:
            time.sleep(CHECK_INTERVAL_S)
            if time.monotonic() - started < STARTUP_GRACE_S:
                continue
            if capture_needs_restart(
                running=capture.poll() is None, frame_age_s=frame_age(frame), stale_after_s=stale_after_s
            ):
                print(f"Webcam frame stale or capture exited; restarting capture", flush=True)
                capture.terminate()
                try:
                    capture.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    capture.kill()
                capture = start()
                started = time.monotonic()

    threading.Thread(target=loop, daemon=True).start()
