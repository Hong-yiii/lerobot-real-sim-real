# WHY: One console for the two-arm table: three cameras, each arm's manual
# controls, agent task and live log, and the BCI band. Each arm keeps its own RUA
# station and viewer agent server; this server proxies them and owns the
# cross-arm safety rules (interlock.py) and the band watchdog (band.py).
#   uv run --project examples/mujoco_sim --locked python hackathon/dual_ui/server.py
#   then open http://127.0.0.1:8800/
import asyncio
import atexit
import json
import re
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from band import Heartbeat, HeartbeatWatchdog, Signal, cue, parse_band_message
from decision import DecisionBoard, DecisionError, ask, new_session
from interlock import Current, motion_refusal, start_refusal
from scene_supervisor import supervise
from stations import ArmLink, fetch, stop_every
from telemetry import arm_reading
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

ADDRESS = ("127.0.0.1", 8800)
# CONSTRAINT: The band laptop connects over the hotspot, so this one listens on
# every interface. It only carries signals; nothing it sends moves an arm.
BAND_ADDRESS = ("0.0.0.0", 8765)
BAND_PATH = "/band"
STATIC = Path(__file__).with_name("static")
RUA_TRACES = Path(__file__).resolve().parents[3] / "rua" / "traces" / "controller"
# ROBOT-SAFETY: Browsers send custom headers only from this page's own origin, so
# another site open in the browser cannot move an arm through this server.
CONSOLE_HEADER = "X-Dual-UI"
WATCHDOG_INTERVAL_SECONDS = 0.1
BAND_HISTORY = 200
REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
INFERENCE_MODES = ("standard", "fast", "ultrafast")
MOTION_COMMANDS = frozenset({"move_to_joints", "set_gripper", "rehome"})
LEASE_FREE_COMMANDS = frozenset({"stop"})
CONSOLE_COMMANDS = frozenset(
    {
        "enable",
        "disable",
        "stop",
        "rehome",
        "clear_fault",
        "approve_recovery",
        "move_to_joints",
        "set_gripper",
    }
)

ARMS: dict[str, dict[str, object]] = {
    "red": {
        "label": "Red arm",
        "side": "left",
        "detail": "Teammate · 5B3E090792 · 5 V",
        "station": "http://127.0.0.1:8794",
        "agent": "http://127.0.0.1:8795",
        "viewer": "http://127.0.0.1:8795/viewer/",
        # CONSTRAINT: Mirrors so101-profiles-5v/profiles/so101.toml; the station refuses outside it.
        "volts": [4.5, 5.5],
        "note": "Enable from a partly unfolded pose: the wrist camera bracket is not in RUA's collision model.",
    },
    "white": {
        "label": "White arm",
        "side": "right",
        "detail": "Hebbian · 5B7B009458 · 12 V",
        "station": "http://127.0.0.1:8792",
        "agent": "http://127.0.0.1:8793",
        "viewer": "http://127.0.0.1:8793/viewer/",
        # CONSTRAINT: Mirrors RUA 0.1.11's bundled so101.toml.
        "volts": [10.0, 13.0],
        "note": "",
    },
}
LINKS = {
    name: ArmLink(str(arm["station"]), str(arm["agent"])) for name, arm in ARMS.items()
}

# WHY: RUA 0.1.11's macOS capture (nokhwa-bindings-macos 0.2.4) aborts on the C922:
# it lists each size several times and nokhwa pairs one entry's frame rate with
# another's format. ffmpeg reads the webcam fine, so the console captures it.
# TODO: Give the scene camera back to the white station once RUA's capture handles it.
SCENE_DEVICE = "C922 Pro Stream Webcam"
SCENE_STALE_AFTER_S = 3.0
SCENE_FRAME = Path(tempfile.gettempdir()) / "dual-ui-scene.jpg"
SCENE_FRAMES_PER_SECOND = 15

DETECTOR = "http://127.0.0.1:8802"
DEFAULT_INSTRUCTION = "Which object should the arm pick up next?"
DECISIONS = DecisionBoard()

# ROBOT-SAFETY: Held across each interlock check and the action it clears, so two
# requests cannot both pass before either takes effect.
MOTION_LOCK = threading.Lock()
# SAFETY: The model key comes only from the environment and is never logged or
# sent to the page; a key typed in the page takes precedence.
SERVER_MODEL_KEY = os.environ.get("OPENAI_API_KEY") or None


class BandHub:
    def __init__(self) -> None:
        self.watchdog = HeartbeatWatchdog()
        self.history: deque[tuple[int, dict[str, object]]] = deque(maxlen=BAND_HISTORY)
        self.clients: set[ServerConnection] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_heartbeat: float | None = None
        self.sequence = 0
        self.lock = threading.Lock()

    def record(self, entry: dict[str, object]) -> None:
        with self.lock:
            self.sequence += 1
            self.history.append(
                (self.sequence, {"seq": self.sequence, "at": time.time(), **entry})
            )

    def receive(self, raw: str | bytes) -> None:
        # INVARIANT: The only way a signal enters the console: a real band message.
        source = "band"
        self.watchdog.heard(time.monotonic())
        try:
            message = parse_band_message(raw)
        except ValueError as error:
            self.record(
                {
                    "kind": "rejected",
                    "source": source,
                    "raw": str(raw)[:300],
                    "error": str(error),
                }
            )
            return
        if isinstance(message, Heartbeat):
            self.last_heartbeat = time.time()
            return
        self.record(
            {"kind": "signal", "source": source, "message": message.model_dump()}
        )
        if isinstance(message, Signal) and message.type == "gaze" and message.choice_id:
            DECISIONS.answer(message.choice_id, source, message.confidence)

    def status(self, after: int) -> dict[str, object]:
        with self.lock:
            entries = [entry for seq, entry in self.history if seq > after]
        return {
            "connected": len(self.clients),
            "silence_seconds": self.watchdog.silence_seconds(time.monotonic()),
            "timeout_seconds": self.watchdog.timeout_seconds,
            "last_heartbeat": self.last_heartbeat,
            "entries": entries,
        }

    def send_cue(self, choice_id: str) -> int:
        loop = self.loop
        clients = list(self.clients)
        if loop is None or not clients:
            return 0
        text = cue(choice_id)
        for client in clients:
            asyncio.run_coroutine_threadsafe(client.send(text), loop)
        self.record({"kind": "cue", "source": "console", "message": json.loads(text)})
        return len(clients)


BAND = BandHub()


def stop_all(reason: str) -> list[dict[str, object]]:
    results = stop_every(LINKS)
    BAND.record(
        {"kind": "stop", "source": "console", "reason": reason, "results": results}
    )
    return results


async def band_connection(connection: ServerConnection) -> None:
    if connection.request is None or connection.request.path != BAND_PATH:
        await connection.close(code=1008, reason=f"Connect to {BAND_PATH}")
        return
    peer = str(connection.remote_address)
    BAND.clients.add(connection)
    BAND.watchdog.connected(time.monotonic())
    BAND.record({"kind": "connected", "source": "band", "peer": peer})
    # WHY: A band that (re)connects mid-question still gets every open cue, so it can answer.
    for choice_id in DECISIONS.waiting_choices():
        await connection.send(cue(choice_id))
        BAND.record({"kind": "cue", "source": "console", "message": {"type": "cue", "choice_id": choice_id, "resent_to": peer}})
    try:
        async for raw in connection:
            BAND.receive(raw)
    except ConnectionClosed:
        pass
    finally:
        BAND.clients.discard(connection)
        BAND.record({"kind": "disconnected", "source": "band", "peer": peer})


async def band_server() -> None:
    BAND.loop = asyncio.get_running_loop()
    async with serve(band_connection, *BAND_ADDRESS) as server:
        await server.serve_forever()


def watch_band() -> None:
    # ROBOT-SAFETY: The watchdog loop must outlive any error, or the heartbeat rule silently ends.
    while True:
        try:
            if BAND.watchdog.should_stop(time.monotonic()):
                stop_all(
                    f"No band heartbeat for over {BAND.watchdog.timeout_seconds:.0f} s"
                )
        except Exception as error:
            BAND.record(
                {
                    "kind": "rejected",
                    "source": "console",
                    "error": f"Watchdog error: {error}",
                }
            )
        time.sleep(WATCHDOG_INTERVAL_SECONDS)


def start_scene_capture() -> subprocess.Popen[bytes]:
    capture = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-framerate",
            "30",
            "-video_size",
            "1280x720",
            "-i",
            SCENE_DEVICE,
            "-vf",
            f"fps={SCENE_FRAMES_PER_SECOND}",
            "-q:v",
            "4",
            "-update",
            "1",
            "-y",
            str(SCENE_FRAME),
        ],
        stdin=subprocess.DEVNULL,
    )
    atexit.register(capture.terminate)
    return capture


def lan_addresses() -> list[str]:
    # WHY: The band laptop may join any network this Mac is on (hotspot, venue Wi-Fi,
    # wired), so the page lists every IPv4 address the band can reach.
    try:
        listing = subprocess.run(["ifconfig"], capture_output=True, text=True, check=False).stdout
    except OSError:
        return []
    found = re.findall(r"inet (\d+\.\d+\.\d+\.\d+)", listing)
    return [address for address in found if not address.startswith("127.")]


def first_arm(state: dict[str, object] | None) -> dict[str, object] | None:
    arms = state.get("arms") if state else None
    return (
        arms[0]
        if isinstance(arms, list) and arms and isinstance(arms[0], dict)
        else None
    )


def arm_snapshot(name: str) -> dict[str, object]:
    link = LINKS[name]
    state = link.state()
    arm_state = first_arm(state)
    joints = arm_state.get("measured_joints") if arm_state else None
    return {
        "reachable": state is not None,
        "joint_names": state.get("joint_names") if state else None,
        "lease": state.get("lease") if state else None,
        "arm": arm_state,
        "console_holds_lease": link.holds_lease(),
        "run": link.current_run() if state is not None else None,
        "telemetry": arm_reading(
            RUA_TRACES, joints if isinstance(joints, list) else None
        ),
    }


def modes_and_runs() -> tuple[dict[str, str | None], dict[str, Current]]:
    modes: dict[str, str | None] = {}
    runs: dict[str, Current] = {}
    for name, link in LINKS.items():
        arm_state = first_arm(link.state())
        mode = arm_state.get("mode") if arm_state else None
        modes[name] = mode if isinstance(mode, str) else None
        runs[name] = link.current_run()
    return modes, runs


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status: int, payload: object) -> None:
        self.reply(status, json.dumps(payload).encode(), "application/json")

    def body(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        parsed = json.loads(self.rfile.read(length) or b"{}")
        return parsed if isinstance(parsed, dict) else {}

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        parts = url.path.strip("/").split("/")
        arm = (
            parts[2]
            if len(parts) > 2 and parts[:2] == ["api", "arm"] and parts[2] in ARMS
            else None
        )
        if url.path == "/":
            self.static("index.html")
        elif parts[0] == "static" and len(parts) == 2:
            self.static(parts[1])
        elif url.path == "/api/config":
            self.reply_json(HTTPStatus.OK, self.config())
        elif url.path == "/api/providers":
            reply = fetch(f"{LINKS['white'].agent}/api/model-providers")
            self.reply(reply.status, reply.body, "application/json")
        elif url.path == "/api/detections":
            reply = fetch(f"{DETECTOR}/detections")
            self.reply(reply.status, reply.body, "application/json")
        elif url.path == "/api/detections/frame":
            reply = fetch(f"{DETECTOR}/frame?{url.query}")
            self.reply(reply.status, reply.body, reply.content_type or "image/jpeg")
        elif url.path == "/api/decision":
            session = DECISIONS.session
            if session is not None:
                self.reply_json(HTTPStatus.OK, session.to_json())
            elif DECISIONS.thinking is not None:
                self.reply_json(HTTPStatus.OK, {"status": "thinking", "instruction": DECISIONS.thinking})
            else:
                self.reply_json(HTTPStatus.OK, None)
        elif url.path == "/api/band":
            after = int(parse_qs(url.query).get("after", ["0"])[0])
            self.reply_json(HTTPStatus.OK, BAND.status(after))
        elif parts[0] == "camera" and len(parts) == 2:
            self.camera(parts[1])
        elif arm and parts[3:] == ["state"]:
            self.reply_json(HTTPStatus.OK, arm_snapshot(arm))
        elif arm and parts[3:] == ["events"]:
            self.stream(f"{LINKS[arm].station}/events")
        elif arm and len(parts) == 6 and parts[3] == "runs" and parts[5] == "events":
            self.stream(f"{LINKS[arm].agent}/api/runs/{parts[4]}/events")
        else:
            self.reply_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})

    def do_POST(self) -> None:
        parts = urlsplit(self.path).path.strip("/").split("/")
        if self.headers.get(CONSOLE_HEADER) != "1":
            self.reply_json(
                HTTPStatus.FORBIDDEN, {"detail": "Use the table console page."}
            )
            return
        body = self.body()
        if parts == ["api", "stop-all"]:
            self.reply_json(HTTPStatus.OK, stop_all("STOP pressed in the console"))
        elif parts == ["api", "band", "cue"]:
            sent = BAND.send_cue(str(body.get("choice_id", "")))
            status = HTTPStatus.OK if sent else HTTPStatus.CONFLICT
            self.reply_json(
                status,
                {"sent_to": sent, "detail": None if sent else "No band connected."},
            )
        elif parts == ["api", "decision", "ask"]:
            self.decide(str(body.get("instruction") or DEFAULT_INSTRUCTION))
        elif len(parts) == 4 and parts[:2] == ["api", "arm"] and parts[2] in ARMS:
            self.arm_action(parts[2], parts[3], body)
        else:
            self.reply_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})

    def decide(self, instruction: str) -> None:
        DECISIONS.clear(instruction)
        try:
            self.ask_model(instruction)
        finally:
            if DECISIONS.session is None:
                DECISIONS.fail()

    def ask_model(self, instruction: str) -> None:
        key = self.headers.get("X-Model-Api-Key") or SERVER_MODEL_KEY
        if not key:
            self.reply_json(HTTPStatus.CONFLICT, {"detail": "No OpenAI key: start the console with OPENAI_API_KEY."})
            return
        found = fetch(f"{DETECTOR}/detections")
        snapshot = found.json()
        if found.status != HTTPStatus.OK or not isinstance(snapshot, dict):
            self.reply_json(HTTPStatus.BAD_GATEWAY, {"detail": "The detector is not running on :8802."})
            return
        detections = snapshot.get("detections")
        if not SCENE_FRAME.exists() or not isinstance(detections, list):
            self.reply_json(HTTPStatus.SERVICE_UNAVAILABLE, {"detail": "No webcam frame yet."})
            return
        try:
            size = (int(snapshot.get("width") or 1280), int(snapshot.get("height") or 720))
            question, options = ask(SCENE_FRAME.read_bytes(), detections, instruction, key, size)
        except DecisionError as error:
            self.reply_json(HTTPStatus.BAD_GATEWAY, {"detail": str(error)})
            return
        session = new_session(question, options, instruction)
        DECISIONS.start(session)
        BAND.record({"kind": "cue", "source": "console", "message": {"choice_id": f"{len(options)} options: {question}"}})
        for option in options:
            BAND.send_cue(option.choice_id)
        self.reply_json(HTTPStatus.OK, session.to_json())

    def arm_action(self, arm: str, action: str, body: dict[str, object]) -> None:
        link = LINKS[arm]
        if action == "lease":
            reply = link.take_lease() if body.get("take") else link.release_lease()
            if reply is None:
                self.reply_json(HTTPStatus.OK, {"released": False})
            else:
                self.reply(reply.status, reply.body or b"{}", "application/json")
        elif action == "command":
            self.arm_command(arm, link, body)
        elif action == "run":
            self.start_run(arm, link, body)
        elif action == "stop":
            self.reply_json(HTTPStatus.OK, link.stop())
        else:
            self.reply_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})

    def arm_command(self, arm: str, link: ArmLink, command: dict[str, object]) -> None:
        kind = command.get("kind")
        if kind not in CONSOLE_COMMANDS:
            self.reply_json(
                HTTPStatus.BAD_REQUEST, {"detail": f"Unknown command {kind!r}."}
            )
            return
        if kind not in LEASE_FREE_COMMANDS and not link.holds_lease():
            self.reply_json(
                HTTPStatus.CONFLICT, {"detail": "Take control of this arm first."}
            )
            return
        with MOTION_LOCK:
            if kind in MOTION_COMMANDS:
                modes, runs = modes_and_runs()
                refusal = motion_refusal(arm, runs, modes)
                if refusal is not None:
                    self.reply_json(HTTPStatus.CONFLICT, {"detail": refusal})
                    return
            reply = link.command(command)
        self.reply(reply.status, reply.body or b"{}", "application/json")

    def start_run(self, arm: str, link: ArmLink, body: dict[str, object]) -> None:
        request: dict[str, object] = {
            "arm": "arm",
            "task": str(body.get("task", "")).strip(),
            "cameras": ["wrist"],
            "settings": {
                "provider": body.get("provider"),
                "model": body.get("model"),
                "reasoningEffort": body.get("reasoningEffort"),
                "inferenceMode": body.get("inferenceMode"),
            },
        }
        with MOTION_LOCK:
            modes, runs = modes_and_runs()
            refusal = start_refusal(arm, runs, modes)
            if refusal is not None:
                self.reply_json(HTTPStatus.CONFLICT, {"detail": refusal})
                return
            # WHY: The agent takes the station lease itself, so the console hands it back first.
            link.release_lease()
            reply = link.start_run(
                request, self.headers.get("X-Model-Api-Key") or SERVER_MODEL_KEY
            )
        self.reply(reply.status, reply.body or b"{}", "application/json")

    def config(self) -> dict[str, object]:
        arms = {
            name: {
                key: value
                for key, value in arm.items()
                if key not in ("station", "agent")
            }
            for name, arm in ARMS.items()
        }
        return {
            "arms": arms,
            "reasoning_efforts": REASONING_EFFORTS,
            "inference_modes": INFERENCE_MODES,
            "lan_ips": lan_addresses(),
            "band": {
                "port": BAND_ADDRESS[1],
                "path": BAND_PATH,
                "timeout_seconds": BAND.watchdog.timeout_seconds,
            },
        }

    def static(self, name: str) -> None:
        path = (STATIC / name).resolve()
        if path.parent != STATIC.resolve() or not path.is_file():
            self.reply_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})
            return
        kinds = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
        self.reply(
            HTTPStatus.OK,
            path.read_bytes(),
            f"{kinds.get(path.suffix, 'text/plain')}; charset=utf-8",
        )

    def camera(self, name: str) -> None:
        if name == "scene":
            if SCENE_FRAME.exists():
                self.reply(HTTPStatus.OK, SCENE_FRAME.read_bytes(), "image/jpeg")
            else:
                self.reply(HTTPStatus.SERVICE_UNAVAILABLE, b"", "text/plain")
            return
        arm = name.removesuffix("-wrist")
        if arm not in LINKS:
            self.reply_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})
            return
        reply = fetch(f"{LINKS[arm].station}/cameras/wrist")
        self.reply(reply.status, reply.body, reply.content_type or "image/jpeg")

    def stream(self, url: str) -> None:
        try:
            upstream = urlopen(url)
        except OSError as error:
            self.reply_json(HTTPStatus.BAD_GATEWAY, {"detail": str(error)})
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with upstream:
                for line in upstream:
                    self.wfile.write(line)
                    if line in (b"\n", b"\r\n"):
                        self.wfile.flush()
        except OSError:
            return


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    supervise(start_scene_capture, SCENE_FRAME, SCENE_STALE_AFTER_S)
    threading.Thread(target=lambda: asyncio.run(band_server()), daemon=True).start()
    threading.Thread(target=watch_band, daemon=True).start()
    atexit.register(lambda: [link.release_lease() for link in LINKS.values()])
    print(
        f"Table console on http://{ADDRESS[0]}:{ADDRESS[1]}/ ; band on ws://<this-mac>:{BAND_ADDRESS[1]}{BAND_PATH}",
        flush=True,
    )
    ThreadingHTTPServer(ADDRESS, Handler).serve_forever()


if __name__ == "__main__":
    main()
