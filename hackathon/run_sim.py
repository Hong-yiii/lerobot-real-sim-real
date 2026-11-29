import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/mujoco_sim"
STATION_BINARY = Path(sys.executable).with_name("rua")
STATION_ADDRESS = re.compile(r"^HTTP on (http://127\.0\.0\.1:[1-9]\d*)$", re.MULTILINE)
PROFILE = "so101-bimanual-mujoco"
ARMS = ("left", "right")


def wait_for[T](
    check: Callable[[], T | None],
    deadline: float,
    processes: dict[str, subprocess.Popen[bytes]],
    description: str,
) -> T:
    while time.monotonic() < deadline:
        check_processes(processes)
        if (result := check()) is not None:
            return result
        time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for {description}")


def check_processes(processes: dict[str, subprocess.Popen[bytes]]) -> None:
    for name, process in processes.items():
        if (status := process.poll()) is not None:
            raise RuntimeError(f"{name} exited with status {status}")


def stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=8)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def run_sim(
    candidate: list[str], startup_timeout: float, work: Path, logs: Path
) -> int:
    services: dict[str, subprocess.Popen[bytes]] = {}
    experiment = None
    station_env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("HEBBIAN_", "LIVEKIT_"))
    }
    deadline = time.monotonic() + startup_timeout

    # CONSTRAINT: Rua forwards cameras to the configured media port, even when it is zero.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        media_port = reservation.getsockname()[1]

    try:
        with (logs / "station.log").open("wb") as log:
            services["Rua"] = subprocess.Popen(
                [
                    str(STATION_BINARY),
                    "serve",
                    "--local-only-no-remote-cameras",
                    "--profile",
                    str(FIXTURE / "profiles/bimanual.toml"),
                    "--work-directory",
                    str(work),
                    "--trace-directory",
                    str(logs / "traces"),
                    "--http-address",
                    "127.0.0.1:0",
                    "--media-address",
                    f"127.0.0.1:{media_port}",
                    "--simulator-connect-seconds",
                    str(startup_timeout),
                ],
                cwd=work,
                env=station_env,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        def station_address() -> str | None:
            match = STATION_ADDRESS.search((logs / "station.log").read_text())
            if match and all((work / f"{arm}.plant.sock").is_socket() for arm in ARMS):
                return match[1]
            return None

        server = wait_for(
            station_address, deadline, services, "station and plant sockets"
        )
        sim_env = station_env.copy()
        if sys.platform == "linux":
            sim_env.setdefault("MUJOCO_GL", "egl")
            sim_env["PYOPENGL_PLATFORM"] = sim_env["MUJOCO_GL"]
        with (logs / "mujoco.log").open("wb") as log:
            services["MuJoCo"] = subprocess.Popen(
                [
                    sys.executable,
                    str(FIXTURE / "run.py"),
                    "--socket-directory",
                    str(work),
                ],
                cwd=ROOT,
                env=sim_env,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        opener = build_opener(ProxyHandler({}))

        def ready() -> bool | None:
            try:
                with opener.open(f"{server}/state", timeout=1) as response:
                    state = json.load(response)
            except (URLError, TimeoutError):
                return None
            measured = {arm["arm"] for arm in state["arms"] if arm["measured_joints"]}
            if state.get("robot") == PROFILE and measured == set(ARMS):
                return True
            return None

        wait_for(ready, deadline, services, "measured feedback from both arms")
        print(f"Rua station {server}\nLogs {logs}", file=sys.stderr, flush=True)
        candidate_env = {
            **os.environ,
            "HEBBIAN_STATION_URL": server,
            "HEBBIAN_MEDIA_SERVER": server,
            "RUA_RUN_DIR": str(logs),
        }
        experiment = subprocess.Popen(
            candidate, env=candidate_env, start_new_session=True
        )
        while experiment.poll() is None:
            check_processes(services)
            time.sleep(0.1)
        check_processes(services)
        status = experiment.wait()
        return status if status >= 0 else 128 - status
    finally:
        if experiment is not None:
            stop(experiment)
        for process in services.values():
            stop(process)


def handle_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a candidate in a fresh, isolated bimanual MuJoCo station."
    )
    parser.add_argument("--startup-timeout", type=int, default=90, metavar="SECONDS")
    parser.add_argument("candidate", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.startup_timeout < 1:
        parser.error("--startup-timeout must be positive")
    if not STATION_BINARY.is_file():
        parser.error("Run hackathon/setup.sh and launch with the MuJoCo uv project")
    candidate = args.candidate
    if candidate[:1] == ["--"]:
        candidate = candidate[1:]
    if not candidate:
        candidate = [sys.executable, str(ROOT / "hackathon/smoke.py")]

    signal.signal(signal.SIGTERM, handle_sigterm)
    with tempfile.TemporaryDirectory(prefix="rua-", dir="/tmp") as directory:
        work = Path(directory)
        logs = ROOT / "runs/mujoco" / work.name
        logs.mkdir(parents=True)
        try:
            return run_sim(candidate, args.startup_timeout, work, logs)
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError, ValueError) as error:
            print(f"{error}\nLogs {logs}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
