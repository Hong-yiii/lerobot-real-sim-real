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
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/mujoco_sim"
STATION_BINARY = Path(sys.executable).with_name("rua")
STATION_ADDRESS = re.compile(r"^HTTP on (http://127\.0\.0\.1:[1-9]\d*)$", re.MULTILINE)
ARMS = ("left", "right")
TIMEOUT_STATUS = 124
STOP_TIMEOUT_SECONDS = 8.0


@dataclass(frozen=True)
class Scene:
    profile_name: str
    profile: Path
    simulator: list[str]


def table_scene(work: Path, logs: Path, seed: int | None) -> Scene:
    return Scene(
        "so101-bimanual-mujoco",
        FIXTURE / "profiles/bimanual.toml",
        [str(FIXTURE / "run.py"), "--socket-directory", str(work)],
    )


def crate_scene(work: Path, logs: Path, seed: int | None) -> Scene:
    # The profile is regenerated from hackathon/crate_scene/layout.toml for every run.
    profile = logs / "two-arm-crate.toml"
    subprocess.run(
        [sys.executable, "-P", "-m", "crate_scene.profile", str(profile)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": SCENE_PYTHONPATH},
        check=True,
    )
    seed_arguments = [] if seed is None else ["--seed", str(seed)]
    return Scene(
        "so101-two-arm-crate-mujoco",
        profile,
        # -P keeps the checkout root off sys.path: its hebbian_rua source would
        # shadow the installed package.
        [
            "-P",
            "-m",
            "crate_scene.run",
            str(work),
            "--outcome-path",
            str(logs / SCENE_OUTCOME_FILE),
            *seed_arguments,
        ],
    )


SCENE_OUTCOME_FILE = "scene_outcome.json"
SCENE_PYTHONPATH = os.pathsep.join([str(FIXTURE), str(ROOT / "hackathon")])
SCENES = {"table": table_scene, "crate": crate_scene}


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
    except ProcessLookupError:
        pass
    except PermissionError as refused:
        # macOS refuses signals (EPERM, not ESRCH) to a process that is part-way
        # through exiting, such as the simulator after the station has stopped.
        # Only a process that then fails to exit is an error.
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as timeout:
            raise refused from timeout
        return
    try:
        process.wait(timeout=STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@dataclass(frozen=True)
class CandidateRun:
    status: int
    timed_out: bool
    seconds: float


def run_sim(
    candidate: list[str],
    startup_timeout: float,
    work: Path,
    logs: Path,
    scene: Scene,
    candidate_timeout: float | None,
) -> CandidateRun:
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
                    str(scene.profile),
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
        sim_env = {**station_env, "PYTHONPATH": SCENE_PYTHONPATH}
        if sys.platform == "linux":
            sim_env.setdefault("MUJOCO_GL", "egl")
            sim_env["PYOPENGL_PLATFORM"] = sim_env["MUJOCO_GL"]
        with (logs / "mujoco.log").open("wb") as log:
            services["MuJoCo"] = subprocess.Popen(
                [sys.executable, *scene.simulator],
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
            if state.get("robot") == scene.profile_name and measured == set(ARMS):
                return True
            return None

        wait_for(ready, deadline, services, "measured feedback from both arms")
        print(f"Rua station {server}\nLogs {logs}", file=sys.stderr, flush=True)
        candidate_env = {
            **os.environ,
            "HEBBIAN_STATION_URL": server,
            "HEBBIAN_MEDIA_SERVER": server,
            "RUA_RUN_DIR": str(logs),
            "RUA_SCENE": scene.profile_name,
        }
        experiment = subprocess.Popen(
            candidate, env=candidate_env, start_new_session=True
        )
        started = time.monotonic()
        timed_out = False
        while experiment.poll() is None:
            check_processes(services)
            if (
                candidate_timeout is not None
                and time.monotonic() - started > candidate_timeout
            ):
                timed_out = True
                stop(experiment)
                break
            time.sleep(0.1)
        check_processes(services)
        status = experiment.wait()
        return CandidateRun(
            status=TIMEOUT_STATUS
            if timed_out
            else (status if status >= 0 else 128 - status),
            timed_out=timed_out,
            seconds=round(time.monotonic() - started, 2),
        )
    finally:
        if experiment is not None:
            stop(experiment)
        for process in services.values():
            stop(process)


def write_result(logs: Path, args: argparse.Namespace, run: CandidateRun) -> None:
    # Written after the simulator has stopped, so its outcome file is final.
    outcome_file = logs / SCENE_OUTCOME_FILE
    result = {
        "scene": args.scene,
        "seed": args.seed,
        "logs": str(logs),
        "candidate_status": run.status,
        "timed_out": run.timed_out,
        "candidate_seconds": run.seconds,
        "scene_outcome": json.loads(outcome_file.read_text())
        if outcome_file.is_file()
        else None,
    }
    text = json.dumps(result, indent=1)
    (logs / "result.json").write_text(text)
    if args.result_path is not None:
        args.result_path.write_text(text)


def handle_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a candidate in a fresh, isolated bimanual MuJoCo station."
    )
    parser.add_argument("--startup-timeout", type=int, default=90, metavar="SECONDS")
    parser.add_argument(
        "--scene",
        choices=sorted(SCENES),
        default="table",
        help="table: arms only (default). crate: the real table's crate, blocks and camera.",
    )
    parser.add_argument(
        "--seed", type=int, help="Crate scene block placement (printed in mujoco.log)."
    )
    parser.add_argument(
        "--candidate-timeout",
        type=float,
        metavar="SECONDS",
        help="Stop the candidate after this long; the run exits 124.",
    )
    parser.add_argument(
        "--result-path",
        type=Path,
        help="Also write the run's result JSON here (it is always in the run's logs).",
    )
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
            scene = SCENES[args.scene](work, logs, args.seed)
            run = run_sim(
                candidate,
                args.startup_timeout,
                work,
                logs,
                scene,
                args.candidate_timeout,
            )
            write_result(logs, args, run)
            return run.status
        except KeyboardInterrupt:
            return 130
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.CalledProcessError,
        ) as error:
            print(f"{error}\nLogs {logs}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
