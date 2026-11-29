import argparse
import fcntl
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from rua_sandbox import ARMS, CRATE_PROFILE, TABLE_PROFILE

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/mujoco_sim"
STATION_BINARY = Path(sys.executable).with_name("rua")
STATION_ADDRESS = re.compile(r"^HTTP on (http://127\.0\.0\.1:[1-9]\d*)$", re.MULTILINE)
SIM_SLOTS = 2
TIMEOUT_STATUS = 124
STOP_TIMEOUT_SECONDS = 8.0
SCENE_OUTCOME_FILE = "scene_outcome.json"
SCENE_PYTHONPATH = os.pathsep.join([str(FIXTURE), str(ROOT / "hackathon")])


@dataclass(frozen=True)
class Scene:
    profile_name: str
    profile: Path
    simulator: list[str]
    state_file: Path | None = None


def prepare_scene(
    name: str,
    work: Path,
    logs: Path,
    seed: int | None,
    *,
    expose_crate_poses: bool = False,
    camera_right_inward_cm: float = 0,
    bar_on_edge: bool = False,
) -> Scene:
    if name == "table":
        return Scene(
            TABLE_PROFILE,
            FIXTURE / "profiles/bimanual.toml",
            [str(FIXTURE / "run.py"), "--socket-directory", str(work)],
        )

    profile = logs / "two-arm-crate.toml"
    shift_arguments = (
        ["--camera-right-inward-cm", str(camera_right_inward_cm)]
        if camera_right_inward_cm
        else []
    )
    with (logs / "layout.log").open("wb") as log:
        subprocess.run(
            [
                sys.executable,
                "-P",
                "-m",
                "crate_scene.profile",
                str(profile),
                *shift_arguments,
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": SCENE_PYTHONPATH},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    seed_arguments = [] if seed is None else ["--seed", str(seed)]
    state_file = work / "scene-state.json" if expose_crate_poses else None
    state_arguments = ["--state-path", str(state_file)] if state_file else []
    # CONSTRAINT: -P keeps the checkout's hebbian_rua source off the import path.
    return Scene(
        CRATE_PROFILE,
        profile,
        [
            "-P",
            "-m",
            "crate_scene.run",
            str(work),
            "--outcome-path",
            str(logs / SCENE_OUTCOME_FILE),
            *seed_arguments,
            *state_arguments,
            *shift_arguments,
            *(["--bar-on-edge"] if bar_on_edge else []),
        ],
        state_file,
    )


@contextmanager
def simulator_slot(limit: int = SIM_SLOTS) -> Generator[int]:
    git_directory = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
        ],
        text=True,
    ).strip()
    lock_dir = Path(git_directory) / "rua-simulator-slots"
    lock_dir.mkdir(exist_ok=True)
    waiting = False
    while True:
        for slot in range(1, limit + 1):
            with (lock_dir / f"{slot}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield slot
                return
        if not waiting:
            print("Waiting for a Rua simulator slot", file=sys.stderr, flush=True)
            waiting = True
        time.sleep(0.2)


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
        # WHY: macOS refuses signals (EPERM, not ESRCH) to a process that is part-way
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
    record_rollout: bool = False,
) -> CandidateRun:
    services: dict[str, subprocess.Popen[bytes]] = {}
    experiment = None
    recording = None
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
        candidate_env.pop("RUA_SCENE_STATE", None)
        state_file = scene.state_file
        if state_file is not None:
            wait_for(
                lambda: state_file if state_file.is_file() else None,
                deadline,
                services,
                "crate object state",
            )
            candidate_env["RUA_SCENE_STATE"] = str(state_file)
        if record_rollout:
            if not shutil.which("ffmpeg"):
                raise RuntimeError("--record-rollout requires ffmpeg on PATH")
            with (logs / "recording.log").open("wb") as log:
                recording = subprocess.Popen(
                    [sys.executable, str(ROOT / "hackathon/record_rollout.py")],
                    env={
                        **candidate_env,
                        "TOKIO_WORKER_THREADS": candidate_env.get(
                            "TOKIO_WORKER_THREADS", "2"
                        ),
                    },
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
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
        if recording is not None:
            stop(recording)
        for process in services.values():
            stop(process)


def write_result(
    logs: Path,
    name: str,
    seed: int | None,
    run: CandidateRun,
    result_path: Path | None,
) -> None:
    # WHY: Written after the simulator has stopped, so its outcome file is final.
    outcome_file = logs / SCENE_OUTCOME_FILE
    result = {
        "scene": name,
        "seed": seed,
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
    if result_path is not None:
        result_path.write_text(text)


def handle_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a candidate in a fresh, isolated bimanual MuJoCo station."
    )
    parser.add_argument(
        "--startup-timeout", type=positive_integer, default=90, metavar="SECONDS"
    )
    parser.add_argument(
        "--sim-slots",
        type=positive_integer,
        default=SIM_SLOTS,
        help="Number of shared simulator slots this launch may use",
    )
    parser.add_argument("--scene", choices=("table", "crate"), default="table")
    parser.add_argument(
        "--seed", type=int, help="Block placement seed for the crate scene"
    )
    parser.add_argument(
        "--camera-right-inward-cm",
        type=float,
        default=0,
        help="Move the base on the right of the external camera toward the other base in the crate scene.",
    )
    parser.add_argument(
        "--record-rollout",
        action="store_true",
        help="Record all three views to rollout.mp4 using ffmpeg.",
    )
    parser.add_argument(
        "--bar-on-edge",
        action="store_true",
        help="Spawn the crate bar on its narrow long face.",
    )
    parser.add_argument("--intent", help="Give the Rua agent a natural-language intent")
    skills = parser.add_mutually_exclusive_group()
    skills.add_argument(
        "--allow-readiness-motion",
        dest="agent_skill",
        action="store_const",
        const="--allow-readiness-motion",
        help="Allow the agent to request the fixed simulated readiness move",
    )
    skills.add_argument(
        "--allow-pick-place",
        dest="agent_skill",
        action="store_const",
        const="--allow-pick-place",
        help="Allow the agent to request the calibrated seed-7 crate transfer",
    )
    skills.add_argument(
        "--allow-airpass",
        dest="agent_skill",
        action="store_const",
        const="--allow-airpass",
        help="Allow the agent to request the bar airpass in the crate scene",
    )
    parser.add_argument(
        "--expose-crate-poses",
        action="store_true",
        help="Give a scripted simulator candidate access to live object poses",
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
    if not STATION_BINARY.is_file():
        parser.error("Run hackathon/setup.sh and launch with the MuJoCo uv project")
    if args.agent_skill == "--allow-pick-place" and (args.scene, args.seed) != (
        "crate",
        7,
    ):
        parser.error("--allow-pick-place requires --scene crate --seed 7")
    if args.agent_skill == "--allow-airpass" and args.scene != "crate":
        parser.error("--allow-airpass requires --scene crate")
    if args.expose_crate_poses and args.scene != "crate":
        parser.error("--expose-crate-poses requires --scene crate")
    if (args.camera_right_inward_cm or args.bar_on_edge) and args.scene != "crate":
        parser.error("Crate layout overrides require --scene crate")
    candidate = args.candidate
    if candidate[:1] == ["--"]:
        candidate = candidate[1:]
    if args.intent is not None:
        if not args.intent.strip() or candidate:
            parser.error(
                "--intent requires a nonempty prompt and cannot be combined with a command"
            )
        if importlib.util.find_spec("mcp") is None or shutil.which("codex") is None:
            parser.error("Install Codex and run with uv --extra agent to use --intent")
        candidate = [sys.executable, str(ROOT / "hackathon/run_agent.py")]
        if args.agent_skill:
            candidate.append(args.agent_skill)
        candidate.extend(["--", args.intent])
    elif args.agent_skill:
        parser.error("Agent skill options require --intent")
    elif not candidate:
        candidate = [sys.executable, str(ROOT / "hackathon/smoke.py")]

    signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        with simulator_slot(args.sim_slots) as slot:
            print(
                f"Rua simulator slot {slot}/{args.sim_slots}",
                file=sys.stderr,
                flush=True,
            )
            return run_in_workspace(
                candidate,
                args.startup_timeout,
                args.scene,
                args.seed,
                args.candidate_timeout,
                args.result_path,
                expose_crate_poses=args.expose_crate_poses
                or args.agent_skill in ("--allow-pick-place", "--allow-airpass"),
                camera_right_inward_cm=args.camera_right_inward_cm,
                bar_on_edge=args.bar_on_edge,
                record_rollout=args.record_rollout,
            )
    except KeyboardInterrupt:
        return 130
    except (OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1


def run_in_workspace(
    candidate: list[str],
    startup_timeout: int,
    name: str,
    seed: int | None,
    candidate_timeout: float | None,
    result_path: Path | None,
    *,
    expose_crate_poses: bool = False,
    camera_right_inward_cm: float = 0,
    bar_on_edge: bool = False,
    record_rollout: bool = False,
) -> int:
    with tempfile.TemporaryDirectory(prefix="rua-", dir="/tmp") as directory:
        work = Path(directory)
        logs = ROOT / "runs/mujoco" / work.name
        logs.mkdir(parents=True)
        try:
            scene = prepare_scene(
                name,
                work,
                logs,
                seed,
                expose_crate_poses=expose_crate_poses,
                camera_right_inward_cm=camera_right_inward_cm,
                bar_on_edge=bar_on_edge,
            )
            run = run_sim(
                candidate,
                startup_timeout,
                work,
                logs,
                scene,
                candidate_timeout,
                record_rollout,
            )
            write_result(logs, name, seed, run, result_path)
            return run.status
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
