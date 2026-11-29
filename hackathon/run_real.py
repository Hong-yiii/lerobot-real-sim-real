# WHY: Runs a crate-scene candidate written for run_sim.py on the real table.
# It sets RUA_TABLE=real so connect_sandbox returns the two real stations (see
# real_table.py), and gives the candidate a fixed scene file: the log and blocks
# must be placed by hand where that file says.
# ROBOT-SAFETY: Defaults to --preview-only, which refuses every motion after
# describing it. Pass --move only with both arms watched and the console open.
#   uv run --project examples/mujoco_sim --locked python hackathon/run_real.py \
#     -- python hackathon/bar_handoff.py --donor-lift 0.107
import os
import subprocess
import sys
import time
from pathlib import Path

import cyclopts
from crate_scene import PROFILE_NAME as CRATE_PROFILE

HERE = Path(__file__).resolve().parent
DEFAULT_SCENE = HERE / "real_scene" / "seed7.json"
command_line = cyclopts.App(help="Run a crate candidate on the real two-arm table.")


@command_line.default
def main(*command: str, scene: Path = DEFAULT_SCENE, move: bool = False) -> None:
    if not command:
        raise SystemExit("Pass the candidate after --, e.g. -- python hackathon/bar_handoff.py")
    run_dir = HERE.parent / "runs" / "real" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "RUA_TABLE": "real",
        "RUA_SCENE": CRATE_PROFILE,
        "RUA_SCENE_STATE": str(scene.resolve()),
        "RUA_RUN_DIR": str(run_dir),
        "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")])),
    }
    if not move:
        env["RUA_REAL_PREVIEW_ONLY"] = "1"
    print(f"Real table run ({'MOVING' if move else 'preview only'}); outputs in {run_dir}", flush=True)
    sys.exit(subprocess.run(command, env=env, check=False).returncode)


if __name__ == "__main__":
    command_line()
