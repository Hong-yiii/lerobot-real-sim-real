#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
fixture=examples/mujoco_sim
uv sync --project "$fixture" --locked --python "$(cat .python-version)"

PYTHONPATH="tooling:$fixture" "$fixture/.venv/bin/python" - <<'PY'
from pathlib import Path

from rua_dev.robot_assets import prepare_robot_assets
from so101_model import So101MujocoModelPin, prepare_so101_mujoco_model

prepare_robot_assets(Path.cwd())
print(f"MuJoCo model ready at {prepare_so101_mujoco_model(So101MujocoModelPin.load())}")
PY
