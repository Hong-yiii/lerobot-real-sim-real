from pathlib import Path

import numpy as np
import pytest
from crate_scene.layout import load_layout_file, solve_layout
from crate_scene.objects import SCENE_CAMERA_NAME, scene_environment
from crate_scene.placement import BlockPlacement, place_blocks
from mujoco_runtime import mujoco

LAYOUT_FILE = load_layout_file(Path(__file__).resolve().parents[1] / "layout.toml")
LAYOUT = solve_layout(LAYOUT_FILE)
SETTLE_SECONDS = 1.0


def build_without_arms(seed: int) -> tuple[mujoco.MjModel, list[BlockPlacement]]:
    placements = place_blocks(LAYOUT, LAYOUT_FILE.blocks, np.random.default_rng(seed))
    return scene_environment(LAYOUT, placements).compile(), placements


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_blocks_and_crate_rest_on_the_table(seed: int) -> None:
    model, placements = build_without_arms(seed)
    data = mujoco.MjData(model)

    while data.time < SETTLE_SECONDS:
        mujoco.mj_step(model, data)

    for placement in placements:
        position = data.body(placement.name).xpos
        assert position[:2] == pytest.approx([placement.x, placement.y], abs=0.005)
        assert position[2] == pytest.approx(placement.z, abs=0.003)
    crate = data.body("crate").xpos
    assert crate[:2] == pytest.approx([LAYOUT.crate.x, LAYOUT.crate.y], abs=0.005)
    assert crate[2] == pytest.approx(0.0, abs=0.003)


def test_scene_camera_looks_at_its_configured_target() -> None:
    model, _ = build_without_arms(0)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    camera = data.camera(SCENE_CAMERA_NAME)
    looking = -camera.xmat.reshape(3, 3)[:, 2]
    to_target = np.array(LAYOUT.camera.target) - camera.xpos
    to_target /= np.linalg.norm(to_target)

    assert float(looking @ to_target) == pytest.approx(1.0, abs=1e-6)
