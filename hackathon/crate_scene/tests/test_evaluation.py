import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from crate_scene.checks import build_crate_scene, move_blocks
from crate_scene.evaluation import OutcomeRecorder, arms_touching, scene_outcome
from crate_scene.placement import BlockPlacement
from mujoco_runtime import mujoco
from test_full_scene import CONFIGS, LAYOUT, LAYOUT_FILE

SETTLE_SECONDS = 1.0


def settled_scene(
    tmp_path: Path, seed: int = 0
) -> tuple[mujoco.MjModel, mujoco.MjData, list[BlockPlacement]]:
    model, data, blocks = build_crate_scene(
        CONFIGS,
        LAYOUT,
        LAYOUT_FILE.blocks,
        np.random.default_rng(seed),
        tmp_path / "env.xml",
    )
    return model, data, blocks


def step(
    model: mujoco.MjModel, data: mujoco.MjData, seconds: float = SETTLE_SECONDS
) -> None:
    end = data.time + seconds
    while data.time < end:
        mujoco.mj_step(model, data)


def test_untouched_blocks_are_not_in_the_crate(tmp_path: Path) -> None:
    model, data, blocks = settled_scene(tmp_path)
    step(model, data)

    outcome = scene_outcome(model, data, LAYOUT, [b.name for b in blocks])

    assert outcome.blocks_in_crate == []
    assert outcome.blocks_off_table == []


def test_blocks_dropped_into_the_crate_count(tmp_path: Path) -> None:
    model, data, blocks = settled_scene(tmp_path)
    crate = LAYOUT.crate
    # WHY: Spread along the crate's long side (x), lying flat and straight.
    dropped = [
        dataclasses.replace(
            block,
            x=crate.x + offset,
            y=crate.y,
            z=0.06,
            yaw_radians=0.0,
        )
        for block, offset in zip(blocks, (-0.085, 0.085, 0.0), strict=True)
    ]
    move_blocks(model, data, dropped)
    step(model, data)

    outcome = scene_outcome(model, data, LAYOUT, [b.name for b in blocks])

    assert sorted(outcome.blocks_in_crate) == sorted(b.name for b in blocks)


def test_block_resting_on_the_crate_rim_is_not_in_it(tmp_path: Path) -> None:
    model, data, blocks = settled_scene(tmp_path)
    half_x, _ = LAYOUT.crate.half_extents
    on_wall = dataclasses.replace(
        blocks[0],
        x=LAYOUT.crate.x - half_x + LAYOUT.crate.wall / 2,
        y=LAYOUT.crate.y,
        z=LAYOUT.crate.height + blocks[0].size_meters[2] / 2,
        yaw_radians=math.pi / 2,
    )
    move_blocks(model, data, [on_wall])

    outcome = scene_outcome(model, data, LAYOUT, [on_wall.name])

    assert outcome.blocks_in_crate == []


def test_block_on_the_floor_is_off_the_table(tmp_path: Path) -> None:
    model, data, blocks = settled_scene(tmp_path)
    fallen = dataclasses.replace(blocks[0], x=LAYOUT.table.x_max + 0.3, y=0.0, z=-0.7)
    move_blocks(model, data, [fallen])
    step(model, data, 0.2)

    outcome = scene_outcome(model, data, LAYOUT, [fallen.name])

    assert outcome.blocks_off_table == [fallen.name]


def two_box_model(gap: float) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    for arm, x in (("left", -gap / 2 - 0.05), ("right", gap / 2 + 0.05)):
        body = spec.worldbody.add_body(name=f"{arm}_link", pos=[x, 0, 0.5])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.05])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_arm_contact_is_detected_only_between_different_arms() -> None:
    assert arms_touching(*two_box_model(gap=-0.01), ["left", "right"])
    assert not arms_touching(*two_box_model(gap=0.05), ["left", "right"])


def test_recorder_counts_contact_steps_and_writes_the_outcome(tmp_path: Path) -> None:
    model, data = two_box_model(gap=-0.01)
    path = tmp_path / "outcome.json"
    recorder = OutcomeRecorder(model, data, LAYOUT, [], ["left", "right"], path, seed=5)

    for _ in range(3):
        recorder.after_step()
    recorder.write()

    written = json.loads(path.read_text())
    assert written["arm_contact_steps"] == 3
    assert written["seed"] == 5
    assert written["blocks_in_crate"] == []
