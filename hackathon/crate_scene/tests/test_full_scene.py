import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
from arm_config import ArmConfig
from crate_scene.checks import (
    ARM_CLEARANCE_METERS,
    CrateTooCloseToArm,
    arm_clearance_violations,
    build_crate_scene,
    check_arms_match_layout,
)
from crate_scene.layout import load_layout_file, solve_layout
from mujoco_runtime import mujoco

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_FILE = load_layout_file(ROOT / "layout.toml")
LAYOUT = solve_layout(LAYOUT_FILE)
# hackathon/setup.sh prepares the pinned SO-101 assets the station also ships.
PREPARED_ASSETS = ROOT.parents[1]
SETTLE_SECONDS = 1.0


def station_configs() -> dict[str, ArmConfig]:
    # Resolved arm configs as the station writes them for this layout's profile.
    configs = {}
    for arm in ("left", "right"):
        raw = json.loads((ROOT / f"tests/fixtures/station/{arm}.json").read_text())
        raw["urdf"] = raw["urdf"].replace("INSTALLED", str(PREPARED_ASSETS))
        configs[arm] = ArmConfig.model_validate(raw)
    return configs


CONFIGS = station_configs()


def build(layout, seed: int, directory: Path):
    return build_crate_scene(
        CONFIGS,
        layout,
        LAYOUT_FILE.blocks,
        np.random.default_rng(seed),
        directory / "env.xml",
    )


@pytest.mark.parametrize("seed", range(5))
def test_nothing_touches_the_arms_and_nothing_moves_while_settling(seed, tmp_path):
    model, data, blocks = build(LAYOUT, seed, tmp_path)
    names = ["crate", *(block.name for block in blocks)]
    assert arm_clearance_violations(model, data, list(CONFIGS), names) == []
    start = {name: data.body(name).xpos.copy() for name in names}

    while data.time < SETTLE_SECONDS:
        mujoco.mj_step(model, data)

    for name in names:
        moved = np.linalg.norm(data.body(name).xpos - start[name])
        assert moved < 0.005, f"{name} moved {moved:.3f} m while the arms held still"


def test_crate_on_top_of_an_arm_is_refused_with_advice(tmp_path):
    right = LAYOUT.arms["right"]
    # 12 cm in front of the right arm, where its resting gripper is.
    crate = dataclasses.replace(
        LAYOUT.crate,
        x=right.x + 0.12 * math.cos(right.yaw_radians),
        y=right.y + 0.12 * math.sin(right.yaw_radians),
    )

    with pytest.raises(CrateTooCloseToArm, match="layout.toml"):
        build(dataclasses.replace(LAYOUT, crate=crate), 0, tmp_path)


def test_stale_profile_is_refused():
    moved = dataclasses.replace(LAYOUT.arms["left"], x=LAYOUT.arms["left"].x + 0.05)
    layout = dataclasses.replace(LAYOUT, arms={**LAYOUT.arms, "left": moved})

    with pytest.raises(ValueError, match="left.*layout.toml"):
        check_arms_match_layout(CONFIGS, layout)


def test_clearance_is_a_few_centimetres():
    assert 0.01 <= ARM_CLEARANCE_METERS <= 0.05
