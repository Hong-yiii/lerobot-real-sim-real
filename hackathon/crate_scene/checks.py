"""Builds the crate scene with the fixture's arms and checks it against the real table."""

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from arm_config import ArmConfig
from mujoco_runtime import mujoco
from scene import build_scene
from settings import MujocoSettings

from .layout import BlocksSpec, Layout
from .objects import scene_environment
from .placement import BlockPlacement, PlacementImpossible, place_blocks

# The station's base poses come from the generated profile; a stale profile would put
# the simulated arms somewhere other than layout.toml says.
BASE_POSE_TOLERANCE_METERS = 1e-6
# Gap kept between the arms (in their starting pose) and the crate or any block.
ARM_CLEARANCE_METERS = 0.02
CLEAR_SCENE_ATTEMPTS = 500


class CrateTooCloseToArm(RuntimeError):
    pass


def check_arms_match_layout(configs: dict[str, ArmConfig], layout: Layout) -> None:
    if set(configs) != set(layout.arms):
        raise ValueError(
            f"Station arms {sorted(configs)} differ from layout arms {sorted(layout.arms)}. "
            "Start the station with the profile generated from layout.toml."
        )
    for arm, config in configs.items():
        expected = layout.arms[arm]
        base = config.base_pose
        if base is None or (
            math.dist(base.position_meters[:2], (expected.x, expected.y))
            > BASE_POSE_TOLERANCE_METERS
            or abs(base.yaw_radians - expected.yaw_radians) > BASE_POSE_TOLERANCE_METERS
        ):
            raise ValueError(
                f"{arm}: the station's base pose does not match layout.toml. "
                "Restart with the profile generated from layout.toml."
            )


def _geoms_of(model: mujoco.MjModel, belongs: Callable[[str], bool]) -> list[int]:
    return [
        geom
        for geom in range(model.ngeom)
        if belongs(model.body(int(model.geom_bodyid[geom])).name)
    ]


def arm_clearance_violations(
    model: mujoco.MjModel, data: mujoco.MjData, arms: list[str], objects: list[str]
) -> list[tuple[str, str]]:
    """(arm, object) pairs closer than ARM_CLEARANCE_METERS, using MuJoCo's own geometry."""
    mujoco.mj_forward(model, data)
    fromto = np.zeros(6)
    violations = []
    for arm in arms:
        arm_geoms = _geoms_of(model, lambda body, arm=arm: body.startswith(f"{arm}_"))
        for name in objects:
            object_geoms = _geoms_of(model, lambda body, name=name: body == name)
            if any(
                mujoco.mj_geomDistance(model, data, a, b, ARM_CLEARANCE_METERS, fromto)
                < ARM_CLEARANCE_METERS
                for a in arm_geoms
                for b in object_geoms
            ):
                violations.append((arm, name))
    return violations


def move_blocks(
    model: mujoco.MjModel, data: mujoco.MjData, placements: list[BlockPlacement]
) -> None:
    for block in placements:
        joint = model.joint(block.name)
        address, velocity = int(joint.qposadr[0]), int(joint.dofadr[0])
        half_yaw = block.yaw_radians / 2
        data.qpos[address : address + 7] = [
            block.x,
            block.y,
            block.z,
            math.cos(half_yaw),
            0.0,
            0.0,
            math.sin(half_yaw),
        ]
        data.qvel[velocity : velocity + 6] = 0.0
    mujoco.mj_forward(model, data)


def build_crate_scene(
    configs: dict[str, ArmConfig],
    layout: Layout,
    blocks: BlocksSpec,
    rng: np.random.Generator,
    environment_path: Path,
) -> tuple[mujoco.MjModel, mujoco.MjData, list[BlockPlacement]]:
    """Builds arms, table, crate and blocks, drawing block positions until every block
    is clear of the arms. Writes the tabletop environment to environment_path."""
    check_arms_match_layout(configs, layout)
    placements = place_blocks(layout, blocks, rng)
    spec = scene_environment(layout, placements)
    spec.compile()
    environment_path.write_text(spec.to_xml())
    model, data = build_scene(configs, MujocoSettings(environment=environment_path))
    crate_arms = [
        arm
        for arm, _ in arm_clearance_violations(model, data, list(configs), ["crate"])
    ]
    if crate_arms:
        raise CrateTooCloseToArm(
            f"The crate is within {100 * ARM_CLEARANCE_METERS:.0f} cm of the "
            f"{' and '.join(crate_arms)} arm in its starting pose. Check the crate "
            "distances, size and yaw_degrees in layout.toml against the real table."
        )
    names = [p.name for p in placements]
    for _ in range(CLEAR_SCENE_ATTEMPTS):
        move_blocks(model, data, placements)
        if not arm_clearance_violations(model, data, list(configs), names):
            return model, data, placements
        placements = place_blocks(layout, blocks, rng)
    raise PlacementImpossible(
        f"No block placement in {CLEAR_SCENE_ATTEMPTS} draws kept every block "
        f"{100 * ARM_CLEARANCE_METERS:.0f} cm from the arms. In layout.toml, widen "
        "the reach band or the table edges."
    )
