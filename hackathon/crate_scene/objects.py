import math

import numpy as np
from mujoco_runtime import mujoco
from settings import MujocoSettings

from .layout import CratePose, Layout
from .placement import BlockPlacement

SCENE_CAMERA_NAME = "scene"
# CONSTRAINT: The fixture's floor is at z = 0; the tabletop takes that height instead.
FLOOR_HEIGHT_METERS = -0.75
TABLE_THICKNESS_METERS = 0.03
TABLE_RGBA = (0.93, 0.93, 0.92, 1.0)
CRATE_RGBA = (0.55, 0.17, 0.13, 1.0)
WOOD_DENSITY = 600.0
BOX = mujoco.mjtGeom.mjGEOM_BOX


def _yaw_quaternion(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _look_at_quaternion(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    # CONSTRAINT: MuJoCo cameras look along their local -z with +y up in the image.
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation = np.column_stack([right, up, -forward])
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, rotation.flatten())
    return quaternion


def _add_table(spec: mujoco.MjSpec, layout: Layout) -> None:
    table = layout.table
    spec.worldbody.add_geom(
        name="table",
        type=BOX,
        size=[
            (table.x_max - table.x_min) / 2,
            (table.y_max - table.y_min) / 2,
            TABLE_THICKNESS_METERS / 2,
        ],
        pos=[
            (table.x_max + table.x_min) / 2,
            (table.y_max + table.y_min) / 2,
            -TABLE_THICKNESS_METERS / 2,
        ],
        rgba=TABLE_RGBA,
    )


def _add_crate(spec: mujoco.MjSpec, crate: CratePose) -> None:
    body = spec.worldbody.add_body(
        name="crate",
        pos=[crate.x, crate.y, 0.0],
        quat=_yaw_quaternion(crate.yaw_radians),
    )
    body.add_freejoint(name="crate")
    half_x, half_y = crate.half_extents
    half_h, half_t = crate.height / 2, crate.wall / 2
    panels = {
        "floor": ([half_x, half_y, half_t], [0.0, 0.0, half_t]),
        "wall_near": ([half_t, half_y, half_h], [-(half_x - half_t), 0.0, half_h]),
        "wall_far": ([half_t, half_y, half_h], [half_x - half_t, 0.0, half_h]),
        "wall_left": (
            [half_x - crate.wall, half_t, half_h],
            [0.0, half_y - half_t, half_h],
        ),
        "wall_right": (
            [half_x - crate.wall, half_t, half_h],
            [0.0, -(half_y - half_t), half_h],
        ),
    }
    volumes = {name: float(np.prod(size)) for name, (size, _) in panels.items()}
    total = sum(volumes.values())
    for name, (size, position) in panels.items():
        body.add_geom(
            name=f"crate_{name}",
            type=BOX,
            size=size,
            pos=position,
            rgba=CRATE_RGBA,
            mass=crate.mass * volumes[name] / total,
        )


def _add_block(spec: mujoco.MjSpec, block: BlockPlacement) -> None:
    body = spec.worldbody.add_body(
        name=block.name,
        pos=[block.x, block.y, block.z],
        quat=block.quaternion,
    )
    body.add_freejoint(name=block.name)
    body.add_geom(
        name=block.name,
        type=BOX,
        size=[side / 2 for side in block.size_meters],
        rgba=block.rgba,
        density=(
            WOOD_DENSITY
            if block.mass_kg is None
            else block.mass_kg / math.prod(block.size_meters)
        ),
    )


def add_scene_objects(
    spec: mujoco.MjSpec, layout: Layout, blocks: list[BlockPlacement]
) -> None:
    _add_table(spec, layout)
    _add_crate(spec, layout.crate)
    for block in blocks:
        _add_block(spec, block)
    camera = layout.camera
    position = np.array(camera.position)
    spec.worldbody.add_camera(
        name=SCENE_CAMERA_NAME,
        pos=camera.position,
        quat=_look_at_quaternion(position, np.array(camera.target)).tolist(),
        fovy=camera.field_of_view_degrees,
    )


def scene_environment(layout: Layout, blocks: list[BlockPlacement]) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(MujocoSettings().environment))
    floor = spec.geom("floor")
    if floor is None:
        raise ValueError("The MuJoCo environment must have a floor geometry")
    floor.pos = [0.0, 0.0, FLOOR_HEIGHT_METERS]
    add_scene_objects(spec, layout, blocks)
    return spec
