"""Turns the tape measurements in layout.toml into poses on the tabletop.

World frame: the tabletop is z = 0, the origin is midway between the two arm
bases, +x points from there towards the crate and +y towards the left arm.
"""

import itertools
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

PointName = Literal["left_arm", "right_arm", "crate", "camera"]
POINTS: tuple[PointName, ...] = ("left_arm", "right_arm", "crate", "camera")
ARM_POINTS: dict[str, PointName] = {"left": "left_arm", "right": "right_arm"}
Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]

SOLVER_ITERATIONS = 100
# Below this offset from the line through both arm bases, left and right are undefined.
MINIMUM_CRATE_OFFSET_METERS = 0.01


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Distance(_Strict):
    between: tuple[PointName, PointName]
    cm: Positive


class TableSpec(_Strict):
    behind_arms_cm: Positive
    beside_arms_cm: Positive
    beyond_camera_cm: Positive


class CrateSpec(_Strict):
    length_cm: Positive
    width_cm: Positive
    height_cm: Positive
    wall_cm: Positive
    mass_kg: Positive
    yaw_degrees: float = 0.0


class CameraSpec(_Strict):
    height_cm: Positive
    field_of_view_degrees: Annotated[float, Field(gt=0, lt=180)]
    # "workspace": the tabletop point midway between the arm bases and the crate centre.
    # "crate": the crate centre.
    look_at: Literal["workspace", "crate"] = "workspace"


class ArmSpec(_Strict):
    # 0 faces +x, from the arms towards the crate; positive turns left.
    yaw_degrees: float = 0.0


class BlockSpec(_Strict):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9_]+$")]
    size_cm: tuple[Positive, Positive, Positive]
    rgba: tuple[Fraction, Fraction, Fraction, Fraction]


class BlocksSpec(_Strict):
    reach_min_cm: Positive
    reach_max_cm: Positive
    clearance_cm: Annotated[float, Field(ge=0)]
    items: list[BlockSpec]

    @model_validator(mode="after")
    def _distinct_names(self) -> "BlocksSpec":
        if self.reach_max_cm <= self.reach_min_cm:
            raise ValueError(
                f"reach_max_cm ({self.reach_max_cm}) must exceed reach_min_cm ({self.reach_min_cm})"
            )
        names = [block.name for block in self.items]
        if len(set(names)) != len(names):
            raise ValueError(f"Block names must be distinct: {names}")
        return self


class LayoutFile(_Strict):
    distances: list[Distance]
    table: TableSpec
    crate: CrateSpec
    camera: CameraSpec
    arms: dict[Literal["left", "right"], ArmSpec]
    blocks: BlocksSpec

    @model_validator(mode="after")
    def _every_pair_measured_once(self) -> "LayoutFile":
        measured = [frozenset(d.between) for d in self.distances]
        if any(len(pair) != 2 for pair in measured):
            raise ValueError("A distance must be between two different points")
        required = {frozenset(pair) for pair in itertools.combinations(POINTS, 2)}
        missing = required - set(measured)
        if missing:
            names = ", ".join(" - ".join(sorted(pair)) for pair in missing)
            raise ValueError(
                f"layout.toml is missing the distance between: {names}. "
                "All six pairs of left_arm, right_arm, crate and camera are needed."
            )
        if len(measured) != len(set(measured)):
            raise ValueError("Each pair of points must be measured exactly once")
        if set(self.arms) != set(ARM_POINTS):
            raise ValueError("layout.toml needs [arms.left] and [arms.right]")
        return self


@dataclass(frozen=True)
class ArmPose:
    x: float
    y: float
    yaw_radians: float


@dataclass(frozen=True)
class CratePose:
    x: float
    y: float
    yaw_radians: float
    length: float
    width: float
    height: float
    wall: float
    mass: float

    @property
    def half_extents(self) -> tuple[float, float]:
        """Half footprint along the crate's local x and y. At yaw 0 the long side
        (length) runs along y, so it faces the arms."""
        return self.width / 2, self.length / 2


@dataclass(frozen=True)
class TableBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float


@dataclass(frozen=True)
class CameraPose:
    position: tuple[float, float, float]
    target: tuple[float, float, float]
    field_of_view_degrees: float


@dataclass(frozen=True)
class Layout:
    points: dict[PointName, tuple[float, float]]
    arms: dict[str, ArmPose]
    table: TableBounds
    crate: CratePose
    camera: CameraPose
    # Solved minus measured distance for each measured pair, in centimetres.
    residuals_cm: dict[tuple[PointName, PointName], float]


def load_layout_file(path: Path) -> LayoutFile:
    return LayoutFile.model_validate(tomllib.loads(path.read_text()))


def _initial_guess(distances: np.ndarray) -> np.ndarray:
    # Classical multidimensional scaling: exact for consistent distances.
    count = len(distances)
    centring = np.eye(count) - np.ones((count, count)) / count
    gram = -0.5 * centring @ (distances**2) @ centring
    values, vectors = np.linalg.eigh(gram)
    top = np.argsort(values)[::-1][:2]
    return vectors[:, top] * np.sqrt(np.clip(values[top], 0, None))


def _refine(positions: np.ndarray, distances: np.ndarray) -> np.ndarray:
    # Gauss-Newton on the measured distances; lstsq absorbs the free rigid motion.
    pairs = list(itertools.combinations(range(len(positions)), 2))
    for _ in range(SOLVER_ITERATIONS):
        residuals = np.empty(len(pairs))
        jacobian = np.zeros((len(pairs), positions.size))
        for row, (i, j) in enumerate(pairs):
            offset = positions[i] - positions[j]
            length = max(float(np.linalg.norm(offset)), 1e-12)
            residuals[row] = length - distances[i, j]
            jacobian[row, 2 * i : 2 * i + 2] = offset / length
            jacobian[row, 2 * j : 2 * j + 2] = -offset / length
        step, *_ = np.linalg.lstsq(jacobian, -residuals, rcond=None)
        positions = positions + step.reshape(positions.shape)
        if np.linalg.norm(step) < 1e-12:
            break
    return positions


def _to_world_frame(
    positions: dict[PointName, np.ndarray],
) -> dict[PointName, np.ndarray]:
    arms = positions["right_arm"] - positions["left_arm"]
    to_crate = positions["crate"] - positions["left_arm"]
    crate_offset = abs(arms[0] * to_crate[1] - arms[1] * to_crate[0]) / np.linalg.norm(
        arms
    )
    if crate_offset < MINIMUM_CRATE_OFFSET_METERS:
        raise ValueError(
            "The crate lies on the line through both arm bases, so the arms' left and "
            "right sides are undefined. Check the distances in layout.toml."
        )
    origin = (positions["left_arm"] + positions["right_arm"]) / 2
    forward = positions["crate"] - origin
    angle = math.atan2(forward[1], forward[0])
    rotation = np.array(
        [[math.cos(-angle), -math.sin(-angle)], [math.sin(-angle), math.cos(-angle)]]
    )
    world = {name: rotation @ (p - origin) for name, p in positions.items()}
    if world["left_arm"][1] < world["right_arm"][1]:
        world = {name: p * [1.0, -1.0] for name, p in world.items()}
    return world


def solve_points(
    distances_meters: dict[frozenset[PointName], float],
) -> dict[PointName, np.ndarray]:
    matrix = np.zeros((len(POINTS), len(POINTS)))
    for (i, a), (j, b) in itertools.combinations(enumerate(POINTS), 2):
        matrix[i, j] = matrix[j, i] = distances_meters[frozenset((a, b))]
    solved = _refine(_initial_guess(matrix), matrix)
    return _to_world_frame(dict(zip(POINTS, solved, strict=True)))


def solve_layout(layout: LayoutFile) -> Layout:
    measured = {frozenset(d.between): d.cm / 100 for d in layout.distances}
    points = solve_points(measured)
    crate_xy = points["crate"]
    crate = CratePose(
        x=float(crate_xy[0]),
        y=float(crate_xy[1]),
        yaw_radians=math.radians(layout.crate.yaw_degrees),
        length=layout.crate.length_cm / 100,
        width=layout.crate.width_cm / 100,
        height=layout.crate.height_cm / 100,
        wall=layout.crate.wall_cm / 100,
        mass=layout.crate.mass_kg,
    )
    camera_xy = points["camera"]
    camera = CameraPose(
        position=(
            float(camera_xy[0]),
            float(camera_xy[1]),
            layout.camera.height_cm / 100,
        ),
        target=(
            (crate.x, crate.y, crate.height / 2)
            if layout.camera.look_at == "crate"
            else (crate.x / 2, crate.y / 2, 0.0)
        ),
        field_of_view_degrees=layout.camera.field_of_view_degrees,
    )
    arms = {
        arm: ArmPose(
            x=float(points[point][0]),
            y=float(points[point][1]),
            yaw_radians=math.radians(layout.arms[arm].yaw_degrees),
        )
        for arm, point in ARM_POINTS.items()
    }
    arm_xs = [pose.x for pose in arms.values()]
    arm_ys = [pose.y for pose in arms.values()]
    table = TableBounds(
        x_min=min(arm_xs) - layout.table.behind_arms_cm / 100,
        x_max=camera.position[0] + layout.table.beyond_camera_cm / 100,
        y_min=min(arm_ys) - layout.table.beside_arms_cm / 100,
        y_max=max(arm_ys) + layout.table.beside_arms_cm / 100,
    )
    residuals = {
        tuple(d.between): 100
        * float(np.linalg.norm(points[d.between[0]] - points[d.between[1]]))
        - d.cm
        for d in layout.distances
    }
    return Layout(
        points={name: (float(p[0]), float(p[1])) for name, p in points.items()},
        arms=arms,
        table=table,
        crate=crate,
        camera=camera,
        residuals_cm=residuals,
    )
