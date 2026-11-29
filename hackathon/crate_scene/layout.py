# CONSTRAINT: World frame (from the table sketch): the tabletop is z = 0 and the origin
# is the table corner by the camera. +x runs along the camera's edge towards the left
# arm's edge; +y runs towards the right arm's edge.
import itertools
import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

PointName = Literal["left_arm", "right_arm", "crate", "camera"]
POINTS: tuple[PointName, ...] = ("left_arm", "right_arm", "crate", "camera")
ArmName = Literal["left", "right"]
ARM_POINTS: dict[ArmName, PointName] = {"left": "left_arm", "right": "right_arm"}
Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]

SOLVER_ITERATIONS = 100
# WHY: Below this offset from the camera-to-right-arm line, the table's sides are undefined.
MINIMUM_LEFT_ARM_OFFSET_METERS = 0.01


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Distance(_Strict):
    between: tuple[PointName, PointName]
    cm: Positive


class TableSpec(_Strict):
    # CONSTRAINT: Angle between the camera-to-right-arm line and the camera's table edge.
    camera_to_right_arm_degrees: Annotated[float, Field(gt=0, lt=90)]
    # CONSTRAINT: How far inside the table edges the arm bases and the camera sit.
    edge_margin_cm: Positive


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
    # CONSTRAINT: "workspace": the tabletop point midway between the arm bases and the crate centre.
    # "crate": the crate centre.
    look_at: Literal["workspace", "crate"] = "workspace"


class ArmSpec(_Strict):
    # CONSTRAINT: Unset, the arm faces straight into the table from its nearest edge.
    # Otherwise zero yaw faces +x and positive turns anticlockwise seen from above.
    yaw_degrees: float | None = None


class BlockSpec(_Strict):
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9_]+$")]
    size_cm: tuple[Positive, Positive, Positive]
    mass_g: Positive | None = None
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
    arms: dict[ArmName, ArmSpec]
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
        # CONSTRAINT: At yaw zero the long side runs along the table's x edge, as in the sketch.
        return self.length / 2, self.width / 2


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
    # CONSTRAINT: Solved minus measured distance for each measured pair, in centimetres.
    residuals_cm: dict[tuple[PointName, PointName], float]


def load_layout_file(path: Path) -> LayoutFile:
    return LayoutFile.model_validate(tomllib.loads(path.read_text()))


def _initial_guess(distances: np.ndarray) -> np.ndarray:
    # WHY: Classical multidimensional scaling: exact for consistent distances.
    count = len(distances)
    centring = np.eye(count) - np.ones((count, count)) / count
    gram = -0.5 * centring @ (distances**2) @ centring
    values, vectors = np.linalg.eigh(gram)
    top = np.argsort(values)[::-1][:2]
    return vectors[:, top] * np.sqrt(np.clip(values[top], 0, None))


def _refine(positions: np.ndarray, distances: np.ndarray) -> np.ndarray:
    # WHY: Gauss-Newton on the measured distances; lstsq absorbs the free rigid motion.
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
    positions: dict[PointName, np.ndarray], camera_to_right_arm: float, margin: float
) -> dict[PointName, np.ndarray]:
    camera = positions["camera"]
    to_right = positions["right_arm"] - camera
    to_left = positions["left_arm"] - camera
    side = to_right[0] * to_left[1] - to_right[1] * to_left[0]
    if abs(side) / np.linalg.norm(to_right) < MINIMUM_LEFT_ARM_OFFSET_METERS:
        raise ValueError(
            "The left arm lies on the line from the camera to the right arm, so the "
            "table's sides are undefined. Check the distances in layout.toml."
        )
    # CONSTRAINT: The sketch has the left arm clockwise of the camera-to-right-arm line.
    mirror = np.array([1.0, -1.0]) if side > 0 else np.array([1.0, 1.0])
    mirrored = {name: (p - camera) * mirror for name, p in positions.items()}
    current = math.atan2(*reversed(mirrored["right_arm"]))
    turn = camera_to_right_arm - current
    rotation = np.array(
        [[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]
    )
    rotated = {name: rotation @ p for name, p in mirrored.items()}
    corner = np.min(list(rotated.values()), axis=0) - margin
    return {name: p - corner for name, p in rotated.items()}


def _table_bounds(points: dict[PointName, np.ndarray], margin: float) -> TableBounds:
    upper = np.max(list(points.values()), axis=0) + margin
    return TableBounds(
        x_min=0.0, x_max=float(upper[0]), y_min=0.0, y_max=float(upper[1])
    )


def _arm_yaw(spec: ArmSpec, base: np.ndarray, table: TableBounds) -> float:
    if spec.yaw_degrees is None:
        return _facing_into_table(float(base[0]), float(base[1]), table)
    return math.radians(spec.yaw_degrees)


def _facing_into_table(x: float, y: float, table: TableBounds) -> float:
    edges = {
        x - table.x_min: 0.0,
        table.x_max - x: math.pi,
        y - table.y_min: math.pi / 2,
        table.y_max - y: -math.pi / 2,
    }
    return edges[min(edges)]


def solve_points(
    distances_meters: dict[frozenset[PointName], float],
    camera_to_right_arm: float,
    margin: float,
) -> dict[PointName, np.ndarray]:
    matrix = np.zeros((len(POINTS), len(POINTS)))
    for (i, a), (j, b) in itertools.combinations(enumerate(POINTS), 2):
        matrix[i, j] = matrix[j, i] = distances_meters[frozenset((a, b))]
    solved = _refine(_initial_guess(matrix), matrix)
    return _to_world_frame(
        dict(zip(POINTS, solved, strict=True)), camera_to_right_arm, margin
    )


def solve_layout(layout: LayoutFile) -> Layout:
    measured = {frozenset(d.between): d.cm / 100 for d in layout.distances}
    margin = layout.table.edge_margin_cm / 100
    points = solve_points(
        measured, math.radians(layout.table.camera_to_right_arm_degrees), margin
    )
    table = _table_bounds(points, margin)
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
            else (
                (points["left_arm"][0] + points["right_arm"][0]) / 4 + crate.x / 2,
                (points["left_arm"][1] + points["right_arm"][1]) / 4 + crate.y / 2,
                0.0,
            )
        ),
        field_of_view_degrees=layout.camera.field_of_view_degrees,
    )
    arms: dict[str, ArmPose] = {
        arm: ArmPose(
            x=float(points[point][0]),
            y=float(points[point][1]),
            yaw_radians=_arm_yaw(layout.arms[arm], points[point], table),
        )
        for arm, point in ARM_POINTS.items()
    }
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


def move_camera_right_arm_inward(layout: Layout, distance_cm: float) -> Layout:
    if distance_cm == 0:
        return layout
    origin = np.array(layout.camera.position)
    forward = np.array(layout.camera.target) - origin
    forward /= np.linalg.norm(forward)
    image_right = np.cross(forward, [0.0, 0.0, 1.0])
    image_x = {}
    for name, arm in layout.arms.items():
        relative = np.array([arm.x, arm.y, 0.0]) - origin
        image_x[name] = float(relative @ image_right / (relative @ forward))
    near, far = sorted(image_x, key=image_x.__getitem__, reverse=True)
    source, destination = layout.arms[near], layout.arms[far]
    gap = math.dist((source.x, source.y), (destination.x, destination.y))
    distance = distance_cm / 100
    if not 0 < distance < gap:
        raise ValueError(
            "The inward move must be positive and shorter than the arm spacing"
        )
    fraction = distance / gap
    x = source.x + fraction * (destination.x - source.x)
    y = source.y + fraction * (destination.y - source.y)
    arm_point: PointName = "left_arm" if near == "left" else "right_arm"
    return replace(
        layout,
        arms={**layout.arms, near: replace(source, x=x, y=y)},
        points={**layout.points, arm_point: (x, y)},
    )
