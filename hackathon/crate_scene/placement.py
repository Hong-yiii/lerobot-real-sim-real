import math
from dataclasses import dataclass

import numpy as np

from .layout import BlocksSpec, CratePose, Layout

ATTEMPTS_PER_BLOCK = 10_000


class PlacementImpossible(RuntimeError):
    pass


@dataclass(frozen=True)
class BlockPlacement:
    name: str
    size_meters: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    x: float
    y: float
    z: float
    yaw_radians: float
    roll_radians: float = 0.0
    mass_kg: float | None = None

    @property
    def quaternion(self) -> list[float]:
        cy, sy = math.cos(self.yaw_radians / 2), math.sin(self.yaw_radians / 2)
        cr, sr = math.cos(self.roll_radians / 2), math.sin(self.roll_radians / 2)
        return [cy * cr, cy * sr, sy * sr, sy * cr]


def footprint_radius(size_meters: tuple[float, float, float]) -> float:
    return math.hypot(size_meters[0], size_meters[1]) / 2


def _clear_of_crate(
    x: float, y: float, radius: float, crate: CratePose, clearance: float
) -> bool:
    dx, dy = x - crate.x, y - crate.y
    c, s = math.cos(-crate.yaw_radians), math.sin(-crate.yaw_radians)
    local_x, local_y = c * dx - s * dy, s * dx + c * dy
    half_x, half_y = crate.half_extents
    return (
        abs(local_x) >= half_x + radius + clearance
        or abs(local_y) >= half_y + radius + clearance
    )


def place_blocks(
    layout: Layout,
    blocks: BlocksSpec,
    rng: np.random.Generator,
    *,
    bar_on_edge: bool = False,
) -> list[BlockPlacement]:
    reach_min, reach_max = blocks.reach_min_cm / 100, blocks.reach_max_cm / 100
    clearance = blocks.clearance_cm / 100
    arms = list(layout.arms.values())
    placed: list[BlockPlacement] = []
    for block in blocks.items:
        x_cm, y_cm, z_cm = block.size_cm
        size = (x_cm / 100, y_cm / 100, z_cm / 100)
        on_edge = bar_on_edge and block.name == "bar"
        radius = footprint_radius(size)
        for _ in range(ATTEMPTS_PER_BLOCK):
            # WHY: Sample uniformly over the reachable annulus of a randomly chosen arm.
            arm = arms[int(rng.integers(len(arms)))]
            distance = math.sqrt(rng.uniform(reach_min**2, reach_max**2))
            bearing = rng.uniform(-math.pi, math.pi)
            x = arm.x + distance * math.cos(bearing)
            y = arm.y + distance * math.sin(bearing)
            yaw = float(rng.uniform(-math.pi, math.pi))
            if any(math.hypot(x - other.x, y - other.y) < reach_min for other in arms):
                continue
            table = layout.table
            if not (
                table.x_min + radius + clearance
                <= x
                <= table.x_max - radius - clearance
                and table.y_min + radius + clearance
                <= y
                <= table.y_max - radius - clearance
            ):
                continue
            if not _clear_of_crate(x, y, radius, layout.crate, clearance):
                continue
            if any(
                math.hypot(x - other.x, y - other.y)
                < radius + footprint_radius(other.size_meters) + clearance
                for other in placed
            ):
                continue
            placed.append(
                BlockPlacement(
                    block.name,
                    size,
                    block.rgba,
                    x,
                    y,
                    size[1 if on_edge else 2] / 2,
                    yaw,
                    math.pi / 2 if on_edge else 0.0,
                    None if block.mass_g is None else block.mass_g / 1000,
                )
            )
            break
        else:
            raise PlacementImpossible(
                f"Could not place {block.name!r}: no free spot on the table, "
                f"between reach_min_cm and reach_max_cm of an arm, clear of the crate and "
                "other blocks. Widen the reach band or reduce clearance_cm in layout.toml."
            )
    return placed
