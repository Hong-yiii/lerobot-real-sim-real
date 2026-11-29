"""Scores the crate scene from simulator ground truth, which candidates never see."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from mujoco_runtime import mujoco

from .layout import Layout

# A block whose centre is this far below the tabletop has fallen off the table.
OFF_TABLE_DEPTH_METERS = 0.05
# How often, in simulated seconds, the outcome file is refreshed during a run.
WRITE_INTERVAL_SECONDS = 0.5


@dataclass(frozen=True)
class SceneOutcome:
    blocks_in_crate: list[str]
    blocks_off_table: list[str]


def _in_crate(data: mujoco.MjData, layout: Layout, name: str) -> bool:
    # Measured in the crate's own frame, so a pushed or turned crate still counts.
    crate = data.body("crate")
    local = crate.xmat.reshape(3, 3).T @ (data.body(name).xpos - crate.xpos)
    half_x, half_y = layout.crate.half_extents
    wall = layout.crate.wall
    return (
        abs(local[0]) < half_x - wall
        and abs(local[1]) < half_y - wall
        and wall < local[2] < layout.crate.height
    )


def scene_outcome(
    model: mujoco.MjModel, data: mujoco.MjData, layout: Layout, blocks: list[str]
) -> SceneOutcome:
    return SceneOutcome(
        blocks_in_crate=[name for name in blocks if _in_crate(data, layout, name)],
        blocks_off_table=[
            name for name in blocks if data.body(name).xpos[2] < -OFF_TABLE_DEPTH_METERS
        ],
    )


def _arm_of(model: mujoco.MjModel, geom: int, arms: list[str]) -> str | None:
    body = model.body(int(model.geom_bodyid[geom])).name
    return next((arm for arm in arms if body.startswith(f"{arm}_")), None)


def arms_touching(model: mujoco.MjModel, data: mujoco.MjData, arms: list[str]) -> bool:
    """Whether any part of one arm is in contact with another arm."""
    for contact in data.contact[: data.ncon]:
        first = _arm_of(model, int(contact.geom1), arms)
        second = _arm_of(model, int(contact.geom2), arms)
        if first is not None and second is not None and first != second:
            return True
    return False


class OutcomeRecorder:
    """Tracks arm-to-arm contact every step and keeps an outcome file current."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        layout: Layout,
        blocks: list[str],
        arms: list[str],
        path: Path,
        seed: int,
    ) -> None:
        self._model, self._data, self._layout = model, data, layout
        self._blocks, self._arms, self._path, self._seed = blocks, arms, path, seed
        self._steps = 0
        self._contact_steps = 0
        self._written_at = float("-inf")

    def after_step(self) -> None:
        self._steps += 1
        if arms_touching(self._model, self._data, self._arms):
            self._contact_steps += 1
        if self._data.time - self._written_at >= WRITE_INTERVAL_SECONDS:
            self.write()

    def write(self) -> None:
        outcome = scene_outcome(self._model, self._data, self._layout, self._blocks)
        payload = {
            "seed": self._seed,
            "sim_seconds": round(float(self._data.time), 3),
            "steps": self._steps,
            "arm_contact_steps": self._contact_steps,
            "blocks": self._blocks,
            "blocks_in_crate": outcome.blocks_in_crate,
            "blocks_off_table": outcome.blocks_off_table,
        }
        partial = self._path.with_suffix(".partial")
        partial.write_text(json.dumps(payload, indent=1))
        os.replace(partial, self._path)
        self._written_at = float(self._data.time)
