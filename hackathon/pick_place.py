import asyncio
import json
import math
import os
from itertools import product
from pathlib import Path

import numpy as np
from crate_scene.layout import load_layout_file
from crate_scene.profile import DEFAULT_LAYOUT
from rua_sandbox import CRATE_PROFILE, connect_sandbox, sandbox_profile

from hebbian_rua.client.contract.station_api import GraspOrientation, PreviewRefused
from hebbian_rua.client.station_client import Arm, LeasedArm
from hebbian_rua.client.station_types import CommandResult

SEED = 7
BLOCK = "cube_a"
ARM = "right"
GRASP = GraspOrientation(approach="down", jaw_yaw_radians=math.pi / 2)


def require_completion(result: CommandResult, step: str) -> None:
    if not result.completed or result.was_limited:
        raise RuntimeError(f"{step}: {result.outcome}: {result.detail}")


class CrateTransfer:
    def __init__(
        self, state_file: Path, events: Path, observer: Arm, arm: LeasedArm
    ) -> None:
        self.state_file = state_file
        self.events = events
        self.observer = observer
        self.arm = arm
        fixture = load_layout_file(DEFAULT_LAYOUT)
        self.half_extents = (
            np.array([fixture.crate.width_cm, fixture.crate.length_cm]) / 200
        )
        self.wall = fixture.crate.wall_cm / 100
        self.rim = fixture.crate.height_cm / 100
        block = next(item for item in fixture.blocks.items if item.name == BLOCK)
        self.corners = np.array(list(product((-1, 1), repeat=3))) * (
            np.array(block.size_cm) / 200
        )

    def sample(self) -> dict:
        sample = json.loads(self.state_file.read_text())
        if sample["seed"] != SEED:
            raise RuntimeError(f"Pick and place requires crate seed {SEED}")
        return sample

    def event(self, step: str, **details: object) -> None:
        sample = self.sample()
        with self.events.open("a") as log:
            print(
                json.dumps(
                    {
                        "step": step,
                        "time_s": sample["time_s"],
                        "block_position_m": sample["bodies"][BLOCK]["position_m"],
                        **details,
                    }
                ),
                file=log,
            )

    async def move(
        self,
        step: str,
        position: list[float],
        orientation: GraspOrientation | None = None,
        *,
        speed: float = 0.7,
    ) -> None:
        self.event(step, target_m=position)
        preview = await self.observer.preview_pose(position, orientation)
        if isinstance(preview, PreviewRefused):
            raise RuntimeError(f"{step}: {preview.detail}")
        outcome = preview.outcome
        if outcome.kind != "projected" or not outcome.within_tolerance:
            raise RuntimeError(f"{step}: Rua could not reach {position}")
        require_completion(
            await self.arm.move_to_joints(outcome.pose.joints, max_joint_speed=speed),
            step,
        )
        await asyncio.sleep(0.25)

    async def grip(self, step: str, opening: float) -> None:
        self.event(step)
        require_completion(await self.arm.set_gripper(opening), step)
        await asyncio.sleep(0.25)

    async def pick(self) -> tuple[list[float], float]:
        x, y, z = self.sample()["bodies"][BLOCK]["position_m"]
        # WHY: The fixed jaw is on +Y at this wrist angle. Put it beside the
        # cube so the moving jaw can pinch the opposite face.
        xy = [x, y + 0.017]
        await self.move("approach", [*xy, 0.075], GRASP, speed=0.4)
        await self.grip("open_gripper", 1.0)
        await self.move("descend", [*xy, 0.017], GRASP, speed=0.4)
        await self.grip("close_gripper", 0.0)
        await self.move("lift", [*xy, 0.075], GRASP, speed=0.4)
        lifted = self.sample()["bodies"][BLOCK]["position_m"][2] - z
        if lifted < 0.03:
            raise RuntimeError(f"{BLOCK} failed the lift check ({lifted:.3f} m)")
        self.event("pick_verified", lift_m=lifted)
        return xy, lifted

    def block_in_crate_frame(self, sample: dict) -> np.ndarray:
        block = sample["bodies"][BLOCK]
        crate = sample["bodies"]["crate"]
        corners = (
            self.corners @ np.array(block["rotation"]).reshape(3, 3).T
            + block["position_m"]
        )
        return (corners - crate["position_m"]) @ np.array(crate["rotation"]).reshape(
            3, 3
        )

    async def place(self, xy: list[float]) -> dict[str, object]:
        crate = self.sample()["bodies"]["crate"]
        half_x, half_y = self.half_extents
        inner = self.half_extents - self.wall
        # WHY: The nearest corner is reachable over the rim from the right arm.
        target = (
            np.array(crate["position_m"])
            + np.array([-half_x + 0.063, -half_y + 0.061, self.rim + 0.06])
            @ np.array(crate["rotation"]).reshape(3, 3).T
        )

        await self.move("raise_above_rim", [*xy, float(target[2])])
        await self.move("carry_over_crate", target.tolist())
        corners = self.block_in_crate_frame(self.sample())
        if (np.abs(corners[:, :2]) >= inner).any() or corners[:, 2].min() <= self.rim:
            raise RuntimeError(
                f"{BLOCK} did not reach the release zone above the crate"
            )
        self.event(
            "release_verified_clearance", min_corner_height_m=float(corners[:, 2].min())
        )
        await self.grip("release", 1.0)
        await self.move("withdraw", [*xy, float(target[2])])
        self.event("check_settled_block")

        anchor = self.sample()
        stable_corners = self.block_in_crate_frame(anchor)
        try:
            async with asyncio.timeout(4):
                while True:
                    await asyncio.sleep(0.05)
                    sample = self.sample()
                    corners = self.block_in_crate_frame(sample)
                    settled_on_floor = (
                        (np.abs(corners[:, :2]) < inner).all()
                        and corners[:, 2].max() < self.rim
                        and abs(corners[:, 2].min() - self.wall) < 0.005
                    )
                    if (
                        not settled_on_floor
                        or np.max(np.abs(corners - stable_corners)) > 0.002
                    ):
                        anchor, stable_corners = sample, corners
                    elif sample["time_s"] - anchor["time_s"] >= 0.35:
                        break
        except TimeoutError as error:
            raise RuntimeError(f"{BLOCK} did not settle on the crate floor") from error

        block_position = sample["bodies"][BLOCK]["position_m"]
        self.event("place_verified", destination="crate")
        return {"destination": "crate", "final_block_position_m": block_position}


async def execute_pick_place(*, place: bool) -> dict[str, object]:
    if sandbox_profile() != CRATE_PROFILE or "RUA_SCENE_STATE" not in os.environ:
        raise RuntimeError("Pick and place requires the seeded Rua crate simulator")
    state_file = Path(os.environ["RUA_SCENE_STATE"])
    events = Path(os.environ["RUA_RUN_DIR"]) / "skill-events.jsonl"
    async with (
        asyncio.timeout(60),
        connect_sandbox() as station,
        station.holding_lease("crate pick and place") as lease,
    ):
        observer = station.arm(ARM)
        transfer = CrateTransfer(state_file, events, observer, lease.arm(ARM))
        transfer.sample()
        require_completion(await observer.enable(), "enable right arm")
        xy, lifted = await transfer.pick()
        destination = await transfer.place(xy) if place else {}
        return {
            "status": "verified",
            "seed": SEED,
            "arm": ARM,
            "block": BLOCK,
            "lift_m": lifted,
            **destination,
        }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(execute_pick_place(place=True))))
