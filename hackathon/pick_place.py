import argparse
import asyncio
import json
import math
import os
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np
from crate_scene.layout import load_layout_file, solve_layout
from crate_scene.profile import DEFAULT_LAYOUT
from rua_sandbox import CRATE_PROFILE, connect_sandbox, sandbox_profile

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PreviewRefused,
    ProjectedPose,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease, StationClient
from hebbian_rua.client.station_types import CommandResult

SEED = 7
type Block = Literal["cube_a", "cube_b", "bar"]


@dataclass(frozen=True)
class Transfer:
    arm: str
    jaw_quarter_turns: int | None
    grasp_height_m: float
    clear_pose_m: tuple[float, float, float]
    drop_above_rim_m: tuple[float, float, float]
    drop_yaw: float | None = None
    withdraw_m: tuple[float, float, float] | None = None


TRANSFERS: dict[Block, Transfer] = {
    "cube_b": Transfer(
        "left",
        None,
        0.017,
        (0.60, 0.277, 0.153),
        (0.084, -0.022, 0.055),
        withdraw_m=(0.592, 0.182, 0.15),
    ),
    "cube_a": Transfer("right", 3, 0.017, (0.617, 0.398, 0.148), (0.081, 0.038, 0.060)),
    "bar": Transfer(
        "right",
        -1,
        0.011,
        (0.476, 0.34, 0.165),
        (-0.014, 0.032, 0.054),
        drop_yaw=math.pi / 2,
    ),
}
STAGING_CLEARANCE = (0.60, 0.395, 0.135)
STAGING_RELEASE = (0.579, 0.239, 0.072)
DONOR = replace(TRANSFERS["cube_b"], arm="right", jaw_quarter_turns=0)


def require_completion(result: CommandResult, step: str) -> None:
    if not result.completed or result.was_limited:
        raise RuntimeError(f"{step}: {result.outcome}: {result.detail}")


def block_corners(dimensions_cm: tuple[float, float, float]) -> np.ndarray:
    return np.array(list(product((-1, 1), repeat=3))) * (np.array(dimensions_cm) / 200)


class CrateTransfer:
    def __init__(
        self,
        state_file: Path,
        events: Path,
        station: StationClient,
        lease: Lease,
        block: Block,
        *,
        spec: Transfer | None = None,
        required_seed: int | None = SEED,
    ) -> None:
        self.state_file = state_file
        self.events = events
        self.block = block
        self.required_seed = required_seed
        self.spec = spec or TRANSFERS[block]
        self.observer = station.arm(self.spec.arm)
        self.arm = lease.arm(self.spec.arm)
        fixture = load_layout_file(DEFAULT_LAYOUT)
        crate = solve_layout(fixture).crate
        self.inner = np.array(crate.half_extents) - crate.wall
        self.floor = crate.wall
        self.rim = crate.height
        dimensions = next(
            item.size_cm for item in fixture.blocks.items if item.name == block
        )
        self.corners = block_corners(dimensions)
        body = self.sample()["bodies"][block]
        x, y, self.start_z = body["position_m"]
        rotation = np.array(body["rotation"]).reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        quarter_turns = self.spec.jaw_quarter_turns
        if quarter_turns is None:
            # WHY: After staging, use the cube face that keeps the fixed jaw toward the left base.
            quarter_turns = round((-math.pi / 4 - yaw) / (math.pi / 2))
        yaw += quarter_turns * math.pi / 2
        self.grasp = GraspOrientation(approach="down", jaw_yaw_radians=yaw)
        self.low = [
            x + 0.017 * math.cos(yaw),
            y + 0.017 * math.sin(yaw),
            self.spec.grasp_height_m,
        ]
        self.high = [*self.low[:2], 0.076]

    def sample(self) -> dict:
        sample = json.loads(self.state_file.read_text())
        if self.required_seed is not None and sample["seed"] != self.required_seed:
            raise RuntimeError(
                f"Pick and place requires crate seed {self.required_seed}"
            )
        if sample["inter_arm_contact_steps"]:
            raise RuntimeError("MuJoCo reported contact between the arms")
        return sample

    def event(self, step: str, **details: object) -> None:
        sample = self.sample()
        with self.events.open("a") as log:
            print(
                json.dumps(
                    {
                        "step": step,
                        "arm": self.spec.arm,
                        "block": self.block,
                        "time_s": sample["time_s"],
                        "block_position_m": sample["bodies"][self.block]["position_m"],
                        **details,
                    }
                ),
                file=log,
            )

    async def project(
        self,
        step: str,
        position: list[float],
        orientation: GraspOrientation | QuaternionOrientation | None,
    ) -> ProjectedPose:
        preview = await self.observer.preview_pose(position, orientation)
        if isinstance(preview, PreviewRefused):
            raise RuntimeError(f"{self.block} {step}: {preview.detail}")
        outcome = preview.outcome
        if outcome.kind == "projected":
            pose = outcome.pose
            if outcome.within_tolerance:
                return pose
            # WHY: At extended reach, roll changes the tool position by a few mm.
            if (
                orientation is not None
                and pose.position_error_meters <= 0.003
                and (
                    pose.orientation_error_radians is not None
                    and pose.orientation_error_radians <= 0.02
                )
            ):
                return pose
        raise RuntimeError(f"{self.block} {step}: Rua could not reach {position}")

    async def move(
        self,
        step: str,
        position: list[float],
        orientation: GraspOrientation | QuaternionOrientation | None = None,
        *,
        speed: float = 0.45,
    ) -> None:
        self.event(step, target_m=position)
        pose = await self.project(step, position, orientation)
        require_completion(
            await self.arm.move_to_joints(pose.joints, max_joint_speed=speed),
            f"{self.block} {step}",
        )
        await asyncio.sleep(0.25)

    async def grip(self, step: str, opening: float) -> None:
        self.event(step)
        require_completion(await self.arm.set_gripper(opening), f"{self.block} {step}")
        await asyncio.sleep(0.25)

    async def pick(self) -> float:
        midpoint = [(a + b) / 2 for a, b in zip(self.high, self.low, strict=True)]
        await self.move("approach", self.high, self.grasp, speed=0.32)
        await self.grip("open_gripper", 1.0)
        await self.move("half_descend", midpoint, self.grasp, speed=0.25)
        await self.move("descend", self.low, self.grasp, speed=0.25)
        await self.grip("close_gripper", 0.0)
        await self.move("lift", self.high, self.grasp, speed=0.30)
        return self.verify_lift()

    async def stage(self) -> float:
        lifted = await self.pick()
        await self.move("raise_for_handoff", list(STAGING_CLEARANCE), speed=0.4)
        await self.move("carry_to_handoff", list(STAGING_RELEASE), speed=0.38)
        await self.grip("release_for_handoff", 1.0)
        await self.move("clear_handoff", list(STAGING_CLEARANCE), speed=0.4)
        x, y, z = self.sample()["bodies"][self.block]["position_m"]
        if abs(z - 0.02) >= 0.005 or math.dist((x, y), STAGING_RELEASE[:2]) >= 0.04:
            raise RuntimeError(f"{self.block} did not settle in the handoff area")
        self.event("handoff_staged", receiver="left")
        return lifted

    def verify_lift(self) -> float:
        lifted = self.sample()["bodies"][self.block]["position_m"][2] - self.start_z
        if lifted < 0.03:
            raise RuntimeError(f"{self.block} failed the lift check ({lifted:.3f} m)")
        self.event("pick_verified", lift_m=lifted)
        return lifted

    def block_in_crate_frame(self, sample: dict) -> np.ndarray:
        block = sample["bodies"][self.block]
        crate = sample["bodies"]["crate"]
        corners = (
            self.corners @ np.array(block["rotation"]).reshape(3, 3).T
            + block["position_m"]
        )
        return (corners - crate["position_m"]) @ np.array(crate["rotation"]).reshape(
            3, 3
        )

    def inside_walls(self, corners: np.ndarray) -> bool:
        return bool((np.abs(corners[:, :2]) < self.inner).all())

    def on_floor(self, corners: np.ndarray) -> bool:
        return (
            self.inside_walls(corners)
            and corners[:, 2].max() < self.rim
            and abs(corners[:, 2].min() - self.floor) < 0.005
        )

    async def place(self) -> None:
        crate = self.sample()["bodies"]["crate"]
        x, y, height = self.spec.drop_above_rim_m
        target = (
            np.array(crate["position_m"])
            + np.array([x, y, self.rim + height])
            @ np.array(crate["rotation"]).reshape(3, 3).T
        )
        clearance = list(self.spec.clear_pose_m)
        await self.move("raise_above_rim", clearance, speed=0.4)
        drop_grasp = None
        if self.spec.drop_yaw is not None:
            approach = (
                await self.project("drop alignment", target.tolist(), None)
            ).orientation.approach
            drop_grasp = GraspOrientation(
                approach=ApproachDirection(approach), jaw_yaw_radians=self.spec.drop_yaw
            )
        await self.move("carry_over_crate", target.tolist(), drop_grasp, speed=0.38)
        sample = self.sample()
        corners = self.block_in_crate_frame(sample)
        if not self.inside_walls(corners) or corners[:, 2].min() <= self.rim:
            # WHY: The held block can rotate a few degrees at the fingertips.
            # Correct a small measured offset before opening over the rim.
            lower, upper = corners.min(axis=0), corners.max(axis=0)
            margin = self.inner - 0.004
            room = np.array([margin - upper[:2], -margin - lower[:2]])
            correction = np.append(
                np.clip(np.zeros(2), room[1], room[0]),
                max(0.0, self.rim + 0.012 - lower[2]),
            )
            if (room[1] > room[0]).any() or np.linalg.norm(correction) > 0.035:
                raise RuntimeError(
                    f"{self.block} outside release zone: {lower.round(3)}, {upper.round(3)} m"
                )
            crate_rotation = np.array(sample["bodies"]["crate"]["rotation"]).reshape(
                3, 3
            )
            corrected = target + crate_rotation @ correction
            await self.move("align_over_crate", corrected.tolist(), speed=0.25)
            corners = self.block_in_crate_frame(self.sample())
        if not self.inside_walls(corners) or corners[:, 2].min() <= self.rim:
            raise RuntimeError(
                f"{self.block} outside release zone after alignment: "
                f"{corners.min(axis=0).round(3)}, {corners.max(axis=0).round(3)} m"
            )
        self.event(
            "release_verified_clearance", min_corner_height_m=float(corners[:, 2].min())
        )
        await self.grip("release", 1.0)
        await self.move(
            "withdraw", list(self.spec.withdraw_m or self.spec.clear_pose_m), speed=0.4
        )
        await settled_positions([self])
        self.event("place_verified", destination="crate")


async def settled_positions(group: list[CrateTransfer]) -> dict[Block, list[float]]:
    sample_scene = group[0].sample
    anchor = sample_scene()
    reference = np.stack([transfer.block_in_crate_frame(anchor) for transfer in group])
    try:
        async with asyncio.timeout(4):
            while True:
                await asyncio.sleep(0.05)
                sample = sample_scene()
                corners = np.stack(
                    [transfer.block_in_crate_frame(sample) for transfer in group]
                )
                on_floor = all(
                    transfer.on_floor(box)
                    for transfer, box in zip(group, corners, strict=True)
                )
                if not on_floor or np.max(np.abs(corners - reference)) > 0.002:
                    anchor, reference = sample, corners
                elif sample["time_s"] - anchor["time_s"] >= 0.35:
                    return {
                        transfer.block: sample["bodies"][transfer.block]["position_m"]
                        for transfer in group
                    }
    except TimeoutError as error:
        blocks = ", ".join(transfer.block for transfer in group)
        raise RuntimeError(
            f"{blocks} did not settle together on the crate floor"
        ) from error


async def execute_pick_place(requests: dict[Block, bool]) -> dict[str, object]:
    if sandbox_profile() != CRATE_PROFILE or "RUA_SCENE_STATE" not in os.environ:
        raise RuntimeError("Pick and place requires the seeded Rua crate simulator")
    state_file = Path(os.environ["RUA_SCENE_STATE"])
    events = Path(os.environ["RUA_RUN_DIR"]) / "skill-events.jsonl"
    order = [block for block in TRANSFERS if block in requests]
    arms = {TRANSFERS[block].arm for block in order}
    if "cube_b" in requests:
        arms.add("right")

    placed = []
    outcomes: dict[Block, dict[str, object]] = {}
    async with (
        asyncio.timeout(155),
        connect_sandbox() as station,
        station.holding_lease("crate pick and place") as lease,
    ):
        for arm in sorted(arms):
            require_completion(await station.arm(arm).enable(), f"enable {arm} arm")
        for block in order:
            handoff: dict[str, object] = {}
            if block == "cube_b":
                donor = CrateTransfer(
                    state_file, events, station, lease, block, spec=DONOR
                )
                handoff = {"donor_arm": "right", "donor_lift_m": await donor.stage()}
            transfer = CrateTransfer(state_file, events, station, lease, block)
            lifted = await transfer.pick()
            if handoff:
                transfer.event("handoff_received", donor="right")
            if requests[block]:
                await transfer.place()
                placed.append(transfer)
            outcomes[block] = {
                "arm": transfer.spec.arm,
                "block": block,
                "lift_m": lifted,
                **handoff,
            }

        positions = await settled_positions(placed) if placed else {}
        for block, position in positions.items():
            outcomes[block].update(destination="crate", final_block_position_m=position)

    result: dict[str, object] = {"status": "verified", "seed": SEED}
    if len(outcomes) == 1:
        return {**result, **next(iter(outcomes.values()))}
    return {
        **result,
        "handed_off_blocks": ["cube_b"] if "cube_b" in outcomes else [],
        "settled_blocks": list(positions),
        "inter_arm_contact_steps": 0,
        "transfers": list(outcomes.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the scripted seed-7 crate transfer"
    )
    parser.add_argument(
        "--all", action="store_true", help="Put all three blocks in the crate"
    )
    args = parser.parse_args()
    plan: dict[Block, bool] = (
        dict.fromkeys(TRANSFERS, True) if args.all else {"cube_a": True}
    )
    print(json.dumps(asyncio.run(execute_pick_place(plan))))
