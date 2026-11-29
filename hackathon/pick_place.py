import argparse
import asyncio
import json
import math
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Literal

import numpy as np
from crate_scene.layout import load_layout_file
from crate_scene.profile import DEFAULT_LAYOUT
from rua_sandbox import CRATE_PROFILE, connect_sandbox, sandbox_profile

from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    GraspOrientation,
    PreviewRefused,
)
from hebbian_rua.client.station_client import Lease, StationClient
from hebbian_rua.client.station_types import CommandResult

SEED = 7
type Block = Literal["cube_a", "cube_b", "bar"]


@dataclass(frozen=True)
class Transfer:
    arm: str
    jaw_offset_m: float
    grasp_height_m: float
    drop_above_rim_m: tuple[float, float, float]


TRANSFERS: dict[Block, Transfer] = {
    "cube_a": Transfer("right", 0.017, 0.017, (-0.112, -0.139, 0.060)),
    "bar": Transfer("left", 0.017, 0.011, (-0.082, 0.035, 0.074)),
    "cube_b": Transfer("left", 0.019, 0.017, (-0.107, 0.148, 0.060)),
}


def require_completion(result: CommandResult, step: str) -> None:
    if not result.completed or result.was_limited:
        raise RuntimeError(f"{step}: {result.outcome}: {result.detail}")


class CrateTransfer:
    def __init__(
        self,
        state_file: Path,
        events: Path,
        station: StationClient,
        lease: Lease,
        block: Block,
    ) -> None:
        self.state_file = state_file
        self.events = events
        self.block = block
        self.spec = TRANSFERS[block]
        self.observer = station.arm(self.spec.arm)
        self.arm = lease.arm(self.spec.arm)
        fixture = load_layout_file(DEFAULT_LAYOUT)
        self.inner = (
            np.array([fixture.crate.width_cm, fixture.crate.length_cm]) / 200
            - fixture.crate.wall_cm / 100
        )
        self.floor = fixture.crate.wall_cm / 100
        self.rim = fixture.crate.height_cm / 100
        dimensions = next(
            item.size_cm for item in fixture.blocks.items if item.name == block
        )
        self.corners = np.array(list(product((-1, 1), repeat=3))) * (
            np.array(dimensions) / 200
        )
        body = self.sample()["bodies"][block]
        x, y, self.start_z = body["position_m"]
        rotation = np.array(body["rotation"]).reshape(3, 3)
        # WHY: Pinch the bar across its narrow dimension. For cube_b, turn the
        # wrist camera away from the crate wall during descent.
        match block:
            case "cube_a":
                yaw = math.pi / 2
            case "bar":
                yaw = math.atan2(-rotation[1, 1], -rotation[0, 1])
            case "cube_b":
                yaw = math.atan2(-rotation[1, 0], -rotation[0, 0])
        self.grasp = GraspOrientation(approach="down", jaw_yaw_radians=yaw)
        offset = self.spec.jaw_offset_m
        self.xy = [x + offset * math.cos(yaw), y + offset * math.sin(yaw)]

    def sample(self) -> dict:
        sample = json.loads(self.state_file.read_text())
        if sample["seed"] != SEED:
            raise RuntimeError(f"Pick and place requires crate seed {SEED}")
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
        self, step: str, position: list[float], orientation: GraspOrientation | None
    ) -> list[float]:
        preview = await self.observer.preview_pose(position, orientation)
        if isinstance(preview, PreviewRefused):
            raise RuntimeError(f"{self.block} {step}: {preview.detail}")
        outcome = preview.outcome
        if outcome.kind != "projected" or not outcome.within_tolerance:
            raise RuntimeError(f"{self.block} {step}: Rua could not reach {position}")
        return outcome.pose.joints

    async def move(
        self,
        step: str,
        position: list[float],
        orientation: GraspOrientation | None = None,
        *,
        speed: float = 0.45,
    ) -> None:
        self.event(step, target_m=position)
        joints = await self.project(step, position, orientation)
        require_completion(
            await self.arm.move_to_joints(joints, max_joint_speed=speed),
            f"{self.block} {step}",
        )
        await asyncio.sleep(0.25)

    async def grip(self, step: str, opening: float) -> None:
        self.event(step)
        require_completion(await self.arm.set_gripper(opening), f"{self.block} {step}")
        await asyncio.sleep(0.25)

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
        above_pick = [*self.xy, float(target[2])]
        speed = 0.7 if self.block == "cube_a" else 0.45
        await self.move("raise_above_rim", above_pick, speed=speed)
        await self.move("carry_over_crate", target.tolist(), speed=speed)
        corners = self.block_in_crate_frame(self.sample())
        if not self.inside_walls(corners) or corners[:, 2].min() <= self.rim:
            raise RuntimeError(
                f"{self.block} did not reach the release zone above the crate"
            )
        self.event(
            "release_verified_clearance", min_corner_height_m=float(corners[:, 2].min())
        )
        await self.grip("release", 1.0)
        await self.move("withdraw", above_pick, speed=speed)
        await settled_positions([self])
        self.event("place_verified", destination="crate")


async def move_for_pick(
    lease: Lease,
    group: list[CrateTransfer],
    step: str,
    height: float | None,
    speed: float,
) -> None:
    positions = [
        [*transfer.xy, transfer.spec.grasp_height_m if height is None else height]
        for transfer in group
    ]
    if len(group) == 1:
        transfer = group[0]
        await transfer.move(step, positions[0], transfer.grasp, speed=speed)
        return

    goals = {}
    for transfer, position in zip(group, positions, strict=True):
        joints = await transfer.project(step, position, transfer.grasp)
        goals[transfer.spec.arm] = ActionSequenceMove(
            goal=ActionSequenceJointsMovement(joints=joints), max_joint_speed=speed
        )
    for transfer, position in zip(group, positions, strict=True):
        transfer.event(step, target_m=position, coordinated_arms=sorted(goals))
    execution = await lease.start_sequence_execution(
        ActionSequenceRequest(steps=[ActionSequenceStep(arms=goals)])
    )
    result = await execution.wait()
    if not isinstance(result.phase, ActionSequenceCompleted):
        raise RuntimeError(f"Coordinated {step} failed: {result.phase}")
    (records,) = result.steps
    if {record.arm for record in records} != set(goals):
        raise RuntimeError(f"Coordinated {step} is missing arm records")
    for entry in records:
        require_completion(CommandResult(entry.record), f"{entry.arm} {step}")
    await asyncio.sleep(0.25)


async def pick_blocks(
    lease: Lease, group: list[CrateTransfer], *, after_bar: bool
) -> dict[Block, float]:
    first = group[0]
    if first.block == "cube_b" and after_bar:
        # WHY: Cross above the rim when coming from the bar's side of the crate.
        await first.move("cross_above_rim", [*first.xy, 0.21])
    approach_speed = 0.35 if first.block == "cube_b" else 0.4
    await move_for_pick(lease, group, "approach", 0.075, approach_speed)
    for transfer in group:
        await transfer.grip("open_gripper", 1.0)
    if first.block == "cube_b":
        # WHY: The intermediate descent keeps the fixed finger clear of the
        # cube when the joint-space path bows toward it.
        await first.move("half_descend", [*first.xy, 0.046], first.grasp, speed=0.25)
    await move_for_pick(lease, group, "descend", None, 0.25)
    for transfer in group:
        await transfer.grip("close_gripper", 0.0)
    await move_for_pick(lease, group, "lift", 0.075, approach_speed)
    return {transfer.block: transfer.verify_lift() for transfer in group}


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
    groups = [[block] for block in order]
    coordinated = requests.get("cube_a", False) and requests.get("bar", False)
    if coordinated:
        groups = [order[:2], *groups[2:]]

    placed = []
    outcomes: dict[Block, dict[str, object]] = {}
    async with (
        asyncio.timeout(120),
        connect_sandbox() as station,
        station.holding_lease("crate pick and place") as lease,
    ):
        for arm in sorted({TRANSFERS[block].arm for block in order}):
            require_completion(await station.arm(arm).enable(), f"enable {arm} arm")
        for blocks in groups:
            group = [
                CrateTransfer(state_file, events, station, lease, block)
                for block in blocks
            ]
            lifted = await pick_blocks(lease, group, after_bar="bar" in outcomes)
            for transfer in group:
                block = transfer.block
                if requests[block]:
                    await transfer.place()
                    placed.append(transfer)
                outcomes[block] = {
                    "arm": transfer.spec.arm,
                    "block": block,
                    "lift_m": lifted[block],
                }

        positions = await settled_positions(placed) if placed else {}
        for block, position in positions.items():
            outcomes[block].update(destination="crate", final_block_position_m=position)

    result: dict[str, object] = {"status": "verified", "seed": SEED}
    if len(outcomes) == 1:
        return {**result, **next(iter(outcomes.values()))}
    return {
        **result,
        "coordinated_pick": coordinated,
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
