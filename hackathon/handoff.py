import argparse
import asyncio
import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

from pick_place import DONOR, TRANSFERS, CrateTransfer, require_completion
from rua_sandbox import connect_sandbox

from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    GraspOrientation,
)
from hebbian_rua.client.station_client import Lease, StationClient
from hebbian_rua.client.station_types import CommandResult

VARIANTS = ("control", "receiver_yaw", "staging_dwell", "direct", "recover_yaw")
BLOCK = "cube_b"
RECEIVER_CLEAR = (0.60, 0.277, 0.153)
DIRECT_MEETING = (0.579, 0.250, 0.125)


@dataclass(frozen=True)
class HandoffPlan:
    variant: str
    donor: CrateTransfer
    receiver: CrateTransfer


def plan_transfer(station: StationClient, lease: Lease, variant: str) -> HandoffPlan:
    state = Path(os.environ["RUA_SCENE_STATE"])
    events = Path(os.environ["RUA_RUN_DIR"]) / "handoff-events.jsonl"
    donor = CrateTransfer(state, events, station, lease, BLOCK, spec=DONOR)
    receiver = CrateTransfer(state, events, station, lease, BLOCK)
    return HandoffPlan(variant, donor, receiver)


def block_position(transfer: CrateTransfer) -> list[float]:
    return transfer.sample()["bodies"][BLOCK]["position_m"]


async def tool_position(station: StationClient, arm: str) -> list[float]:
    state = await station.state()
    tool = next(a.tool for a in state.arms if a.arm == arm)
    if tool is None:
        raise RuntimeError(f"Missing {arm} tool pose")
    return tool.position


async def inspect_transfer(
    station: StationClient,
    donor: CrateTransfer,
    receiver: CrateTransfer,
) -> dict[str, object]:
    before = block_position(receiver)
    tool_before = await tool_position(station, "left")
    await receiver.move("receiver_carry", list(RECEIVER_CLEAR), speed=0.35)
    end = receiver.sample()
    after = end["bodies"][BLOCK]["position_m"]
    tool_after = await tool_position(station, "left")
    block_delta = [b - a for a, b in zip(before, after, strict=True)]
    tool_delta = [b - a for a, b in zip(tool_before, tool_after, strict=True)]
    tracking_error = math.dist(block_delta, tool_delta)
    drift = 0.0
    async with asyncio.timeout(3):
        while True:
            await asyncio.sleep(0.05)
            sample = receiver.sample()
            pose = sample["bodies"][BLOCK]["position_m"]
            drift = max(drift, math.dist(pose, after))
            if sample["time_s"] - end["time_s"] >= 0.5:
                break
    state = await station.state()
    right_opening = next(a.gripper_opening for a in state.arms if a.arm == "right")
    if (
        right_opening is None
        or right_opening < 0.9
        or after[2] < 0.065
        or math.dist(tool_before, tool_after) < 0.045
        or math.dist(after, tool_after) > 0.045
        or tracking_error > 0.035
        or drift > 0.006
    ):
        raise RuntimeError(
            f"Receiver carry check failed: z={after[2]:.3f} m, "
            f"tracking error={tracking_error:.3f} m, drift={drift:.3f} m"
        )
    donor.event("handoff_verified", receiver="left")
    return {
        "receiver_block_position_m": after,
        "receiver_carry_m": math.dist(before, after),
        "tracking_error_m": tracking_error,
        "hold_drift_m": drift,
        "hold_sim_seconds": sample["time_s"] - end["time_s"],
        "inter_arm_contact_steps": sample["inter_arm_contact_steps"],
    }


async def move_with_donor_holding(
    station: StationClient,
    lease: Lease,
    receiver: CrateTransfer,
    step: str,
    position: list[float],
    grasp: GraspOrientation,
) -> None:
    requested = await receiver.project(step, position, grasp)
    right = next(a for a in (await station.state()).arms if a.arm == "right")
    receiver.event(step, position_m=position)
    execution = await lease.start_sequence_execution(
        ActionSequenceRequest(
            steps=[
                ActionSequenceStep(
                    arms={
                        name: ActionSequenceMove(
                            goal=ActionSequenceJointsMovement(joints=joints),
                            max_joint_speed=0.22,
                        )
                        for name, joints in (
                            ("right", right.measured_joints),
                            ("left", requested.joints),
                        )
                    }
                )
            ]
        )
    )
    result = await execution.wait()
    if not isinstance(result.phase, ActionSequenceCompleted):
        raise RuntimeError(
            f"{step}: coordinated clearance or motion refused ({result.phase})"
        )
    for arm_record in result.steps[0]:
        require_completion(CommandResult(arm_record.record), step)


async def direct_transfer(
    station: StationClient, lease: Lease, plan: HandoffPlan
) -> float:
    donor, receiver = plan.donor, plan.receiver
    await donor.pick()
    await donor.move("donor_meeting_pose", list(DIRECT_MEETING), speed=0.35)
    x, y, z = block_position(donor)
    if z < 0.065:
        raise RuntimeError("Donor did not hold the cube at the meeting pose")
    grasp = GraspOrientation(approach="down", jaw_yaw_radians=-math.pi / 4)
    xy = [x + 0.012, y - 0.012]
    receive = [*xy, z - 0.003]
    await receiver.project("direct_receive_preview", receive, grasp)
    await receiver.grip("receiver_open", 1.0)
    await move_with_donor_holding(
        station, lease, receiver, "direct_approach", [*xy, z + 0.040], grasp
    )
    await move_with_donor_holding(
        station, lease, receiver, "direct_receive", receive, grasp
    )
    await receiver.grip("receiver_close", 0.0)
    await donor.grip("donor_release", 1.0)
    await donor.move("donor_clear", [0.60, 0.395, 0.135], speed=0.30)
    return block_position(receiver)[2] - receiver.start_z


def staged_receiver(
    station: StationClient, lease: Lease, donor: CrateTransfer, quarter_offset: int
) -> CrateTransfer:
    spec = TRANSFERS[BLOCK]
    if quarter_offset:
        rotation = donor.sample()["bodies"][BLOCK]["rotation"]
        yaw = math.atan2(rotation[3], rotation[0])
        preferred = round((-math.pi / 4 - yaw) / (math.pi / 2))
        spec = replace(spec, jaw_quarter_turns=preferred + quarter_offset)
    return CrateTransfer(
        donor.state_file, donor.events, station, lease, BLOCK, spec=spec
    )


async def recover_transfer(
    station: StationClient, lease: Lease, donor: CrateTransfer, receiver: CrateTransfer
) -> CrateTransfer:
    try:
        await receiver.project("receiver_preflight", receiver.high, receiver.grasp)
    except RuntimeError as error:
        # WHY: This retry runs before receiver motion, while the cube is still staged.
        donor.event("receiver_yaw_refused", reason=str(error))
        receiver = staged_receiver(station, lease, donor, 0)
        await receiver.project("receiver_replan", receiver.high, receiver.grasp)
        receiver.event("receiver_yaw_replanned")
    return receiver


async def execute_transfer(
    station: StationClient, lease: Lease, plan: HandoffPlan
) -> dict[str, object]:
    for name in ("right", "left"):
        require_completion(await station.arm(name).enable(), f"enable {name}")
    if plan.variant == "direct":
        lifted = await direct_transfer(station, lease, plan)
        receiver = plan.receiver
    else:
        await plan.donor.stage()
        if plan.variant == "staging_dwell":
            await asyncio.sleep(1)
        offset = int(plan.variant in {"receiver_yaw", "recover_yaw"})
        receiver = staged_receiver(station, lease, plan.donor, offset)
        if plan.variant == "recover_yaw":
            receiver = await recover_transfer(station, lease, plan.donor, receiver)
        lifted = await receiver.pick()
    measurement = await inspect_transfer(station, plan.donor, receiver)
    return {"status": "verified", "receiver_lift_m": lifted, **measurement}


async def main(variant: str) -> int:
    result = {"variant": variant}
    try:
        async with (
            asyncio.timeout(100),
            connect_sandbox() as station,
            station.holding_lease("one-block handoff experiment") as lease,
        ):
            result.update(
                await execute_transfer(
                    station, lease, plan_transfer(station, lease, variant)
                )
            )
    except (RuntimeError, TimeoutError) as error:
        result.update(status="failed", reason=str(error) or "candidate timeout")
    path = Path(os.environ["RUA_RUN_DIR"]) / "handoff-result.json"
    path.write_text(json.dumps(result) + "\n")
    print(json.dumps(result))
    return int(result["status"] != "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify transfer of one cube between simulated arms"
    )
    parser.add_argument("variant", choices=VARIANTS)
    raise SystemExit(asyncio.run(main(parser.parse_args().variant)))
