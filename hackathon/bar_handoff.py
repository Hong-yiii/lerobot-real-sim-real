import argparse
import asyncio
import json
import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from pick_place import TRANSFERS, CrateTransfer, require_completion
from rua_sandbox import connect_sandbox

from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    ActionSequenceStopped,
    AdmissionFailure,
    ApproachDirection,
    ArmState,
    GraspOrientation,
    PoseProjection,
    ProjectedPose,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease, StationClient
from hebbian_rua.client.station_types import CommandResult

BAR = "bar"
STAGING_CLEAR = (0.476, 0.340, 0.165)
RECEIVER_CLEAR = (0.648, 0.180, 0.153)
RECEIVER_BASE = (0.727351, 0.062451)
RECEIVER_CARRY = (0.648, 0.205, 0.056)
DONOR_CLEAR = (0.612, 0.433, 0.145)


class ClearanceRefused(RuntimeError):
    pass


async def arm_state(station: StationClient, name: str) -> ArmState:
    return next(arm for arm in (await station.state()).arms if arm.arm == name)


def bar_pose(sample: dict) -> tuple[np.ndarray, np.ndarray]:
    body = sample["bodies"][BAR]
    return np.array(body["position_m"]), np.array(body["rotation"]).reshape(3, 3)


def grasp_target(
    center: np.ndarray,
    axis: np.ndarray,
    distance: float,
    yaw: float,
    pad_offset: float = 0.017,
) -> list[float]:
    # WHY: The tool point lies inside the fixed jaw, offset from the bar center.
    grip = center + distance * axis
    return [
        float(grip[0]) + pad_offset * math.cos(yaw),
        float(grip[1]) + pad_offset * math.sin(yaw),
        float(grip[2]) - 0.003,
    ]


async def move_pair(
    lease: Lease, step: str, *, right: list[float], left: list[float], speed: float
) -> None:
    execution = await lease.start_sequence_execution(
        ActionSequenceRequest(
            steps=[
                ActionSequenceStep(
                    arms={
                        name: ActionSequenceMove(
                            goal=ActionSequenceJointsMovement(joints=joints),
                            max_joint_speed=speed,
                        )
                        for name, joints in (("right", right), ("left", left))
                    }
                )
            ]
        )
    )
    result = await execution.wait()
    if isinstance(result.phase, ActionSequenceStopped) and isinstance(
        result.phase.failure, AdmissionFailure
    ):
        raise ClearanceRefused(f"{step}: {result.phase.failure.detail}")
    if not isinstance(result.phase, ActionSequenceCompleted):
        raise RuntimeError(f"{step}: {result.phase}")
    for record in result.steps[0]:
        require_completion(CommandResult(record.record), step)


def contact_measurements(sample: dict, arm: str) -> tuple[float, float] | None:
    points = sample["fingertip_points_m"].get(BAR, {})
    fixed = points.get(f"{arm}_fixed_finger")
    moving = points.get(f"{arm}_moving_finger")
    if fixed is None or moving is None:
        return None
    center, axes = bar_pose(sample)
    local = (np.array([fixed, moving]) - center) @ axes
    # WHY: A touch on each jaw can still occur on just one side of the bar.
    for face, threshold in ((1, 0.010), (2, 0.009)):
        surface = local[:, face]
        if surface.min() < -threshold and surface.max() > threshold:
            return float(local[:, 0].mean()), float(np.ptp(surface))
    return None


async def share_grasp(transfer: CrateTransfer) -> dict[str, object]:
    async with asyncio.timeout(1.25):
        while True:
            sample = transfer.sample()
            right = contact_measurements(sample, "right")
            left = contact_measurements(sample, "left")
            if (
                right
                and left
                and right[0] * left[0] < 0
                and abs(right[0] - left[0]) >= 0.055
            ):
                return {
                    "right_along_bar_m": right[0],
                    "left_along_bar_m": left[0],
                    "right_grasp_width_m": right[1],
                    "left_grasp_width_m": left[1],
                    "bar_position_m": sample["bodies"][BAR]["position_m"],
                }
            await asyncio.sleep(0.04)


async def align_bar(donor: CrateTransfer, target: list[float], yaw: float) -> None:
    await donor.pick()
    clear = await donor.project("stage_clear", list(STAGING_CLEAR), None)
    await donor.move("stage_clear", list(STAGING_CLEAR), speed=0.35)
    approach = (await donor.project("stage_pitch", target, None)).orientation.approach
    grasp = GraspOrientation(approach=ApproachDirection(approach), jaw_yaw_radians=yaw)
    await donor.move("orient_on_table", target, grasp, speed=0.30)
    await donor.grip("stage_release", 1.0)
    require_completion(
        await donor.arm.move_to_joints(clear.joints, max_joint_speed=0.35),
        "stage clear",
    )
    await asyncio.sleep(0.65)
    center, axes = bar_pose(donor.sample())
    if center[2] > 0.024 or abs(axes[2, 0]) > 0.1:
        raise RuntimeError("Bar did not settle flat at the staging pose")


async def grip_far_end(
    donor: CrateTransfer, preferred: float
) -> tuple[int, ProjectedPose]:
    center, axes = bar_pose(donor.sample())
    end = 1 if axes[1, 0] > 0 else -1
    along = math.atan2(axes[1, 0], axes[0, 0])
    for reach in dict.fromkeys((preferred, 0.046, 0.050, 0.041, 0.033, 0.028)):
        for side in (1, -1):
            yaw = along + side * math.pi / 2
            grasp = GraspOrientation(approach="down", jaw_yaw_radians=yaw)
            target = grasp_target(center, axes[:, 0], end * reach, yaw)
            low = [*target[:2], 0.011]
            high = [*target[:2], 0.076]
            try:
                await donor.project("donor_end_approach", high, grasp)
                pose = await donor.project("donor_end_grasp", low, grasp)
            except RuntimeError:
                continue
            await donor.move("donor_end_approach", high, grasp, speed=0.32)
            await donor.grip("donor_end_open", 1.0)
            await donor.move("donor_end_halfway", [*low[:2], 0.0435], grasp, speed=0.25)
            await donor.move("donor_end_descend", low, grasp, speed=0.25)
            await donor.grip("donor_end_close", 0.0)
            if not contact_measurements(donor.sample(), "right"):
                raise RuntimeError("Right gripper did not straddle the donor end")
            return end, pose
    raise RuntimeError("Right arm could not reach a bar end at the staging pose")


async def receive_end(
    station: StationClient,
    lease: Lease,
    receiver: CrateTransfer,
    end: int,
    side: int,
    tilt: float,
    receiver_reach: float,
    offset: float,
    depth: float,
    airborne: bool,
    face: int,
) -> tuple[ProjectedPose, GraspOrientation]:
    def target() -> tuple[list[float], GraspOrientation]:
        center, axes = bar_pose(receiver.sample())
        jaw_axis = axes[:, face]
        if np.linalg.norm(jaw_axis[:2]) < 0.55:
            raise RuntimeError("Selected bar face is too steep for this approach")
        yaw = math.atan2(jaw_axis[1], jaw_axis[0]) + side * math.pi
        grasp = GraspOrientation(
            approach=ApproachDirection([0.0, math.sin(tilt), -math.cos(tilt)]),
            jaw_yaw_radians=yaw,
        )
        position = grasp_target(
            center,
            axes[:, 0],
            -end * receiver_reach,
            yaw,
            0.017 if face == 1 else 0.012,
        )
        position[0] += offset
        position[2] = position[2] + depth - 0.016 if airborne else depth
        return position, grasp

    position, grasp = target()
    above = await receiver.project(
        "receiver_approach",
        [*position[:2], position[2] + 0.022 if airborne else 0.052],
        grasp,
    )
    right_joints = (await arm_state(station, "right")).measured_joints
    receiver.event("receiver_approach", target_m=above.position)
    await move_pair(
        lease, "receiver_approach", right=right_joints, left=above.joints, speed=0.25
    )
    if airborne:
        position, grasp = target()
    at_bar = await receiver.project("receiver_descend", position, grasp)
    receiver.event("receiver_descend", target_m=at_bar.position)
    await move_pair(
        lease, "receiver_descend", right=right_joints, left=at_bar.joints, speed=0.20
    )
    await receiver.grip("receiver_close", 0.0)
    return at_bar, grasp


async def verify_carry(
    station: StationClient, receiver: CrateTransfer, grasp: GraspOrientation
) -> dict[str, float]:
    before, _ = bar_pose(receiver.sample())
    left = await arm_state(station, "left")
    if left.tool is None:
        raise RuntimeError("Left tool pose is missing")
    await receiver.move(
        "receiver_lift", [*left.tool.position[:2], 0.050], grasp, speed=0.22
    )
    await receiver.move("receiver_carry", list(RECEIVER_CARRY), grasp, speed=0.25)
    start = receiver.sample()
    after, _ = bar_pose(start)
    distance = math.dist(before, after)
    if distance < 0.04 or after[2] < 0.045:
        raise RuntimeError("Receiver did not lift and carry the bar")
    drift = 0.0
    async with asyncio.timeout(3.0):
        while True:
            sample = receiver.sample()
            center, _ = bar_pose(sample)
            drift = max(drift, math.dist(center, after))
            points = sample["fingertip_points_m"].get(BAR, {})
            if (
                not {"left_fixed_finger", "left_moving_finger"} <= points.keys()
                or any(finger.startswith("right_") for finger in points)
                or drift > 0.007
            ):
                raise RuntimeError("Left gripper did not keep the bar on its own")
            if sample["time_s"] - start["time_s"] >= 0.5:
                break
            await asyncio.sleep(0.05)
    return {
        "carry_m": distance,
        "drift_m": drift,
        "receiver_bar_height_m": float(after[2]),
    }


def table_clearance(transfer: CrateTransfer) -> float:
    center, axes = bar_pose(transfer.sample())
    return float(center[2] + (transfer.corners @ axes[2]).min())


async def lift_together(
    station: StationClient,
    lease: Lease,
    donor: CrateTransfer,
    receiver: CrateTransfer,
    clearance: float,
) -> float:
    joints = {}
    for arm in (donor, receiver):
        name = arm.spec.arm
        tool = (await arm_state(station, name)).tool
        if tool is None:
            raise RuntimeError(f"Missing {name} tool pose")
        target = [*tool.position[:2], tool.position[2] + clearance]
        projection = await arm.observer.preview_pose(
            target, QuaternionOrientation(quaternion=tool.quaternion)
        )
        if (
            not isinstance(projection, PoseProjection)
            or projection.outcome.kind != "projected"
            or projection.outcome.pose.position_error_meters > 0.003
        ):
            raise RuntimeError(f"Shared lift pose unreachable for {name}")
        joints[name] = projection.outcome.pose.joints
    receiver.event("shared_lift", lift_m=clearance)
    await move_pair(
        lease, "shared lift", right=joints["right"], left=joints["left"], speed=0.16
    )
    lowest = table_clearance(receiver)
    if lowest < 0.008:
        raise RuntimeError(f"Bar clearance was {lowest:.3f} m")
    return lowest


async def raise_donor(
    donor: CrateTransfer, donor_pose: ProjectedPose, height: float
) -> None:
    yaw = donor_pose.orientation.jaw_yaw_radians
    if yaw is None:
        raise RuntimeError("Missing donor yaw after grasp")
    x, y = donor_pose.position[:2]
    for point in ([x, y, height], [x, y + 0.026, height]):
        try:
            natural = await donor.project("donor_lift_preview", point, None)
        except RuntimeError:
            continue
        approaches = (
            "down",
            ApproachDirection(natural.orientation.approach),
            ApproachDirection([0.0, -math.sin(0.4), -math.cos(0.4)]),
        )
        for approach in approaches:
            grasp = GraspOrientation(approach=approach, jaw_yaw_radians=yaw)
            try:
                await donor.project("donor_air_lift", point, grasp)
            except RuntimeError:
                continue
            await donor.move("donor_air_lift", point, grasp, speed=0.22)
            lowest = table_clearance(donor)
            donor.event("inspect_air_lift", bar_clearance_m=lowest)
            if lowest < 0.008 or not contact_measurements(donor.sample(), "right"):
                raise RuntimeError(
                    f"Donor could not hold the bar clear of the table ({lowest:.3f} m)"
                )
            return
    raise RuntimeError(
        f"No donor approach could reach the airpass height {height:.3f} m"
    )


async def run(
    target: list[float],
    yaw: float,
    receiver_side: int,
    lift: float,
    tilt: float,
    reach: float,
    receiver_reach: float,
    offset: float,
    depth: float,
    donor_lift: float,
    face: int,
) -> dict[str, object]:
    logs = Path(os.environ["RUA_RUN_DIR"])
    state = Path(os.environ["RUA_SCENE_STATE"])
    events = logs / "handoff-events.jsonl"
    async with (
        asyncio.timeout(170),
        connect_sandbox() as station,
        station.holding_lease("bar handoff") as lease,
    ):
        for name in ("right", "left"):
            require_completion(await station.arm(name).enable(), f"enable {name}")
        donor = CrateTransfer(state, events, station, lease, BAR)
        receiver = CrateTransfer(
            state, events, station, lease, BAR, spec=replace(TRANSFERS[BAR], arm="left")
        )
        await align_bar(donor, target, yaw)
        await receiver.grip("receiver_open", 1.0)
        base = (await arm_state(station, "left")).base_pose
        if base is None:
            raise RuntimeError("Missing receiver base pose")
        x, y, z = RECEIVER_CLEAR
        dx, dy = (base.position_meters[i] - RECEIVER_BASE[i] for i in range(2))
        await receiver.move("receiver_park", [x + dx, y + dy, z], speed=0.35)
        _, axes = bar_pose(receiver.sample())
        yaw_left = math.atan2(axes[1, 1], axes[0, 1]) + receiver_side * math.pi
        near = GraspOrientation(
            approach="down",
            jaw_yaw_radians=yaw_left,
        )
        if not (donor_lift or lift):
            await receiver.move(
                "receiver_preorient", [0.648, 0.222, 0.053], near, speed=0.19
            )
        end, donor_pose = await grip_far_end(donor, reach)
        if donor_lift:
            await raise_donor(donor, donor_pose, donor_lift)
        receive_pose, grasp = await receive_end(
            station,
            lease,
            receiver,
            end,
            receiver_side,
            tilt,
            receiver_reach,
            offset,
            depth,
            bool(donor_lift),
            face,
        )
        try:
            shared = await share_grasp(receiver)
        except TimeoutError as error:
            sample = receiver.sample()
            print(
                "contacts",
                sample["bodies"][BAR],
                sample["fingertip_points_m"].get(BAR),
                flush=True,
            )
            print("left", (await arm_state(station, "left")).tool, flush=True)
            raise RuntimeError(
                "Both arms did not straddle opposite ends of the bar"
            ) from error
        receiver.event("bar_cograsp", **shared)
        bar_clearance = 0.0
        if lift:
            bar_clearance = await lift_together(station, lease, donor, receiver, lift)
            shared = await share_grasp(receiver)
            receiver.event("airborne_cograsp", **shared, bar_clearance_m=bar_clearance)
        if donor_lift or lift:
            bar_clearance = table_clearance(receiver)
            if bar_clearance < 0.008:
                raise RuntimeError("Bar touched down before the airpass")
        await donor.grip("donor_release", 1.0)
        right_clear = await donor.project("donor_retreat", list(DONOR_CLEAR), None)
        await move_pair(
            lease,
            "donor_retreat",
            right=right_clear.joints,
            left=(await arm_state(station, "left")).measured_joints,
            speed=0.25,
        )
        measured = await verify_carry(station, receiver, grasp)
        receiver.event("handoff_verified", **measured)
        return {
            "status": "verified",
            "support_at_release": "airborne" if lift or donor_lift else "table",
            "bar_clearance_at_release_m": bar_clearance,
            "donor_tip_m": donor_pose.position,
            "receiver_tip_m": receive_pose.position,
            "inter_arm_contact_steps": receiver.sample()["inter_arm_contact_steps"],
            **shared,
            **measured,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify a right-to-left bar handoff in crate seed 7"
    )
    parser.add_argument("--stage-xy", type=float, nargs=2, default=(0.652, 0.323))
    parser.add_argument(
        "--stage-yaw", type=float, default=0.0, help="Right gripper jaw yaw in radians"
    )
    parser.add_argument("--receiver-side", type=int, choices=(0, 1), default=1)
    parser.add_argument("--tilt", type=float, default=0.0)
    parser.add_argument("--reach", type=float, default=0.046)
    parser.add_argument("--receiver-reach", type=float, default=0.042)
    parser.add_argument("--offset", type=float, default=-0.005)
    parser.add_argument(
        "--receive-z",
        type=float,
        default=0.016,
        help="Table-supported receiver tool height in metres",
    )
    lift_mode = parser.add_mutually_exclusive_group()
    lift_mode.add_argument(
        "--lift", type=float, choices=(0.0, 0.025, 0.035), default=0.0
    )
    lift_mode.add_argument(
        "--donor-lift",
        type=float,
        default=0.0,
        help="Absolute tool height for a donor-first airpass, in metres",
    )
    parser.add_argument(
        "--receiver-face", choices=("width", "thickness"), default="width"
    )
    args = parser.parse_args()
    stage_target = [*args.stage_xy, 0.053]
    result: dict[str, object] = {
        "stage_tip_m": stage_target,
        "stage_yaw_rad": args.stage_yaw,
        "donor_reach_m": args.reach,
        "receiver_reach_m": args.receiver_reach,
        "receiver_offset_m": args.offset,
        "receiver_side": args.receiver_side,
        "receive_z_m": args.receive_z,
        "lift_m": args.lift,
        "donor_lift_z_m": args.donor_lift,
        "receiver_face": args.receiver_face,
    }
    try:
        result.update(
            asyncio.run(
                run(
                    stage_target,
                    args.stage_yaw,
                    args.receiver_side,
                    args.lift,
                    args.tilt,
                    args.reach,
                    args.receiver_reach,
                    args.offset,
                    args.receive_z,
                    args.donor_lift,
                    1 if args.receiver_face == "width" else 2,
                )
            )
        )
    except (RuntimeError, TimeoutError) as error:
        result.update(status="failed", reason=str(error) or "candidate timeout")
    (Path(os.environ["RUA_RUN_DIR"]) / "bar-handoff-result.json").write_text(
        json.dumps(result) + "\n"
    )
    print(json.dumps(result), flush=True)
    raise SystemExit(int(result["status"] != "verified"))
