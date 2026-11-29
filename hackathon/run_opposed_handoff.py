import argparse
import asyncio
import json
import math
import os
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
from adaptive_airpass import Target, preview_bar_drop, preview_many, rotation
from bar_handoff import BAR, arm_state, bar_pose
from crate_scene.layout import load_layout_file
from crate_scene.profile import DEFAULT_LAYOUT
from ground_airpass import (
    Pinch,
    Presentation,
    clearance,
    meeting_for,
    pinch,
    plan_pick,
    plan_pick_lift,
    plan_presentation,
)
from opposed_handoff import (
    GRIP_FROM_CENTER,
    Meeting,
    arm_choices,
    pose_score,
)
from pick_place import (
    TRANSFERS,
    CrateTransfer,
    block_corners,
    require_completion,
    settled_positions,
)
from rua_sandbox import connect_sandbox

from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceGripper,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    ActionSequenceStopped,
    AdmissionFailure,
    ProjectedPose,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Lease, StationClient
from hebbian_rua.client.station_types import CommandResult


@dataclass(frozen=True)
class RuaStep:
    label: str
    arm: str
    action: ActionSequenceMove | ActionSequenceGripper

    def request(self) -> ActionSequenceRequest:
        return ActionSequenceRequest(
            steps=[ActionSequenceStep(arms={self.arm: self.action})]
        )


class AdmissionRefused(RuntimeError):
    pass


class SequentialHandoff:
    def __init__(self, station: StationClient, lease: Lease) -> None:
        self.station = station
        self.lease = lease

    async def execute(self, arm: CrateTransfer, step: RuaStep) -> None:
        request = step.request()
        arm.event(step.label, rua_step=request.steps[0].model_dump(mode="json"))
        execution = await self.lease.start_sequence_execution(request)
        pending = asyncio.create_task(execution.wait())
        try:
            while not pending.done():
                await asyncio.wait((pending,), timeout=0.05)
                arm.sample()
            result = await pending
        finally:
            if not pending.done():
                try:
                    await execution.cancel()
                finally:
                    pending.cancel()
                    with suppress(asyncio.CancelledError):
                        await pending
        if isinstance(result.phase, ActionSequenceStopped) and isinstance(
            result.phase.failure, AdmissionFailure
        ):
            raise AdmissionRefused(f"{step.label}: {result.phase.failure.detail}")
        if not isinstance(result.phase, ActionSequenceCompleted):
            raise RuntimeError(f"{step.label}: {result.phase}")
        for record in result.steps[0]:
            command = CommandResult(record.record)
            require_completion(command, step.label)
            if isinstance(step.action, ActionSequenceGripper):
                arm.event(f"{step.label}_result", detail=command.detail)

    async def move(
        self,
        arm: CrateTransfer,
        label: str,
        pose: ProjectedPose,
        speed: float,
        opening: float | None = None,
    ) -> None:
        arm.event(
            f"{label}_pose", target_m=pose.position, quaternion_xyzw=pose.quaternion
        )
        await self.execute(
            arm,
            RuaStep(
                label,
                arm.spec.arm,
                ActionSequenceMove(
                    goal=ActionSequenceJointsMovement(joints=pose.joints),
                    gripper_opening=opening,
                    max_joint_speed=speed,
                ),
            ),
        )

    async def grip(self, arm: CrateTransfer, label: str, opening: float) -> None:
        await self.execute(
            arm,
            RuaStep(
                label, arm.spec.arm, ActionSequenceGripper(gripper_opening=opening)
            ),
        )
        await asyncio.sleep(0.25)

    async def inspect_opening(self, arm: CrateTransfer, label: str) -> None:
        state = await arm_state(self.station, arm.spec.arm)
        arm.event(label, opening=state.gripper_opening)
        if state.gripper_opening is None or state.gripper_opening < 0.55:
            raise RuntimeError(f"{arm.spec.arm} jaw failed to stay open")


@dataclass(frozen=True)
class EndGrasp:
    pad_offset: float
    grip_distance: float = GRIP_FROM_CENTER


@dataclass(frozen=True)
class EndRoute:
    entry: ProjectedPose
    pinch: ProjectedPose


def moved_pose(pose: ProjectedPose, offset: np.ndarray) -> Target:
    return Target(
        np.add(pose.position, offset).tolist(),
        QuaternionOrientation(quaternion=pose.quaternion),
    )


async def end_routes(
    arm: CrateTransfer, meeting: Meeting, grasp: EndGrasp, allow_crosswise: bool
) -> list[EndRoute]:
    options = (
        await arm_choices(
            arm,
            [meeting],
            -1,
            allow_crosswise=allow_crosswise,
            pad_offset=grasp.pad_offset,
            grip_distance=grasp.grip_distance,
        )
    )[0]
    options.sort(key=lambda pose: -pose_score(pose, meeting, -1))
    candidates = [
        (pinch, moved_pose(pinch, -distance * rotation(pinch.quaternion)[:, 2]))
        for pinch, distance in product(options, (0.062, 0.080, 0.047, 0.034, 0.022))
    ]
    entries = await preview_many(arm.observer, [target for _, target in candidates])
    return [
        EndRoute(entry, pinch)
        for entry, (pinch, _) in zip(entries, candidates, strict=True)
        if entry is not None
    ]


async def take_end(
    sequence: SequentialHandoff,
    arm: CrateTransfer,
    meeting: Meeting,
    donor_end: int,
    face: int,
    grasp: EndGrasp,
    allow_crosswise: bool,
) -> EndRoute:
    routes = await end_routes(arm, meeting, grasp, allow_crosswise)
    if not routes:
        raise RuntimeError("No reachable receiver entry at the measured presentation")
    for route in routes[:10]:
        try:
            await sequence.move(arm, "receiver_entry", route.entry, 0.30)
        except AdmissionRefused:
            continue
        await sequence.grip(arm, "receiver_open", 1.0)
        opening = (await arm_state(sequence.station, arm.spec.arm)).gripper_opening
        arm.event("receiver_open_at_entry", opening=opening)
        if opening is not None and opening >= 0.55:
            break
        # WHY: Opening at the entry can clip the bar. Reset the jaw at a
        # reachable point farther from the donor and keep it open on return.
        points = ([0.600, 0.270, 0.153], [0.648, 0.180, 0.120], [0.638, 0.240, 0.120])
        alternatives = await preview_many(
            arm.observer, [Target(list(point), None) for point in points]
        )
        parked = next((pose for pose in alternatives if pose is not None), None)
        if parked is None:
            raise RuntimeError("No reachable receiver jaw clearance waypoint")
        await sequence.move(arm, "receiver_open_clearance", parked, 0.30)
        await sequence.grip(arm, "receiver_jaw_reset", 0.0)
        await sequence.grip(arm, "receiver_open_clear", 1.0)
        await sequence.inspect_opening(arm, "receiver_open_away_from_bar")
        await sequence.move(arm, "receiver_reenter", route.entry, 0.30, opening=1.0)
        await sequence.inspect_opening(arm, "receiver_open_on_return")
        break
    else:
        raise RuntimeError("Rua refused all receiver entry paths")
    actual = meeting_for(*bar_pose(arm.sample()), donor_end, face)
    shift = np.subtract(actual.center, meeting.center) - grasp.grip_distance * (
        actual.axis - meeting.axis
    )
    correction = float(np.linalg.norm(shift))
    if correction > 0.018:
        raise RuntimeError("The held bar moved outside the receiver corridor")
    if correction > 0.002:
        corrected = moved_pose(route.pinch, shift)
        pose = await arm.project(
            "correct_receiver_target", corrected.position, corrected.orientation
        )
        route = EndRoute(route.entry, pose)
        arm.event("correct_receiver_target", correction_m=correction)
    await sequence.move(arm, "receiver_approach", route.pinch, 0.14, opening=1.0)
    await sequence.inspect_opening(arm, "receiver_open_at_bar")
    await sequence.grip(arm, "receiver_close", 0.0)
    sample = arm.sample()
    contacts = pinch(sample, arm.spec.arm, arm.corners, face)
    arm.event(
        "inspect_receiver_grasp",
        grip=asdict(contacts) if contacts else None,
        points=sample["fingertip_points_m"].get(BAR, {}),
    )
    if contacts is None or -donor_end * contacts.along < 0.017:
        raise RuntimeError("The receiver did not pinch the bar beyond its center")
    return route


def verify_exchange(arm: CrateTransfer, face: int) -> dict[str, float]:
    sample = arm.sample()
    right, left = (pinch(sample, name, arm.corners, face) for name in ("right", "left"))
    height = clearance(arm, sample)
    spacing = abs(right.along - left.along) if right and left else None
    arm.event(
        "inspect_shared_grips",
        donor=asdict(right) if right else None,
        receiver=asdict(left) if left else None,
        grip_spacing_m=spacing,
        clearance_m=height,
    )
    if spacing is None:
        raise RuntimeError("Both arms must pinch the same opposing faces")
    if spacing < 0.037:
        raise RuntimeError(
            f"Shared grip spacing of {spacing * 1000:.1f} mm is below the 37 mm minimum"
        )
    if height < 0.050:
        raise RuntimeError("The bar lacks clearance above the table")
    report = {
        "grip_spacing_m": spacing,
        "shared_clearance_m": height,
    }
    arm.event("inspect_opposed_grasp", **report)
    return report


async def drop_received_bar(
    sequence: SequentialHandoff, receiver: CrateTransfer, face: int
) -> None:
    for attempt in range(4):
        sample = receiver.sample()
        if pinch(sample, "left", receiver.corners, face) is None:
            raise RuntimeError("The receiver lost the bar during crate placement")
        corners = receiver.block_in_crate_frame(sample)
        margin = float(np.min(receiver.inner - np.abs(corners[:, :2])))
        rim_clearance = float(corners[:, 2].min() - receiver.rim)
        receiver.event(
            "inspect_crate_drop",
            attempt=attempt,
            wall_margin_m=margin,
            rim_clearance_m=rim_clearance,
        )
        if margin > 0.003 and rim_clearance > 0.006:
            break
        if attempt == 3:
            raise RuntimeError("The measured bar stayed outside the crate release zone")
        pose = await preview_bar_drop(sequence.station, receiver, centering_weight=9.0)
        await sequence.move(receiver, "align_crate_drop", pose, 0.18)
    await sequence.grip(receiver, "release_into_crate", 1.0)
    await sequence.inspect_opening(receiver, "opening_after_crate_release")
    withdraw = await receiver.project("crate_withdraw", [0.60, 0.27, 0.153], None)
    await sequence.move(receiver, "crate_withdraw", withdraw, 0.28, opening=1.0)
    await settled_positions([receiver])


async def preview_backout(
    donor: CrateTransfer,
    position: list[float],
    quaternion: list[float],
    outward: np.ndarray,
) -> ProjectedPose | None:
    orientation = QuaternionOrientation(quaternion=quaternion)
    paths = [
        Target(
            (np.array(position) + distance * outward + [0.0, 0.0, lift]).tolist(),
            orientation,
        )
        for lift, distance in product((0.0, -0.010, 0.010), (0.045, 0.032, 0.021))
    ]
    candidates = await preview_many(donor.observer, paths)
    return next((pose for pose in candidates if pose is not None), None)


async def carry_received(
    sequence: SequentialHandoff,
    donor: CrateTransfer,
    receiver: CrateTransfer,
    donor_pose: ProjectedPose,
    left: EndRoute,
    face: int,
    report: dict,
) -> None:
    report.update(verify_exchange(receiver, face))
    # WHY: Back out along the jaws so the arm clears the bar after opening.
    current = (await arm_state(sequence.station, donor.spec.arm)).tool
    if current is None:
        raise RuntimeError("Donor tool pose is unavailable")
    outward = -rotation(donor_pose.quaternion)[:, 2]
    withdraw = await preview_backout(
        donor, current.position, current.quaternion, outward
    )
    if withdraw is None:
        raise RuntimeError(
            "No reachable donor backout preserves the release orientation"
        )
    await sequence.grip(donor, "donor_release", 1.0)
    await sequence.inspect_opening(donor, "donor_open_after_release")
    await sequence.move(donor, "donor_withdraw", withdraw, 0.20, opening=1.0)
    if pinch(receiver.sample(), "left", receiver.corners, face) is None:
        raise RuntimeError("The receiver lost its pinch after donor release")
    before, _ = bar_pose(receiver.sample())
    outward = -rotation(left.pinch.quaternion)[:, 2]
    for distance in (0.048, 0.038):
        target = moved_pose(left.pinch, outward * distance)
        try:
            carry = await receiver.project(
                "receiver_carry", target.position, target.orientation
            )
        except RuntimeError:
            continue
        await sequence.move(receiver, "receiver_carry", carry, 0.20)
        after, _ = bar_pose(receiver.sample())
        travelled = math.dist(before, after)
        if (
            travelled < 0.030
            or pinch(receiver.sample(), "left", receiver.corners, face) is None
        ):
            raise RuntimeError("The receiver did not independently carry the bar")
        report.update(airpass_verified=True, receiver_carry_m=travelled)
        receiver.event("opposed_airpass_verified", travel_m=travelled)
        report["phase"] = "crate_placement"
        await drop_received_bar(sequence, receiver, face)
        report["phase"] = "settled_in_crate"
        return
    raise RuntimeError("No reachable carry waypoint preserves the receiving grip")


async def present_bar(
    sequence: SequentialHandoff,
    donor: CrateTransfer,
    receiver: CrateTransfer,
    pickup: ProjectedPose,
    held: Pinch,
    base_xy: np.ndarray,
    grasp: EndGrasp,
    pitch: float,
    allow_crosswise: bool,
    staged: bool,
) -> Presentation:
    if staged:
        high = await plan_pick_lift(donor, pickup, base_xy, min_height=0.130)
        await sequence.move(donor, "raise_before_yaw_and_roll", high, 0.18)
        sample = donor.sample()
        checked = pinch(sample, "right", donor.corners, held.face)
        height = clearance(donor, sample)
        if checked is None or height < 0.085:
            raise RuntimeError("The raised bar did not retain its pinch and clearance")
        pickup, held = high, checked
        donor.event(
            "presentation_lift_verified", clearance_m=height, contact=asdict(held)
        )

    sample = donor.sample()
    state = (await arm_state(sequence.station, "right")).tool
    if state is None:
        raise RuntimeError("The right tool pose is unavailable")
    # WHY: Use measured forward kinematics so the next projection accounts for slip at lift-off.
    measured = pickup.model_copy(
        update={"position": state.position, "quaternion": state.quaternion}
    )
    plans = await plan_presentation(
        donor,
        receiver,
        measured,
        sample,
        held,
        pitch,
        grasp.pad_offset,
        grasp.grip_distance,
        allow_crosswise,
        min_height=0.177 if staged else 0.0,
    )
    if not plans:
        raise RuntimeError("No jointly reachable pitched presentation from this pickup")

    for plan in plans[:12]:
        if staged:
            pose = plan.donor
            backout = await preview_backout(
                donor, pose.position, pose.quaternion, -rotation(pose.quaternion)[:, 2]
            )
            if backout is None:
                continue
            routes = await end_routes(receiver, plan.meeting, grasp, allow_crosswise)
            if not routes:
                continue
            donor.event(
                "presentation_route_preview",
                donor_retreat_m=backout.position,
                receiver_entry_m=routes[0].entry.position,
            )
        try:
            await sequence.move(
                donor, "present_bar_yaw_and_roll", plan.donor, 0.18 if staged else 0.22
            )
        except AdmissionRefused:
            continue
        return plan
    raise RuntimeError("No accepted presentation path in the shortlist")


async def try_transfer(
    sequence: SequentialHandoff,
    donor: CrateTransfer,
    receiver: CrateTransfer,
    report: dict,
    receiver_grasp: EndGrasp,
    pitch: float,
    allow_crosswise: bool,
    pick_distance: float,
    staged: bool,
) -> None:
    for arm in ("right", "left"):
        require_completion(await sequence.station.arm(arm).enable(), f"enable {arm}")
    base = (await arm_state(sequence.station, "right")).base_pose
    if base is None:
        raise RuntimeError("The right arm base pose is unavailable")
    sample = donor.sample()
    center, axes = bar_pose(sample)
    report.update(
        phase="table_pick",
        seed=sample["seed"],
        spawn_m=center.tolist(),
        bar_size_m=np.ptp(donor.corners, axis=0).tolist(),
        spawn_clearance_m=clearance(donor, sample),
        spawn_on_narrow_face=bool(abs(axes[2, 1]) > abs(axes[2, 2])),
        spawn_yaw_deg=math.degrees(math.atan2(axes[1, 0], axes[0, 0])),
    )
    pick = await plan_pick(
        donor.observer,
        donor.corners,
        sample,
        np.array(base.position_meters[:2]),
        pick_distance,
    )
    await sequence.move(donor, "table_pick_hover", pick.hover, 0.34)
    await sequence.grip(donor, "table_pick_open", 1.0)
    await sequence.inspect_opening(donor, "table_pick_open_at_hover")
    await sequence.move(donor, "table_pick_descend", pick.pinch, 0.18, opening=1.0)
    await sequence.grip(donor, "table_pick_close", 0.0)
    before_lift = donor.sample()
    initial_grip = pinch(before_lift, "right", donor.corners)
    donor.event(
        "inspect_table_pinch",
        grip=asdict(initial_grip) if initial_grip else None,
        points=before_lift["fingertip_points_m"].get(BAR, {}),
    )
    await sequence.move(donor, "table_pick_clear", pick.hover, 0.23)
    lift = pick.hover
    if clearance(donor, donor.sample()) < 0.025:
        lift = await plan_pick_lift(
            donor, pick.hover, np.array(base.position_meters[:2])
        )
        await sequence.move(donor, "table_pick_lift", lift, 0.22)
    sample = donor.sample()
    held = pinch(sample, "right", donor.corners)
    height = clearance(donor, sample)
    donor.event(
        "inspect_pick_lift",
        clearance_m=height,
        pinch=asdict(held) if held else None,
        points=sample["fingertip_points_m"].get(BAR, {}),
    )
    if held is None or height < 0.025:
        raise RuntimeError(
            "The right arm did not lift the bar by a verified tabletop pinch"
        )
    report.update(
        phase="presentation", pickup_clearance_m=height, pickup_offset_m=held.along
    )
    donor.event("table_pick_verified", clearance_m=height, contact=asdict(held))
    plan = await present_bar(
        sequence,
        donor,
        receiver,
        lift,
        held,
        np.array(base.position_meters[:2]),
        receiver_grasp,
        pitch,
        allow_crosswise,
        staged,
    )
    sample = donor.sample()
    donor_end = plan.donor_end
    meeting = meeting_for(*bar_pose(sample), donor_end, held.face)
    height = clearance(donor, sample)
    if pinch(sample, "right", donor.corners, held.face) is None or height < 0.07:
        raise RuntimeError("The donor lost its pinch or clearance during yaw and roll")
    if meeting.top_normal[2] < 0.82 or abs(meeting.pitch) < 0.035:
        raise RuntimeError(
            "The bar did not attain a pitched pose with upward grasp faces"
        )
    report.update(
        phase="receiver_grasp",
        presentation_yaw_deg=math.degrees(meeting.yaw),
        presentation_pitch_deg=math.degrees(meeting.pitch),
        presentation_clearance_m=height,
    )
    donor.event(
        "presentation_verified",
        yaw_deg=report["presentation_yaw_deg"],
        pitch_deg=report["presentation_pitch_deg"],
        clearance_m=height,
    )
    left = await take_end(
        sequence,
        receiver,
        meeting,
        donor_end,
        held.face,
        receiver_grasp,
        allow_crosswise,
    )
    approach = left.pinch.orientation.approach
    report["receiver_resolved_pitch_deg"] = math.degrees(
        math.atan2(approach[2], math.hypot(*approach[:2]))
    )
    report["phase"] = "airpass"
    await carry_received(sequence, donor, receiver, plan.donor, left, held.face, report)
    report["status"] = "verified"


async def preview_pickup(state: Path, pick_distance: float) -> dict[str, object]:
    sample = json.loads(state.read_text())
    fixture = load_layout_file(DEFAULT_LAYOUT)
    dimensions = next(item.size_cm for item in fixture.blocks.items if item.name == BAR)
    async with connect_sandbox() as station:
        base = (await arm_state(station, "right")).base_pose
        if base is None:
            raise RuntimeError("The right arm base pose is unavailable")
        pick = await plan_pick(
            station.arm("right"),
            block_corners(dimensions),
            sample,
            np.array(base.position_meters[:2]),
            pick_distance,
        )
    return {
        "status": "verified",
        "phase": "pickup_preview",
        "hover_m": pick.hover.position,
        "pinch_m": pick.pinch.position,
    }


async def main(
    receiver_grasp: EndGrasp,
    pitch: float,
    allow_crosswise: bool,
    pick_distance: float,
    preview_only: bool = False,
    staged: bool = False,
) -> int:
    logs = Path(os.environ["RUA_RUN_DIR"])
    state = Path(os.environ["RUA_SCENE_STATE"])
    events = logs / "handoff-events.jsonl"
    result: dict = {
        "status": "failed",
        "phase": "startup",
        "preferred_pitch_deg": math.degrees(pitch),
        "pickup_target_offset_m": pick_distance,
        "presentation": "staged" if staged else "direct",
        "allow_crosswise": allow_crosswise,
        "receiver_pad_offset_m": receiver_grasp.pad_offset,
        "receiver_grip_distance_m": receiver_grasp.grip_distance,
    }
    try:
        if preview_only:
            async with asyncio.timeout(20):
                result.update(await preview_pickup(state, pick_distance))
        elif os.environ.get("RUA_TABLE") == "real":
            raise RuntimeError(
                "Use --preview-pickup on the real table. Motion requires live bar poses and grasp feedback."
            )
        else:
            async with (
                asyncio.timeout(175),
                connect_sandbox() as station,
                station.holding_lease("sequential tabletop airpass") as lease,
            ):
                donor = CrateTransfer(
                    state, events, station, lease, BAR, required_seed=None
                )
                receiver = CrateTransfer(
                    state,
                    events,
                    station,
                    lease,
                    BAR,
                    spec=replace(TRANSFERS[BAR], arm="left"),
                    required_seed=None,
                )
                sequence = SequentialHandoff(station, lease)
                await try_transfer(
                    sequence,
                    donor,
                    receiver,
                    result,
                    receiver_grasp,
                    pitch,
                    allow_crosswise,
                    pick_distance,
                    staged,
                )
    except (RuntimeError, TimeoutError, ValueError) as error:
        result["reason"] = str(error) or "Timed out"
    (logs / "bar-handoff-result.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)
    return int(result["status"] != "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pick up the tabletop bar, yaw and roll it, then pass it in the air"
    )
    parser.add_argument("--pitch-deg", type=float, default=10.0)
    parser.add_argument("--pickup-distance", type=float, default=0.0)
    parser.add_argument("--receiver-pad-offset", type=float, default=0.018)
    parser.add_argument("--receiver-grip-distance", type=float, default=0.030)
    parser.add_argument("--end-on", action="store_true")
    parser.add_argument(
        "--presentation", choices=("direct", "staged"), default="direct"
    )
    parser.add_argument(
        "--preview-pickup",
        action="store_true",
        help="Preview donor pickup poses without acquiring a motion lease.",
    )
    args = parser.parse_args()
    if not 0.0 <= args.pickup_distance <= 0.05:
        parser.error("--pickup-distance must be between 0 and 0.050 m")
    if not 3.0 <= args.pitch_deg <= 25.0:
        parser.error("--pitch-deg must be between 3 and 25 degrees")
    if not 0.025 <= args.receiver_grip_distance <= 0.05:
        parser.error("--receiver-grip-distance must be between 0.025 and 0.050 m")
    raise SystemExit(
        asyncio.run(
            main(
                EndGrasp(
                    args.receiver_pad_offset, grip_distance=args.receiver_grip_distance
                ),
                math.radians(args.pitch_deg),
                not args.end_on,
                args.pickup_distance,
                preview_only=args.preview_pickup,
                staged=args.presentation == "staged",
            )
        )
    )
