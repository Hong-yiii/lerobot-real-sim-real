import argparse
import asyncio
import json
import math
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np
from bar_handoff import (
    BAR,
    ClearanceRefused,
    arm_state,
    bar_pose,
    contact_measurements,
    move_pair,
    table_clearance,
)
from pick_place import TRANSFERS, CrateTransfer, require_completion, settled_positions
from rua_sandbox import SCENE_CAMERAS, connect_sandbox, sandbox_profile

from hebbian_rua import HttpError
from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    PosePreviewCandidate,
    PreviewPose,
    PreviewProjected,
    ProjectedPose,
    QuaternionOrientation,
)
from hebbian_rua.client.station_client import Arm, Lease, StationClient
from hebbian_rua.client.station_types import CameraUnavailable

MIN_CLEARANCE = 0.008
RECEIVE_END = 0.046
CONFIGS = {
    "fixed-down": (0.0, False),
    "tracked-down": (0.0, True),
    "tracked-tilt": ("native", True),
    "model-trim": (0.0, True),
}
type Orientation = GraspOrientation | QuaternionOrientation


@dataclass(frozen=True)
class Target:
    position: list[float]
    orientation: Orientation | None


@dataclass(frozen=True)
class Rendezvous:
    donor: ProjectedPose
    receiver: Target
    side: int
    face: int
    end: int


def rotation(quaternion: list[float]) -> np.ndarray:
    x, y, z, w = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def receiver_target(
    center: np.ndarray,
    axes: np.ndarray,
    end: int,
    face: int,
    side: int,
    angle: float,
    base_xy: np.ndarray,
    *,
    close_offset: float = 0,
    end_offset: float = 0,
    native_approach: list[float] | None = None,
) -> Target | None:
    grip = center + end * (RECEIVE_END + end_offset) * axes[:, 0]
    jaw = side * axes[:, face]
    if np.linalg.norm(jaw[:2]) < 0.5:
        return None
    radial = grip[:2] - base_xy
    magnitude = np.linalg.norm(radial)
    if magnitude == 0:
        return None
    radians = math.radians(angle)
    approach = np.array([*(radial / magnitude * math.sin(radians)), -math.cos(radians)])
    if native_approach is not None:
        approach = np.array(native_approach)
    pad = (0.017 if face == 1 else 0.012) + close_offset
    target = grip + pad * jaw + 0.003 * approach
    yaw = math.atan2(jaw[1], jaw[0])
    return Target(
        target.tolist(),
        GraspOrientation(
            approach=ApproachDirection(approach.tolist()),
            jaw_yaw_radians=yaw,
        ),
    )


def hover(target: Target) -> Target:
    assert isinstance(target.orientation, GraspOrientation)
    assert isinstance(target.orientation.approach, ApproachDirection)
    axis = np.array(target.orientation.approach.root)
    return replace(target, position=(np.array(target.position) - 0.018 * axis).tolist())


async def preview_many(
    observer: Arm,
    targets: list[Target],
) -> list[ProjectedPose | None]:
    solutions = []
    for start in range(0, len(targets), 16):
        batch = await observer.preview_poses(
            [
                PosePreviewCandidate(
                    id=str(uuid4()),
                    pose=PreviewPose(position=t.position, orientation=t.orientation),
                )
                for t in targets[start : start + 16]
            ]
        )
        for item in batch.results:
            answer = item.answer
            if isinstance(answer, PreviewProjected):
                result = answer.projection.outcome
                if result.kind == "projected" and (
                    result.within_tolerance
                    or (
                        result.pose.position_error_meters <= 0.003
                        and (result.pose.orientation_error_radians or 0) <= 0.020
                    )
                ):
                    solutions.append(result.pose)
                    continue
            solutions.append(None)
    return solutions


async def pick_center(
    donor: CrateTransfer, base_xy: np.ndarray, preferred: float
) -> float:
    sample = donor.sample()
    center, axes = bar_pose(sample)
    donor.event("observe_spawn", seed=sample["seed"], axis=axes[:, 0].tolist())
    # WHY: Test both sides of the jaw. The opposite roll can reach the same block
    # with less wrist rotation even though its grip axis is unchanged.
    away = -1 if (base_xy - center[:2]) @ axes[:2, 0] > 0 else 1
    offsets = dict.fromkeys(
        (away * preferred, 0.0, away * 0.008, -away * 0.008, away * 0.015)
    )
    for along, side in product(offsets, (1, -1)):
        yaw = math.atan2(axes[1, 1], axes[0, 1]) + (0 if side == 1 else math.pi)
        grasp = GraspOrientation(approach="down", jaw_yaw_radians=yaw)
        position = center + along * axes[:, 0] + 0.017 * side * axes[:, 1]
        low = [*position[:2].tolist(), float(center[2] - 0.004)]
        high = [*low[:2], 0.076]
        try:
            await donor.project("pick_preflight", low, grasp)
            await donor.project("lift_preflight", high, grasp)
        except RuntimeError:
            continue
        donor.low, donor.high, donor.grasp = low, high, grasp
        await donor.pick()
        contacts = contact_measurements(donor.sample(), "right")
        clearance = table_clearance(donor)
        if contacts is None or abs(contacts[0]) > 0.025 or clearance < MIN_CLEARANCE:
            raise RuntimeError("The right arm did not retain a center pinch in the air")
        donor.event(
            "center_pick_verified", offset_m=contacts[0], bar_clearance_m=clearance
        )
        return clearance
    raise RuntimeError("The right arm has no reachable near-center pick at this spawn")


async def plan_rendezvous(
    station: StationClient,
    donor: CrateTransfer,
    receiver: CrateTransfer,
    base_xy: np.ndarray,
) -> Rendezvous:
    tool = (await arm_state(station, "right")).tool
    if tool is None:
        raise RuntimeError("Right tool pose unavailable")
    center, axes = bar_pose(donor.sample())
    held_frame = rotation(tool.quaternion)
    local_center = held_frame.T @ (center - tool.position)
    local_axes = held_frame.T @ axes
    points = [
        [x, y, z]
        for x, y, z in product(
            (0.575, 0.600, 0.625, 0.650),
            (0.304, 0.332, 0.358, 0.382),
            (0.052, 0.064, 0.078, 0.092),
        )
    ]
    natural = await preview_many(
        donor.observer, [Target(point, None) for point in points]
    )
    requests = []
    for point, projected in zip(points, natural, strict=True):
        requests.append(
            Target(point, QuaternionOrientation(quaternion=tool.quaternion))
        )
        if projected is not None:
            for yaw in (tool.orientation.jaw_yaw_radians, 0.0, math.pi):
                requests.append(
                    Target(
                        point,
                        GraspOrientation(
                            approach=ApproachDirection(projected.orientation.approach),
                            jaw_yaw_radians=yaw,
                        ),
                    )
                )
    options = []
    for pose in await preview_many(donor.observer, requests):
        if pose is None:
            continue
        frame = rotation(pose.quaternion)
        predicted_center = np.array(pose.position) + frame @ local_center
        predicted_axes = frame @ local_axes
        lowest = predicted_center[2] + (donor.corners @ predicted_axes[2]).min()
        if lowest < 0.016:
            continue
        toward_left = base_xy - predicted_center[:2]
        end = 1 if toward_left @ predicted_axes[:2, 0] > 0 else -1
        for face, side in product((1, 2), (1, -1)):
            target = receiver_target(
                predicted_center, predicted_axes, end, face, side, 0.0, base_xy
            )
            if target is None or not 0.026 < target.position[2] < 0.123:
                continue
            distance = np.linalg.norm(np.array(target.position[:2]) - base_xy)
            tool_gap = math.dist(pose.position, target.position)
            rotation_change = np.linalg.norm(frame - held_frame)
            score = (
                distance
                + 0.32 * rotation_change
                + 0.32 * target.position[2]
                - 0.5 * tool_gap
                + (0.025 if face == 2 else 0)
            )
            options.append((float(score), Rendezvous(pose, target, side, face, end)))
    ranked = [plan for _, plan in sorted(options, key=lambda item: item[0])[:150]]
    targets = [
        target for plan in ranked for target in (plan.receiver, hover(plan.receiver))
    ]
    projections = await preview_many(receiver.observer, targets)
    donor.event(
        "preview_rendezvous",
        rough_options=len(options),
        receiver_pinches=sum(p is not None for p in projections[::2]),
        receiver_hovers=sum(p is not None for p in projections[1::2]),
    )
    for i, plan in enumerate(ranked):
        if all(projections[2 * i : 2 * i + 2]):
            donor.event(
                "rough_rendezvous",
                target_m=plan.donor.position,
                receiver_target_m=plan.receiver.position,
                options=len(ranked),
                grip_face=plan.face,
            )
            return plan
    raise RuntimeError(
        f"No rough pose where both arms can reach the held bar ({len(options)} candidates)"
    )


async def choose_trim(
    station: StationClient,
    receiver: CrateTransfer,
    choices: list[dict],
    directory: Path,
) -> dict:
    receiver.event("model_trim_requested", options=len(choices))
    images = []
    for name in SCENE_CAMERAS[sandbox_profile()]:
        try:
            frame = await station.camera_jpeg(name)
        except (CameraUnavailable, HttpError):
            continue
        path = directory / f"trim-{name}.jpg"
        path.write_bytes(frame.jpeg)
        images.extend(["--image", str(path)])
    if not images:
        raise RuntimeError("No camera images available for model trim")
    schema = directory / "trim-schema.json"
    schema.write_text(
        json.dumps(
            {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "choice": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["choice", "reason"],
            }
        )
    )
    answer = directory / "trim-answer.json"
    prompt = (
        "Choose one preflighted correction for the LEFT receiver to pinch the far end of an "
        "airborne wooden bar, while RIGHT holds its center. Use the three views and measured "
        "targets. Favor opposite-face contact and wrist/camera clearance. Choose strictly from "
        f"the offered IDs. Images attached in this order: {images[1::2]}. Candidates: {json.dumps(choices)}"
    )
    auth = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")
    }
    args = [
        "codex",
        "exec",
        "--ephemeral",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--disable",
        "shell_tool",
        "--disable",
        "unified_exec",
        "--model",
        "gpt-6.2-sol",
        "-c",
        'service_tier="fast"',
        "-c",
        'model_reasoning_effort="low"',
        "-c",
        'web_search="disabled"',
        "--output-schema",
        str(schema),
        "--output-last-message",
        str(answer),
        *images,
        "--",
        prompt,
    ]
    with (directory / "trim-model.log").open("wb") as log:
        child = await asyncio.create_subprocess_exec(
            *args, env=auth, stdout=log, stderr=log
        )
        try:
            async with asyncio.timeout(28):
                status = await child.wait()
        finally:
            if child.returncode is None:
                child.terminate()
                await child.wait()
    if status:
        raise RuntimeError(f"Codex trim exited {status}")
    selection = json.loads(answer.read_text())
    chosen = next((item for item in choices if item["id"] == selection["choice"]), None)
    if chosen is None:
        raise RuntimeError("Model selected an unknown correction")
    receiver.event("model_trim_selected", **chosen, reason=selection["reason"])
    return chosen


async def rank_model_options(
    station: StationClient,
    receiver: CrateTransfer,
    directory: Path,
    measured_target: Callable[[dict], Awaitable[Target]],
    candidates: list[dict],
) -> list[dict]:
    offered = []
    for index, option in enumerate(candidates):
        try:
            target = await measured_target(option)
        except RuntimeError:
            continue
        if all(await preview_many(receiver.observer, [target, hover(target)])):
            offered.append({**option, "id": index, "target_m": target.position})
    if not offered:
        raise RuntimeError("No reachable correction to offer the model")
    choice = await choose_trim(station, receiver, offered, directory)
    return [choice, *(option for option in offered if option != choice)]


async def enter_receiver_lane(
    lease: Lease,
    receiver: CrateTransfer,
    right_hold: list[float],
    reference: Target,
    base_xy: np.ndarray,
) -> None:
    backed_off = np.subtract(base_xy, reference.position[:2])
    distance = np.linalg.norm(backed_off)
    if distance < 0.001:
        return
    backed_off *= 0.048 / distance
    entry = np.add(reference.position, [*backed_off, 0.010])
    try:
        preview = await receiver.project(
            "receiver_entry", entry.tolist(), reference.orientation
        )
    except RuntimeError:
        return
    receiver.event("receiver_entry", target_m=preview.position)
    await move_pair(
        lease, "receiver entry", right=right_hold, left=preview.joints, speed=0.27
    )


def inspect_pinch(
    receiver: CrateTransfer,
) -> tuple[tuple[float, float] | None, tuple[float, float] | None, float]:
    sample = receiver.sample()
    right = contact_measurements(sample, "right")
    left = contact_measurements(sample, "left")
    clearance = table_clearance(receiver)
    receiver.event(
        "inspect_shared_grip",
        donor_contact=right,
        receiver_contact=left,
        bar_clearance_m=clearance,
        points=sample["fingertip_points_m"].get(BAR, {}),
    )
    return right, left, clearance


async def trim_failed_pinch(
    lease: Lease,
    receiver: CrateTransfer,
    right_hold: list[float],
    preview: ProjectedPose,
    measured_target: Callable[[dict], Awaitable[Target]],
    params: dict,
) -> ProjectedPose:
    refined = await measured_target(
        {**params, "close_offset": params["close_offset"] - 0.004}
    )
    delta = math.dist(refined.position, preview.position)
    if not 0.002 <= delta <= 0.018:
        return preview
    adjustment = await receiver.project(
        "pinch_trim", refined.position, refined.orientation
    )
    await receiver.grip("receiver_retry_open", 1.0)
    receiver.event(
        "correct_after_pinch", correction_m=delta, target_m=adjustment.position
    )
    await move_pair(
        lease, "pinch trim", right=right_hold, left=adjustment.joints, speed=0.13
    )
    await receiver.grip("receiver_close_retry", 0.0)
    return adjustment


async def receive_bar(
    station: StationClient,
    lease: Lease,
    receiver: CrateTransfer,
    plan: Rendezvous,
    base_xy: np.ndarray,
    variant: str,
    directory: Path,
) -> tuple[dict, list[float]]:
    angle, tracked = CONFIGS[variant]
    params = {"angle": angle, "close_offset": 0.0, "end_offset": 0.0, "side": plan.side}

    async def measured_target(options: dict) -> Target:
        center, axes = bar_pose(receiver.sample())
        direction = None
        effective_angle = options["angle"]
        if effective_angle == "native":
            nominal = receiver_target(
                center,
                axes,
                plan.end,
                plan.face,
                options["side"],
                0.0,
                base_xy,
                close_offset=options["close_offset"],
                end_offset=options["end_offset"],
            )
            if nominal is None:
                raise RuntimeError("Bar rotated out of the receiver's grasp plane")
            direction = (
                await receiver.project("native_approach", nominal.position, None)
            ).orientation.approach
            effective_angle = 0.0
        target = receiver_target(
            center,
            axes,
            plan.end,
            plan.face,
            options["side"],
            effective_angle,
            base_xy,
            close_offset=options["close_offset"],
            end_offset=options["end_offset"],
            native_approach=direction,
        )
        if target is None:
            raise RuntimeError(
                "Observed receive face no longer admits the planned angle"
            )
        return target

    alternatives = [
        params,
        {**params, "end_offset": 0.006},
        {**params, "side": -plan.side, "end_offset": 0.006},
        {**params, "side": -plan.side, "close_offset": -0.005},
    ]
    if variant == "model-trim":
        alternatives = await rank_model_options(
            station,
            receiver,
            directory,
            measured_target,
            [
                *alternatives,
                {**params, "angle": "native"},
                {**params, "angle": "native", "side": -plan.side},
            ],
        )

    # WHY: Measured feedback can overshoot a joint stop by a fraction of a milliradian.
    # Keep the projected hold position that Rua already accepted.
    right_hold = plan.donor.joints
    reason = "No receiver option"
    for index, params in enumerate(alternatives if tracked else alternatives[:1]):
        try:
            reference = await measured_target(params) if tracked else plan.receiver
            above = hover(reference)
            preview = await receiver.project(
                "receiver_hover", above.position, above.orientation
            )
        except RuntimeError as error:
            reason = str(error)
            continue
        try:
            if index == 0:
                await enter_receiver_lane(
                    lease, receiver, right_hold, reference, base_xy
                )
            receiver.event(
                "receiver_hover", target_m=preview.position, angle_deg=params["angle"]
            )
            await move_pair(
                lease,
                "receiver hover",
                right=right_hold,
                left=preview.joints,
                speed=0.22,
            )
        except ClearanceRefused as error:
            reason = str(error)
            receiver.event("receiver_clearance_refused", reason=reason)
            continue
        target = await measured_target(params) if tracked else reference
        correction = math.dist(target.position, plan.receiver.position)
        if table_clearance(receiver) < MIN_CLEARANCE:
            raise RuntimeError("Bar touched the table before the receiver approach")
        preview = await receiver.project(
            "receiver_close_pose", target.position, target.orientation
        )
        receiver.event(
            "receiver_close_pose", target_m=preview.position, correction_m=correction
        )
        try:
            await move_pair(
                lease,
                "receiver close pose",
                right=right_hold,
                left=preview.joints,
                speed=0.18,
            )
        except ClearanceRefused as error:
            reason = str(error)
            receiver.event("receiver_clearance_refused", reason=reason)
            continue
        break
    else:
        raise RuntimeError(reason)
    await receiver.grip("receiver_close", 0.0)
    right, left, clearance = inspect_pinch(receiver)
    if tracked and left is None and right is not None and clearance >= MIN_CLEARANCE:
        preview = await trim_failed_pinch(
            lease, receiver, right_hold, preview, measured_target, params
        )
        right, left, clearance = inspect_pinch(receiver)
    if (
        clearance < MIN_CLEARANCE
        or right is None
        or left is None
        or abs(right[0] - left[0]) < 0.026
    ):
        raise RuntimeError(
            "Receiver did not establish a separate two-sided airborne pinch"
        )
    return {
        "correction_m": correction,
        "bar_clearance_at_release_m": clearance,
        "receiver_angle_deg": math.degrees(
            math.acos(float(np.clip(-preview.orientation.approach[2], -1, 1)))
        ),
        "pinch_separation_m": abs(right[0] - left[0]),
    }, preview.joints


async def carry_received_bar(station: StationClient, receiver: CrateTransfer) -> None:
    tool = (await arm_state(station, "left")).tool
    if tool is None or not contact_measurements(receiver.sample(), "left"):
        raise RuntimeError("Receiver lost the bar after donor release")
    before, _ = bar_pose(receiver.sample())
    grasp = QuaternionOrientation(quaternion=tool.quaternion)
    for dx, dy, dz in ((0.025, -0.050, 0), (0.035, -0.045, 0.010), (0, -0.048, 0.005)):
        target = np.add(tool.position, [dx, dy, dz]).tolist()
        try:
            await receiver.project("carry_preflight", target, grasp)
        except RuntimeError:
            continue
        await receiver.move("carry_with_left", target, grasp, speed=0.22)
        after, _ = bar_pose(receiver.sample())
        if math.dist(before, after) >= 0.035 and contact_measurements(
            receiver.sample(), "left"
        ):
            return
        raise RuntimeError("Receiver did not independently carry the bar")
    raise RuntimeError("No reachable carry waypoint preserves the receiver grasp")


async def preview_bar_drop(
    station: StationClient, receiver: CrateTransfer, *, centering_weight: float = 4.0
) -> ProjectedPose:
    tool = (await arm_state(station, "left")).tool
    if tool is None:
        raise RuntimeError("Left tool pose unavailable for placement")
    sample = receiver.sample()
    center, axes = bar_pose(sample)
    frame = rotation(tool.quaternion)
    relative_center = frame.T @ (center - tool.position)
    relative_axes = frame.T @ axes
    crate = sample["bodies"]["crate"]
    crate_center = np.array(crate["position_m"])
    crate_frame = np.array(crate["rotation"]).reshape(3, 3)
    points = [
        (crate_center + crate_frame @ np.array([x, y, z])).tolist()
        for x, y, z in product(
            (0.05, 0.08, 0.105, 0.12), (-0.035, 0, 0.035), (0.137, 0.155, 0.177)
        )
    ]
    positions = await preview_many(
        receiver.observer, [Target(point, None) for point in points]
    )
    targets = []
    for point, pose in zip(points, positions, strict=True):
        targets.append(Target(point, QuaternionOrientation(quaternion=tool.quaternion)))
        if pose is not None:
            for yaw in (tool.orientation.jaw_yaw_radians, math.pi / 2, -math.pi / 2):
                targets.append(
                    Target(
                        point,
                        GraspOrientation(
                            approach=ApproachDirection(pose.orientation.approach),
                            jaw_yaw_radians=yaw,
                        ),
                    )
                )
    placements = []
    for pose in await preview_many(receiver.observer, targets):
        if pose is None:
            continue
        rotation_at_drop = rotation(pose.quaternion)
        corners = (
            receiver.corners @ (rotation_at_drop @ relative_axes).T
            + pose.position
            + rotation_at_drop @ relative_center
            - crate_center
        ) @ crate_frame
        if (
            receiver.inside_walls(corners)
            and corners[:, 2].min() > receiver.rim + 0.006
        ):
            score = np.linalg.norm(
                rotation_at_drop - frame
            ) + centering_weight * np.linalg.norm(corners[:, :2].mean(axis=0))
            placements.append((float(score), pose))
    if not placements:
        raise RuntimeError(
            "No projected drop has all bar corners above the crate opening"
        )
    return min(placements, key=lambda option: option[0])[1]


async def place_received_bar(station: StationClient, receiver: CrateTransfer) -> None:
    pose = await preview_bar_drop(station, receiver)
    receiver.event("move_over_crate", target_m=pose.position)
    require_completion(
        await receiver.arm.move_to_joints(pose.joints, max_joint_speed=0.24),
        "move over crate",
    )
    await asyncio.sleep(0.25)
    sample = receiver.sample()
    corners = receiver.block_in_crate_frame(sample)
    if (
        not contact_measurements(sample, "left")
        or not receiver.inside_walls(corners)
        or corners[:, 2].min() <= receiver.rim
    ):
        raise RuntimeError("Measured bar was outside the crate release zone")
    receiver.event(
        "crate_release_verified", min_corner_height_m=float(corners[:, 2].min())
    )
    await receiver.grip("release_into_crate", 1)
    await receiver.move("withdraw", [0.60, 0.27, 0.153], speed=0.28)
    await settled_positions([receiver])


async def execute(variant: str, logs: Path, report: dict, preferred: float) -> None:
    state = Path(os.environ["RUA_SCENE_STATE"])
    events = logs / "handoff-events.jsonl"
    async with (
        connect_sandbox() as station,
        station.holding_lease("adaptive bar airpass") as lease,
    ):
        for name in ("right", "left"):
            require_completion(await station.arm(name).enable(), f"enable {name}")
        donor = CrateTransfer(state, events, station, lease, BAR, required_seed=None)
        place_spec = replace(
            TRANSFERS["cube_b"], drop_above_rim_m=(0.014, 0.015, 0.064)
        )
        receiver = CrateTransfer(
            state, events, station, lease, BAR, spec=place_spec, required_seed=None
        )
        start = donor.sample()
        report.update(
            seed=start["seed"],
            spawn_m=start["bodies"][BAR]["position_m"],
            phase="center_pick",
        )
        base = (await arm_state(station, "left")).base_pose
        if base is None:
            raise RuntimeError("Left base pose unavailable")
        base_xy = np.array(base.position_meters[:2])
        report["initial_clearance_m"] = await pick_center(donor, base_xy, preferred)
        report["phase"] = "rendezvous"
        plan = await plan_rendezvous(station, donor, receiver, base_xy)
        await receiver.grip("receiver_open", 1)
        tool = (await arm_state(station, "right")).tool
        if tool is None:
            raise RuntimeError("Right tool pose unavailable at the start of carry")
        hold = (await arm_state(station, "left")).measured_joints
        midpoint = (
            np.array(tool.position) * 0.45 + np.array(plan.donor.position) * 0.55
        ).tolist()
        middle = await donor.project(
            "donor_carry_preflight",
            midpoint,
            QuaternionOrientation(quaternion=tool.quaternion),
        )
        for step, goal in (
            ("donor_carry_midpoint", middle),
            ("donor_rendezvous", plan.donor),
        ):
            donor.event(step, target_m=goal.position, tool_quaternion=goal.quaternion)
            await move_pair(lease, step, right=goal.joints, left=hold, speed=0.19)
            await asyncio.sleep(0.25)
            sample = donor.sample()
            contacts = contact_measurements(sample, "right")
            clearance = table_clearance(donor)
            donor.event(
                "inspect_donor_carry",
                bar_clearance_m=clearance,
                grip=contacts,
                points=sample["fingertip_points_m"].get(BAR, {}),
            )
            report["rendezvous_clearance_m"] = clearance
            if clearance < MIN_CLEARANCE or contacts is None:
                raise RuntimeError(
                    f"Donor lost the airborne pinch during {step} ({clearance:.3f} m)"
                )
        report["phase"] = "receiver_grip"
        measurement, receiver_hold = await receive_bar(
            station, lease, receiver, plan, base_xy, variant, logs
        )
        report.update(measurement)
        await donor.grip("donor_release", 1)
        report["phase"] = "receiver_carry"
        retreat = await donor.project("donor_retreat", [0.590, 0.430, 0.140], None)
        await move_pair(
            lease,
            "donor retreat",
            right=retreat.joints,
            left=receiver_hold,
            speed=0.28,
        )
        await carry_received_bar(station, receiver)
        report["airpass_verified"] = True
        report["phase"] = "crate_placement"
        await place_received_bar(station, receiver)
        report.update(status="verified", phase="settled_in_crate")


async def main(variant: str, preferred: float) -> int:
    logs = Path(os.environ["RUA_RUN_DIR"])
    report = {
        "variant": variant,
        "status": "failed",
        "phase": "startup",
        "donor_offset_m": preferred,
    }
    try:
        async with asyncio.timeout(155):
            await execute(variant, logs, report, preferred)
    except (RuntimeError, TimeoutError, OSError, ValueError) as error:
        report["reason"] = str(error) or "candidate timeout"
    (logs / "bar-handoff-result.json").write_text(json.dumps(report) + "\n")
    print(json.dumps(report), flush=True)
    return int(report["status"] != "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hand the observed bar from right to left in flight, then place it in the crate"
    )
    parser.add_argument("variant", choices=CONFIGS)
    parser.add_argument(
        "--donor-offset",
        type=float,
        default=0.0,
        help="Move the center grip this far away from the receiver, in metres",
    )
    args = parser.parse_args()
    if not 0 <= args.donor_offset <= 0.015:
        parser.error("--donor-offset must be between 0 and 0.015 m")
    raise SystemExit(asyncio.run(main(args.variant, args.donor_offset)))
