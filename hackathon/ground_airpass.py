import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from adaptive_airpass import Target, preview_many, rotation
from bar_handoff import BAR, bar_pose
from opposed_handoff import Meeting, arm_choices, end_orientation, pose_score
from pick_place import CrateTransfer

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    ProjectedPose,
)
from hebbian_rua.client.station_client import Arm


@dataclass(frozen=True)
class Pinch:
    along: float
    width: float
    face: int


def pinch(
    sample: dict, arm: str, corners: np.ndarray, face: int | None = None
) -> Pinch | None:
    fingers = sample["fingertip_points_m"].get(BAR, {})
    fixed, moving = (fingers.get(f"{arm}_{jaw}_finger") for jaw in ("fixed", "moving"))
    if fixed is None or moving is None:
        return None
    center, axes = bar_pose(sample)
    local = (np.array([fixed, moving]) - center) @ axes
    for dimension in (1, 2) if face is None else (face,):
        contact = local[:, dimension]
        cutoff = 0.60 * corners[:, dimension].max()
        if contact.min() < -cutoff and contact.max() > cutoff:
            return Pinch(float(local[:, 0].mean()), float(np.ptp(contact)), dimension)
    return None


def clearance(arm: CrateTransfer, sample: dict) -> float:
    center, axes = bar_pose(sample)
    return float(center[2] + np.min(arm.corners @ axes[2]))


def meeting_for(
    center: np.ndarray, axes: np.ndarray, donor_end: int, face: int
) -> Meeting:
    axis = axes[:, 0] * donor_end
    top = axes[:, face]
    if top[2] < 0:
        top = -top
    return Meeting(
        tuple(center.tolist()),
        math.atan2(axis[1], axis[0]),
        math.atan2(axis[2], np.linalg.norm(axis[:2])),
        tuple(top.tolist()),
    )


@dataclass(frozen=True)
class TablePick:
    hover: ProjectedPose
    pinch: ProjectedPose


async def plan_pick(
    observer: Arm,
    corners: np.ndarray,
    sample: dict,
    base_xy: np.ndarray,
    preferred: float,
) -> TablePick:
    center, axes = bar_pose(sample)
    up = 1 + int(abs(axes[2, 2]) > abs(axes[2, 1]))
    axis, side = axes[:, 0], axes[:, 3 - up]
    half_width = float(corners[:, 3 - up].max())
    near = 1 if (base_xy - center[:2]) @ axis[:2] > 0 else -1
    candidates = []
    for end, offset, sign, down_tilt in product(
        (near, -near),
        tuple(dict.fromkeys((preferred, 0.0, 0.008, 0.015, 0.034, 0.024, 0.043))),
        (1, -1),
        (0.0, 0.14, -0.14),
    ):
        target = center + end * offset * axis + sign * (half_width - 0.003) * side
        target[2] = max(0.004, center[2] - 0.004)
        toward = target[:2] - base_xy
        toward /= np.linalg.norm(toward)
        approach = (
            "down"
            if down_tilt == 0
            else ApproachDirection(
                [*(math.sin(down_tilt) * toward), -math.cos(down_tilt)]
            )
        )
        grasp = GraspOrientation(
            approach=approach,
            jaw_yaw_radians=math.atan2(side[1], side[0])
            + (0.0 if sign == 1 else math.pi),
        )
        candidates.append(
            (
                Target([*target[:2], 0.076], grasp),
                Target(target.tolist(), grasp),
            )
        )
    poses = await preview_many(
        observer, [target for pair in candidates for target in pair]
    )
    for hover, grip in zip(poses[::2], poses[1::2], strict=True):
        if hover is not None and grip is not None:
            return TablePick(hover, grip)
    raise RuntimeError("No tabletop pickup is reachable from the observed spawn")


async def plan_pick_lift(
    donor: CrateTransfer,
    hover: ProjectedPose,
    base_xy: np.ndarray,
    *,
    min_height: float = 0.0,
) -> ProjectedPose:
    radial = np.array(hover.position[:2]) - base_xy
    radial /= np.linalg.norm(radial)
    points = [
        [*(np.array(hover.position[:2]) - shift * radial), height]
        for shift, height in product((0.0, 0.025, 0.055, 0.080), (0.145, 0.130, 0.115))
        if height >= min_height
    ]
    natural = await preview_many(
        donor.observer, [Target(point, None) for point in points]
    )
    targets = [
        Target(
            point,
            GraspOrientation(
                approach=ApproachDirection(guess.orientation.approach),
                jaw_yaw_radians=hover.orientation.jaw_yaw_radians,
            ),
        )
        for point, guess in zip(points, natural, strict=True)
        if guess is not None
    ]
    poses = [
        pose for pose in await preview_many(donor.observer, targets) if pose is not None
    ]
    if not poses:
        raise RuntimeError("Rua found no high lift that preserves the pickup's jaw yaw")
    original = rotation(hover.quaternion)
    return min(
        poses,
        key=lambda pose: (
            np.linalg.norm(rotation(pose.quaternion) - original)
            + 8 * math.dist(pose.position, hover.position)
            - 6 * pose.position[2]
        ),
    )


@dataclass(frozen=True)
class Presentation:
    donor: ProjectedPose
    meeting: Meeting
    donor_end: int


async def plan_presentation(
    donor: CrateTransfer,
    receiver: CrateTransfer,
    donor_pose: ProjectedPose,
    sample: dict,
    held: Pinch,
    target_pitch: float,
    receiver_offset: float,
    receiver_distance: float,
    allow_crosswise: bool,
    *,
    min_height: float = 0.0,
) -> list[Presentation]:
    center, axes = bar_pose(sample)
    frame = rotation(donor_pose.quaternion)
    local_center = frame.T @ (center - donor_pose.position)
    local_axes = frame.T @ axes
    ends = (1, -1) if abs(held.along) < 0.012 else (1 if held.along > 0 else -1,)
    points = [
        [x, y, z]
        for x, y, z in product(
            (0.51, 0.56, 0.60, 0.635, 0.665, 0.695),
            (0.30, 0.34, 0.38, 0.41, 0.442),
            (0.145, 0.177, 0.208, 0.235),
        )
        if z >= min_height
    ]
    natural = await preview_many(
        donor.observer, [Target(point, None) for point in points]
    )
    targets = []
    for point, guess in zip(points, natural, strict=True):
        if guess is None:
            continue
        radial = np.array(guess.orientation.approach[:2])
        if np.linalg.norm(radial) < 0.001:
            continue
        radial /= np.linalg.norm(radial)
        for slope, roll in product(
            (-0.28, -0.10, 0.10, 0.28), (-target_pitch, target_pitch)
        ):
            transverse = np.array([-radial[1], radial[0], 0.0])
            normal = math.sin(roll) * transverse + np.array([0.0, 0.0, math.cos(roll)])
            targets.append(
                Target(point, end_orientation(np.array([*radial, slope]), normal, -1))
            )
    ranked = []
    for pose in await preview_many(donor.observer, targets):
        if pose is None:
            continue
        frame = rotation(pose.quaternion)
        center = np.array(pose.position) + frame @ local_center
        axes = frame @ local_axes
        height = center[2] + np.min(donor.corners @ axes[2])
        if height < 0.07:
            continue
        for end in ends:
            meeting = meeting_for(center, axes, end, held.face)
            if meeting.top_normal[2] >= 0.86 and meeting.pitch >= 0.055:
                ranked.append(
                    (
                        abs(meeting.pitch - target_pitch),
                        Presentation(pose, meeting, end),
                    )
                )
    candidates = [
        option for _, option in sorted(ranked, key=lambda pair: pair[0])[:100]
    ]
    reachable = await arm_choices(
        receiver,
        [candidate.meeting for candidate in candidates],
        -1,
        allow_crosswise=allow_crosswise,
        pad_offset=receiver_offset,
        grip_distance=receiver_distance,
    )
    viable = [
        (max(pose_score(pose, option.meeting, -1) for pose in matches), option)
        for option, matches in zip(candidates, reachable, strict=True)
        if matches
    ]
    donor.event(
        "presentation_preview",
        donor_poses=len(ranked),
        receiver_poses=len(viable),
        allow_crosswise=allow_crosswise,
    )
    return [option for _, option in sorted(viable, key=lambda pair: -pair[0])]
