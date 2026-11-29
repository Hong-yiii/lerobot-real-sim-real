import math
from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np
from adaptive_airpass import Target, preview_many, rotation
from pick_place import CrateTransfer

from hebbian_rua.client.contract.station_api import ProjectedPose, QuaternionOrientation

GRIP_FROM_CENTER = 0.041
JAW_OFFSET = 0.012


@dataclass(frozen=True)
class Meeting:
    center: tuple[float, float, float]
    yaw: float
    pitch: float = 0.0
    normal: tuple[float, float, float] | None = None

    @property
    def axis(self) -> np.ndarray:
        return np.array(
            [
                math.cos(self.yaw) * math.cos(self.pitch),
                math.sin(self.yaw) * math.cos(self.pitch),
                math.sin(self.pitch),
            ]
        )

    @property
    def top_normal(self) -> np.ndarray:
        if self.normal is not None:
            return np.array(self.normal)
        return np.array(
            [
                -math.cos(self.yaw) * math.sin(self.pitch),
                -math.sin(self.yaw) * math.sin(self.pitch),
                math.cos(self.pitch),
            ]
        )


def end_orientation(
    approach: np.ndarray, normal: np.ndarray, side: int
) -> QuaternionOrientation:
    approach = approach / np.linalg.norm(approach)
    jaw = side * normal
    jaw -= (jaw @ approach) * approach
    jaw /= np.linalg.norm(jaw)
    matrix = np.column_stack([jaw, np.cross(approach, jaw), approach])
    wxyz = np.zeros(4)
    mujoco.mju_mat2Quat(wxyz, matrix.ravel())
    return QuaternionOrientation(quaternion=wxyz[[1, 2, 3, 0]].tolist())


def end_target(
    meeting: Meeting,
    end: int,
    side: int,
    approach: np.ndarray,
    *,
    pad_offset: float = JAW_OFFSET,
    grip_distance: float = GRIP_FROM_CENTER,
) -> Target:
    orientation = end_orientation(approach, meeting.top_normal, side)
    frame = rotation(orientation.quaternion)
    point = (
        np.array(meeting.center)
        + end * grip_distance * meeting.axis
        + pad_offset * frame[:, 0]
    )
    point += 0.003 * frame[:, 2]
    return Target(point.tolist(), orientation)


def pose_score(pose: ProjectedPose, meeting: Meeting, end: int) -> float:
    frame = rotation(pose.quaternion)
    return float(
        2 * (frame[:, 2] @ (-end * meeting.axis))
        + abs(frame[:, 0] @ meeting.top_normal)
    )


async def arm_choices(
    arm: CrateTransfer,
    meetings: list[Meeting],
    end: int,
    *,
    allow_crosswise: bool = False,
    pad_offset: float = JAW_OFFSET,
    grip_distance: float = GRIP_FROM_CENTER,
) -> list[list[ProjectedPose]]:
    nominal = []
    for meeting, side in product(meetings, (1, -1)):
        center = np.array(meeting.center)
        axis = meeting.axis
        point = (
            center + end * grip_distance * axis + side * pad_offset * meeting.top_normal
        ).tolist()
        nominal.append(Target(point, None))
    free = await preview_many(arm.observer, nominal)
    requests = []
    markers = []
    for (i, meeting), (side_index, side) in product(
        enumerate(meetings), enumerate((1, -1))
    ):
        axis = meeting.axis
        guess = free[2 * i + side_index]
        if guess is None:
            continue
        radial = np.array(guess.orientation.approach[:2])
        norm = np.linalg.norm(radial)
        if norm < 0.001:
            continue
        radial /= norm
        if not allow_crosswise and radial @ (-end * axis[:2]) < 0.7:
            continue
        for pitch in (-0.49, -0.28, -0.10, 0.10, 0.28, 0.49):
            direction = np.array([*radial, pitch])
            requests.append(
                end_target(
                    meeting,
                    end,
                    side,
                    direction,
                    pad_offset=pad_offset,
                    grip_distance=grip_distance,
                )
            )
            markers.append(i)
    matches: list[list[ProjectedPose]] = [[] for _ in meetings]
    for i, pose in zip(
        markers, await preview_many(arm.observer, requests), strict=True
    ):
        if pose is not None:
            frame = rotation(pose.quaternion)
            normal = meetings[i].top_normal
            if abs(frame[:, 0] @ normal) >= 0.85:
                matches[i].append(pose)
    return matches
