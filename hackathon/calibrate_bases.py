# WHY: Finds where each real arm actually sits on the table from the arms' own
# kinematics, instead of tape measurements. A person moves a disabled arm's
# gripper tip onto the same marks with each arm; the white arm's base pose is
# then fitted in the red arm's table frame, and the crate is touched by red.
#   python hackathon/calibrate_bases.py record --arm left --name A
#   python hackathon/calibrate_bases.py solve
# Results go to hackathon/real_scene/calibration.json; real_profiles.py and
# real_airpass.py read them.
import asyncio
import json
import math
from pathlib import Path

import cyclopts
import numpy as np
from real_table import REAL_ARMS

from hebbian_rua import StationClient

Point2 = tuple[float, float]
Pose2 = tuple[float, float, float]
CALIBRATION = Path(__file__).resolve().parent / "real_scene" / "calibration.json"
# CONSTRAINT: Touches by hand are good to a few millimetres; a worse fit means a
# mark was touched with the wrong arm or the wrong point.
MAX_RESIDUAL_M = 0.012
command_line = cyclopts.App(help="Calibrate the real arms' base poses by touching shared marks.")


def to_arm_frame(point: Point2, base: Pose2) -> Point2:
    dx, dy = point[0] - base[0], point[1] - base[1]
    c, s = math.cos(-base[2]), math.sin(-base[2])
    return c * dx - s * dy, s * dx + c * dy


def to_table_frame(point: Point2, base: Pose2) -> Point2:
    c, s = math.cos(base[2]), math.sin(base[2])
    return base[0] + c * point[0] - s * point[1], base[1] + s * point[0] + c * point[1]


def fit_rigid(arm_points: list[Point2], table_points: list[Point2]) -> tuple[float, float, float, float]:
    # WHY: Kabsch in 2-D: the rotation and shift taking arm-frame points onto table points.
    source = np.array(arm_points)
    target = np.array(table_points)
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    covariance = (source - source_mean).T @ (target - target_mean)
    u, _, vt = np.linalg.svd(covariance)
    rotation = (u @ vt).T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = (u @ vt).T
    shift = target_mean - rotation @ source_mean
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    fitted = (rotation @ source.T).T + shift
    residual = float(np.sqrt(np.mean(np.sum((fitted - target) ** 2, axis=1))))
    return float(shift[0]), float(shift[1]), yaw, residual


def load() -> dict:
    return json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {"touches": {}}


async def arm_frame_tip(arm: str) -> tuple[Point2, float, str]:
    real = REAL_ARMS[arm]
    async with StationClient(real.station, media_server=real.media) as station:
        state = await station.state()
        arm_state = state.arms[0]
        if arm_state.base_pose is None or arm_state.tool is None:
            raise RuntimeError(f"The {arm} station reports no base pose or tool pose.")
        base = arm_state.base_pose
        table_tip = arm_state.tool.position
        pose = (base.position_meters[0], base.position_meters[1], base.yaw_radians)
        return to_arm_frame((table_tip[0], table_tip[1]), pose), table_tip[2], arm_state.mode.value


@command_line.command
def record(*, arm: str, name: str) -> None:
    tip, height, mode = asyncio.run(arm_frame_tip(arm))
    data = load()
    data["touches"].setdefault(arm, {})[name] = list(tip)
    CALIBRATION.write_text(json.dumps(data, indent=2))
    print(f"{arm} touched {name}: arm-frame ({100 * tip[0]:.1f}, {100 * tip[1]:.1f}) cm, tip {100 * height:.1f} cm up, mode {mode}")


@command_line.command
def solve(*, red_base_x_cm: float = 72.73, red_base_y_cm: float = 6.25, red_yaw_deg: float = 180.0) -> None:
    data = load()
    red, white = data["touches"].get("left", {}), data["touches"].get("right", {})
    marks = sorted(set(red) & set(white) - {"crate"})
    if len(marks) < 3:
        raise SystemExit(f"Touch at least 3 shared marks with both arms; shared so far: {marks}")
    # WHY: Red's frame anchors the table; its assumed pose only fixes where the table frame sits.
    red_pose = (red_base_x_cm / 100, red_base_y_cm / 100, math.radians(red_yaw_deg))
    table = [to_table_frame(tuple(red[m]), red_pose) for m in marks]
    x, y, yaw, residual = fit_rigid([tuple(white[m]) for m in marks], table)
    if residual > MAX_RESIDUAL_M:
        raise SystemExit(f"Fit residual {residual * 1000:.0f} mm is too large; re-touch the marks.")
    result = {
        "left": list(red_pose),
        "right": [x, y, yaw],
        "residual_m": residual,
        "marks": {m: list(p) for m, p in zip(marks, table, strict=True)},
    }
    if "crate" in red:
        result["crate"] = list(to_table_frame(tuple(red["crate"]), red_pose))
    data["solution"] = result
    CALIBRATION.write_text(json.dumps(data, indent=2))
    print(
        f"White base: ({100 * x:.1f}, {100 * y:.1f}) cm, facing {math.degrees(yaw):.1f} deg; "
        f"fit residual {residual * 1000:.1f} mm over {len(marks)} marks."
    )
    print(f"Distance between bases: {100 * math.dist(red_pose[:2], (x, y)):.1f} cm.")
    if "crate" in result:
        print(f"Crate centre: ({100 * result['crate'][0]:.1f}, {100 * result['crate'][1]:.1f}) cm.")


if __name__ == "__main__":
    command_line()
