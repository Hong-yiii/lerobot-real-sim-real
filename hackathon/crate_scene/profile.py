import math
from pathlib import Path

import cyclopts

from . import PROFILE_NAME
from .layout import Layout, load_layout_file, move_camera_right_arm_inward, solve_layout

DEFAULT_LAYOUT = Path(__file__).resolve().with_name("layout.toml")
RESIDUAL_WARNING_CM = 3.0

CLI_HELP = "Writes the station profile for the two arms from layout.toml and prints the solved layout."
command_line = cyclopts.App(help=CLI_HELP)


def profile_text(layout: Layout) -> str:
    lines = [
        "# Generated from layout.toml by crate_sim.profile; edit layout.toml instead.",
        'extends = ["so101-sim-only-no-real-arm", "so101-soft-gripper-camera-assembly"]',
        f'name = "{PROFILE_NAME}"',
        f"arms = {list(layout.arms)!r}".replace("'", '"'),
    ]
    for arm, pose in layout.arms.items():
        lines += [
            "",
            f"[base_poses.{arm}]",
            f"position_meters = [{pose.x!r}, {pose.y!r}, 0.0]",
            f"yaw_radians = {pose.yaw_radians!r}",
        ]
    return "\n".join(lines) + "\n"


def describe(layout: Layout) -> str:
    rows = ["Solved table layout (origin between the arm bases, +x towards the crate):"]
    for name, (x, y) in layout.points.items():
        rows.append(f"  {name:<10} x = {100 * x:6.1f} cm   y = {100 * y:6.1f} cm")
    for arm, pose in layout.arms.items():
        rows.append(f"  {arm} arm faces {math.degrees(pose.yaw_radians):+.1f} degrees")
    rows.append("Measured vs solved distances:")
    for (a, b), residual in layout.residuals_cm.items():
        flag = "  <-- re-measure?" if abs(residual) > RESIDUAL_WARNING_CM else ""
        rows.append(f"  {a} - {b}: {residual:+.1f} cm{flag}")
    return "\n".join(rows)


@command_line.default
def main(
    output: Path, *, layout: Path = DEFAULT_LAYOUT, camera_right_inward_cm: float = 0
) -> None:
    solved = move_camera_right_arm_inward(
        solve_layout(load_layout_file(layout)), camera_right_inward_cm
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(profile_text(solved))
    print(describe(solved))
    print(f"Wrote {output}")


if __name__ == "__main__":
    command_line()
