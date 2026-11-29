# WHY: Gives each real single-arm station the table-frame base pose the crate
# simulator uses, from the same layout.toml solve, so RUA converts table poses
# identically in sim and on the real table. A profile directory is a copy of
# RUA's bundled share/hebbian-rua (profiles/ and robots/); only so101.toml changes.
#   uv run --project examples/mujoco_sim --locked python hackathon/real_profiles.py \
#     --side left --profiles ~/…/so101-profiles-5v/profiles
import re
from pathlib import Path

import cyclopts
from crate_scene.layout import load_layout_file, move_camera_right_arm_inward, solve_layout
from crate_scene.profile import DEFAULT_LAYOUT

BASE_POSE_BLOCK = re.compile(r"\n# Table-frame base pose.*?(?=\n\[|\Z)", re.DOTALL)
command_line = cyclopts.App(help="Write a real arm's table-frame base pose into its so101.toml.")


def base_pose_block(side: str, camera_right_inward_cm: float = 0.0) -> str:
    layout = move_camera_right_arm_inward(
        solve_layout(load_layout_file(DEFAULT_LAYOUT)), camera_right_inward_cm
    )
    pose = layout.arms[side]
    return (
        f"\n# Table-frame base pose of the real {side} arm, written by hackathon/real_profiles.py\n"
        f"# from crate_scene/layout.toml (camera_right_inward_cm = {camera_right_inward_cm}).\n"
        "[base_poses.arm]\n"
        f"position_meters = [{pose.x!r}, {pose.y!r}, 0.0]\n"
        f"yaw_radians = {pose.yaw_radians!r}\n"
    )


def with_base_pose(profile: str, block: str) -> str:
    return BASE_POSE_BLOCK.sub("", profile).rstrip("\n") + "\n" + block


@command_line.default
def main(*, side: str, profiles: Path, camera_right_inward_cm: float = 0.0) -> None:
    target = profiles / "so101.toml"
    block = base_pose_block(side, camera_right_inward_cm)
    target.write_text(with_base_pose(target.read_text(), block))
    print(f"Wrote the {side} arm's base pose into {target}:{block}")


if __name__ == "__main__":
    command_line()
