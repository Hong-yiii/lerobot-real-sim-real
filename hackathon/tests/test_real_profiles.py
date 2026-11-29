import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_profiles import with_base_pose

PROFILE = 'name = "so101"\n\n[feetech]\nmotor_ids = [1, 2]\n'


def block(x: float) -> str:
    return (
        "\n# Table-frame base pose of the real right arm, written by hackathon/real_profiles.py\n"
        "# from somewhere.\n[base_poses.arm]\n"
        f"position_meters = [{x}, 0.0, 0.0]\nyaw_radians = 0.0\n"
    )


def test_writing_a_base_pose_twice_keeps_exactly_the_newest_one() -> None:
    twice = with_base_pose(with_base_pose(PROFILE, block(0.1)), block(0.2))

    parsed = tomllib.loads(twice)

    assert parsed["base_poses"]["arm"]["position_meters"][0] == 0.2
    assert twice.count("[base_poses.arm]") == 1
    assert parsed["feetech"]["motor_ids"] == [1, 2]
