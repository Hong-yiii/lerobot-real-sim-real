import json
from pathlib import Path

from telemetry import latest_row, trace_for_arm

RED_JOINTS = [0.006, -1.639, 0.043, 0.228, 1.527]
WHITE_JOINTS = [0.1, -1.2, 1.4, 0.9, -0.3]


def write_trace(path: Path, joints: list[float], volts: float) -> Path:
    rows = [
        {
            "positions": joints,
            "voltagesVolts": [volts] * 6,
            "temperaturesCelsius": [31.0] * 6,
        }
        for _ in range(3)
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows) + '{"positions": [0.1'
    )
    return path


def test_the_latest_complete_row_is_read_and_a_half_written_line_ignored(
    tmp_path: Path,
) -> None:
    trace = write_trace(tmp_path / "a.jsonl", RED_JOINTS, 5.2)

    row = latest_row(trace)

    assert row is not None
    assert row["voltagesVolts"] == [5.2] * 6


def test_each_arm_gets_the_trace_whose_joints_match_its_own(tmp_path: Path) -> None:
    red = write_trace(tmp_path / "red.jsonl", RED_JOINTS, 5.2)
    white = write_trace(tmp_path / "white.jsonl", WHITE_JOINTS, 11.8)

    assert trace_for_arm([red, white], RED_JOINTS) == red
    assert trace_for_arm([red, white], WHITE_JOINTS) == white


def test_no_trace_is_chosen_when_two_arms_hold_the_same_pose(tmp_path: Path) -> None:
    # WHY: An ambiguous match could show one arm's voltage under the other's name.
    first = write_trace(tmp_path / "1.jsonl", RED_JOINTS, 5.2)
    second = write_trace(tmp_path / "2.jsonl", RED_JOINTS, 11.8)

    assert trace_for_arm([first, second], RED_JOINTS) is None


def test_an_empty_trace_matches_nothing(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")

    assert trace_for_arm([empty], RED_JOINTS) is None
