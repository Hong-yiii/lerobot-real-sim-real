import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from real_table import (
    REAL_ARMS,
    StrictTurnsError,
    for_station,
    single_arm,
    wiring_problem,
)

from hebbian_rua.client.contract.station_api import (
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
)


def move(*arms: str) -> ActionSequenceStep:
    return ActionSequenceStep(
        arms={
            arm: ActionSequenceMove(
                goal=ActionSequenceJointsMovement(joints=[0.0] * 5), max_joint_speed=0.3
            )
            for arm in arms
        }
    )


def test_a_one_arm_sequence_names_its_arm() -> None:
    assert single_arm(ActionSequenceRequest(steps=[move("left"), move("left")])) == "left"


def test_a_step_moving_both_arms_is_refused() -> None:
    with pytest.raises(StrictTurnsError, match="both arms"):
        single_arm(ActionSequenceRequest(steps=[move("left", "right")]))


def test_a_sequence_switching_arms_is_refused() -> None:
    with pytest.raises(StrictTurnsError, match="one arm"):
        single_arm(ActionSequenceRequest(steps=[move("left"), move("right")]))


def test_the_station_sees_its_own_arm_name() -> None:
    request = for_station(ActionSequenceRequest(steps=[move("right")]))

    assert list(request.steps[0].arms) == ["arm"]


def test_each_side_is_wired_to_its_own_serial() -> None:
    assert REAL_ARMS["left"].robot == "so101-5B3E090792"
    assert REAL_ARMS["right"].robot == "so101-5B7B009458"


def test_a_swapped_station_is_caught() -> None:
    problem = wiring_problem("left", robot="so101-5B7B009458", has_base_pose=True)

    assert problem is not None
    assert "5B3E090792" in problem


def test_a_station_without_a_table_frame_is_caught() -> None:
    problem = wiring_problem("left", robot="so101-5B3E090792", has_base_pose=False)

    assert problem is not None
    assert "base pose" in problem
