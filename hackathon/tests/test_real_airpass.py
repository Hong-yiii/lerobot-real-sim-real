import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hypothesis import given
from hypothesis import strategies as st
from real_airpass import (
    CRATE_CENTRE,
    GRIP_REACH_M,
    log_ahead_of_tool,
    pickup_grip,
    LOG_HALF_LENGTH_M,
    angle_of,
    grip_from_tool,
    log_inside_crate,
    pass_points,
    rotate,
    tool_from_grip,
    yaw_turning_free_end_to,
)

angles = st.floats(min_value=-math.pi, max_value=math.pi)


@given(x=st.floats(-1, 1), y=st.floats(-1, 1), yaw=angles)
def test_the_tool_point_and_the_grip_point_round_trip(x: float, y: float, yaw: float) -> None:
    tool = tool_from_grip((x, y), yaw)
    back = grip_from_tool(tool, yaw)

    assert math.isclose(back[0], x, abs_tol=1e-9)
    assert math.isclose(back[1], y, abs_tol=1e-9)


@given(free=angles, yaw=angles, target=angles)
def test_turning_the_gripper_points_the_free_end_where_asked(
    free: float, yaw: float, target: float
) -> None:
    # INVARIANT: The log turns with the gripper, so the new yaw rotates the free
    # end from where it pointed at pickup onto the requested direction.
    new_yaw = yaw_turning_free_end_to((math.cos(free), math.sin(free)), yaw, target)
    turned = rotate((math.cos(free), math.sin(free)), new_yaw - yaw)

    assert math.isclose(math.cos(angle_of(turned) - target), 1.0, abs_tol=1e-9)


def test_the_receiver_grips_the_far_end_beyond_the_donor() -> None:
    donor, centre, receiver = pass_points((0.6, 0.3), direction=0.0, reach=0.046)

    assert math.isclose(centre[0] - donor[0], 0.046)
    assert math.isclose(receiver[0] - donor[0], 0.092)
    assert receiver[1] == donor[1] == centre[1]


def test_a_log_over_the_crate_interior_is_inside() -> None:
    assert log_inside_crate(centre=CRATE_CENTRE, direction=0.0)


def test_a_log_hanging_past_the_crate_wall_is_outside() -> None:
    near_wall = (CRATE_CENTRE[0] + 0.125 - LOG_HALF_LENGTH_M / 2, CRATE_CENTRE[1])

    assert not log_inside_crate(centre=near_wall, direction=0.0)


def test_the_log_seen_ahead_of_the_jaws_lies_along_the_jaw_line() -> None:
    # The donor's tool point sits on the fixed jaw; the log lies across the jaw line ahead of the tips.
    centre, axis = log_ahead_of_tool((0.389, 0.284), jaw_yaw=math.radians(10), facing=math.radians(-80), ahead=0.023)

    assert math.isclose(math.cos(axis - math.radians(10)) ** 2, 1.0, abs_tol=1e-9)
    grip = grip_from_tool((0.389, 0.284), math.radians(10))
    assert math.isclose(math.dist(grip, centre), 0.023, abs_tol=1e-9)


@given(log_axis=angles, pass_axis=angles, end=st.sampled_from((1, -1)), side=st.sampled_from((1, -1)))
def test_carrying_the_log_puts_its_centre_where_the_pass_expects(
    log_axis: float, pass_axis: float, end: int, side: int
) -> None:
    # INVARIANT: The log turns rigidly with the jaws, so after the jaw yaw goes from
    # pickup to pass, the log centre lies GRIP_REACH from the grip, towards the receiver.
    centre = (0.4, 0.25)
    grip, pick_yaw, pass_yaw = pickup_grip(centre, log_axis, end=end, side=side, pass_axis=pass_axis)
    to_centre = rotate((centre[0] - grip[0], centre[1] - grip[1]), pass_yaw - pick_yaw)

    assert math.isclose(math.hypot(*to_centre), GRIP_REACH_M, abs_tol=1e-9)
    assert math.isclose(math.cos(angle_of(to_centre) - (pass_axis + math.pi)), 1.0, abs_tol=1e-9)


def test_a_saved_plan_loads_back_unchanged(tmp_path, monkeypatch) -> None:
    import real_airpass

    monkeypatch.setattr(real_airpass, "LAST_PLAN", tmp_path / "plan.json")
    plan = [
        ("pick", real_airpass.Grip("right", "open", 0.9)),
        ("carry", real_airpass.Move("right", "hold", (0.5, 0.2, 0.03), 1.2, 0.25, [0.1, 0.2])),
    ]

    real_airpass.save_plan(plan)

    assert real_airpass.load_plan() == plan


def test_the_receiver_grips_well_inside_the_free_end() -> None:
    # INVARIANT: The donor holds GRIP_REACH from the centre; the receiver, GRIP_SPACING
    # beyond it, must stay 3 cm inside the free end to absorb the 1.3 cm arm disagreement.
    import real_airpass

    margin = real_airpass.LOG_HALF_LENGTH_M + GRIP_REACH_M - real_airpass.GRIP_SPACING_M

    assert margin >= 0.03


def test_the_hanging_log_clears_the_crate_rim_at_the_drop_height() -> None:
    import real_airpass

    assert real_airpass.DROP_Z_M - real_airpass.HANGING_LOG_M > real_airpass.CRATE_HEIGHT_M + 0.02


def test_every_step_is_a_one_arm_rua_action_sequence() -> None:
    import real_airpass
    from hebbian_rua.client.contract.station_api import ActionSequenceGripper, ActionSequenceMove

    move = real_airpass.sequence_for(real_airpass.Move("left", "go", (0.5, 0.2, 0.03), 0.0, 0.1, [0.0] * 5))
    grip = real_airpass.sequence_for(real_airpass.Grip("right", "open", 0.9))

    assert isinstance(move.steps[0].arms["left"], ActionSequenceMove)
    assert move.steps[0].arms["left"].goal.joints == [0.0] * 5
    assert isinstance(grip.steps[0].arms["right"], ActionSequenceGripper)
