import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calibrate_bases import fit_rigid, to_arm_frame, to_table_frame
from hypothesis import given
from hypothesis import strategies as st

MARKS = [(0.40, 0.20), (0.62, 0.24), (0.50, 0.42)]


@given(
    x=st.floats(0.2, 0.9),
    y=st.floats(0.0, 0.7),
    yaw=st.floats(-math.pi, math.pi),
)
def test_a_base_pose_is_recovered_from_three_touched_marks(x: float, y: float, yaw: float) -> None:
    # INVARIANT: If an arm reports the marks in its own frame, the fit returns the
    # base pose that maps them back onto the marks.
    seen = [to_arm_frame(mark, (x, y, yaw)) for mark in MARKS]

    fx, fy, fyaw, residual = fit_rigid(seen, MARKS)

    assert math.isclose(fx, x, abs_tol=1e-6)
    assert math.isclose(fy, y, abs_tol=1e-6)
    assert math.isclose(math.cos(fyaw - yaw), 1.0, abs_tol=1e-9)
    assert residual < 1e-6


def test_the_two_frame_conversions_round_trip() -> None:
    base = (0.55, 0.59, -math.pi / 2)

    back = to_table_frame(to_arm_frame((0.4, 0.3), base), base)

    assert math.isclose(back[0], 0.4)
    assert math.isclose(back[1], 0.3)


def test_a_noisy_touch_shows_up_in_the_residual() -> None:
    base = (0.7, 0.06, math.pi)
    seen = [to_arm_frame(mark, base) for mark in MARKS]
    seen[0] = (seen[0][0] + 0.02, seen[0][1])

    *_, residual = fit_rigid(seen, MARKS)

    assert residual > 0.005
