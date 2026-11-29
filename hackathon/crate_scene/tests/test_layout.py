import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from crate_scene.layout import (
    POINTS,
    LayoutFile,
    PointName,
    load_layout_file,
    solve_layout,
)
from hypothesis import assume, given, settings
from hypothesis import strategies as st

LAYOUT_PATH = Path(__file__).resolve().parents[1] / "layout.toml"

coordinate = st.floats(min_value=-1.0, max_value=1.0, allow_nan=False)
point = st.tuples(coordinate, coordinate)


def layout_with_distances(
    distances_cm: dict[tuple[PointName, PointName], float],
) -> LayoutFile:
    raw = load_layout_file(LAYOUT_PATH).model_dump()
    raw["distances"] = [
        {"between": list(pair), "cm": cm} for pair, cm in distances_cm.items()
    ]
    return LayoutFile.model_validate(raw)


@settings(max_examples=200, deadline=None)
@given(st.tuples(point, point, point, point))
def test_solver_recovers_any_consistent_table(
    coordinates: tuple[tuple[float, float], ...],
) -> None:
    truth = dict(zip(POINTS, coordinates, strict=True))
    for a, b in itertools.combinations(POINTS, 2):
        assume(math.dist(truth[a], truth[b]) > 0.1)
    arm_midpoint = [
        (truth["left_arm"][i] + truth["right_arm"][i]) / 2 for i in range(2)
    ]
    assume(math.dist(arm_midpoint, truth["crate"]) > 0.05)
    arms = np.subtract(truth["right_arm"], truth["left_arm"])
    to_crate = np.subtract(truth["crate"], truth["left_arm"])
    crate_offset = abs(arms[0] * to_crate[1] - arms[1] * to_crate[0]) / np.linalg.norm(
        arms
    )
    assume(crate_offset > 0.05)
    distances: dict[tuple[PointName, PointName], float] = {
        (a, b): 100 * math.dist(truth[a], truth[b])
        for a, b in itertools.combinations(POINTS, 2)
    }

    layout = solve_layout(layout_with_distances(distances))

    for (a, b), cm in distances.items():
        solved = math.dist(layout.points[a], layout.points[b])
        assert solved == pytest.approx(cm / 100, abs=1e-6)
    left, right = layout.points["left_arm"], layout.points["right_arm"]
    assert (left[0] + right[0]) / 2 == pytest.approx(0, abs=1e-9)
    assert (left[1] + right[1]) / 2 == pytest.approx(0, abs=1e-9)
    assert layout.points["crate"][1] == pytest.approx(0, abs=1e-9)
    assert layout.points["crate"][0] > 0
    assert left[1] > right[1]


def test_measured_table_is_consistent_within_a_few_centimetres() -> None:
    layout = solve_layout(load_layout_file(LAYOUT_PATH))

    assert max(abs(r) for r in layout.residuals_cm.values()) < 5


def test_arm_yaw_comes_from_layout_file() -> None:
    raw = load_layout_file(LAYOUT_PATH).model_dump()
    raw["arms"]["left"]["yaw_degrees"] = 30

    layout = solve_layout(LayoutFile.model_validate(raw))

    assert layout.arms["left"].yaw_radians == pytest.approx(math.radians(30))
    assert layout.arms["right"].yaw_radians == pytest.approx(0)


def test_missing_distance_names_the_pair() -> None:
    raw = load_layout_file(LAYOUT_PATH).model_dump()
    raw["distances"] = [
        d for d in raw["distances"] if set(d["between"]) != {"crate", "camera"}
    ]

    with pytest.raises(ValueError, match=r"camera.*crate|crate.*camera"):
        LayoutFile.model_validate(raw)


def test_crate_in_line_with_both_arms_is_rejected() -> None:
    # WHY: Arms 56 cm apart with the crate exactly between them: left and right are undefined.
    in_line: dict[tuple[PointName, PointName], float] = {
        ("left_arm", "right_arm"): 56,
        ("left_arm", "crate"): 28,
        ("right_arm", "crate"): 28,
        ("crate", "camera"): 31,
        ("left_arm", "camera"): math.hypot(28, 31),
        ("right_arm", "camera"): math.hypot(28, 31),
    }

    with pytest.raises(ValueError, match="line through both arm bases"):
        solve_layout(layout_with_distances(in_line))
