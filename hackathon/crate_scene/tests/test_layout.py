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
    move_camera_right_arm_inward,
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


def side_of(
    origin: tuple[float, float],
    through: tuple[float, float],
    point: tuple[float, float],
) -> float:
    to_line = np.subtract(through, origin)
    to_point = np.subtract(point, origin)
    return float(to_line[0] * to_point[1] - to_line[1] * to_point[0])


@settings(max_examples=200, deadline=None)
@given(st.tuples(point, point, point, point))
def test_solver_recovers_any_consistent_table(
    coordinates: tuple[tuple[float, float], ...],
) -> None:
    truth = dict(zip(POINTS, coordinates, strict=True))
    for a, b in itertools.combinations(POINTS, 2):
        assume(math.dist(truth[a], truth[b]) > 0.1)
    camera_to_right = math.dist(truth["camera"], truth["right_arm"])
    left_offset = side_of(truth["camera"], truth["right_arm"], truth["left_arm"])
    assume(abs(left_offset) / camera_to_right > 0.05)
    distances: dict[tuple[PointName, PointName], float] = {
        (a, b): 100 * math.dist(truth[a], truth[b])
        for a, b in itertools.combinations(POINTS, 2)
    }
    layout_file = layout_with_distances(distances)

    layout = solve_layout(layout_file)

    points = layout.points
    for (a, b), cm in distances.items():
        assert math.dist(points[a], points[b]) == pytest.approx(cm / 100, abs=1e-6)
    # CONSTRAINT: The sketch's frame: camera-to-right-arm line at the configured angle,
    # left arm clockwise of it, everything inside the table by the edge margin.
    to_right = np.subtract(points["right_arm"], points["camera"])
    assert math.degrees(math.atan2(to_right[1], to_right[0])) == pytest.approx(
        layout_file.table.camera_to_right_arm_degrees
    )
    assert side_of(points["camera"], points["right_arm"], points["left_arm"]) < 0
    margin = layout_file.table.edge_margin_cm / 100
    table = layout.table
    for x, y in points.values():
        assert table.x_min + margin - 1e-9 <= x <= table.x_max - margin + 1e-9
        assert table.y_min + margin - 1e-9 <= y <= table.y_max - margin + 1e-9
    assert (table.x_min, table.y_min) == (0.0, 0.0)


def test_measured_table_is_consistent_within_a_few_centimetres() -> None:
    layout = solve_layout(load_layout_file(LAYOUT_PATH))

    assert max(abs(r) for r in layout.residuals_cm.values()) < 5


def test_arms_face_into_the_table_from_their_edges_by_default() -> None:
    layout = solve_layout(load_layout_file(LAYOUT_PATH))

    # CONSTRAINT: Right arm on the far edge faces -y; left arm on the right-hand edge faces -x.
    assert layout.arms["right"].yaw_radians == pytest.approx(-math.pi / 2)
    assert abs(layout.arms["left"].yaw_radians) == pytest.approx(math.pi)


def test_camera_right_base_can_move_toward_the_other_base() -> None:
    layout = solve_layout(load_layout_file(LAYOUT_PATH))
    moved = move_camera_right_arm_inward(layout, 7)
    left = layout.points["left_arm"]
    right = layout.points["right_arm"]
    assert math.dist(left, moved.points["left_arm"]) == pytest.approx(0.07)
    assert math.dist(moved.points["left_arm"], right) == pytest.approx(
        math.dist(left, right) - 0.07
    )
    assert moved.arms["right"] == layout.arms["right"]
    assert moved.arms["left"].yaw_radians == layout.arms["left"].yaw_radians
    assert moved.camera == layout.camera
    assert moved.crate == layout.crate


def test_arm_yaw_from_layout_file_overrides_the_default() -> None:
    raw = load_layout_file(LAYOUT_PATH).model_dump()
    raw["arms"]["left"]["yaw_degrees"] = 150

    layout = solve_layout(LayoutFile.model_validate(raw))

    assert layout.arms["left"].yaw_radians == pytest.approx(math.radians(150))


def test_missing_distance_names_the_pair() -> None:
    raw = load_layout_file(LAYOUT_PATH).model_dump()
    raw["distances"] = [
        d for d in raw["distances"] if set(d["between"]) != {"crate", "camera"}
    ]

    with pytest.raises(ValueError, match=r"camera.*crate|crate.*camera"):
        LayoutFile.model_validate(raw)


def test_left_arm_in_line_with_camera_and_right_arm_is_rejected() -> None:
    # WHY: Left arm exactly between the camera and the right arm: the table's sides are undefined.
    in_line: dict[tuple[PointName, PointName], float] = {
        ("camera", "right_arm"): 80,
        ("camera", "left_arm"): 40,
        ("left_arm", "right_arm"): 40,
        ("crate", "camera"): math.hypot(40, 20),
        ("crate", "left_arm"): 20,
        ("crate", "right_arm"): math.hypot(40, 20),
    }

    with pytest.raises(ValueError, match="line from the camera to the right arm"):
        solve_layout(layout_with_distances(in_line))
