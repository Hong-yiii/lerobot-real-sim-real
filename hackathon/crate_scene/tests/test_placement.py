import math
from pathlib import Path

import numpy as np
import pytest
from crate_scene.layout import BlocksSpec, load_layout_file, solve_layout
from crate_scene.placement import PlacementImpossible, footprint_radius, place_blocks
from hypothesis import given, settings
from hypothesis import strategies as st

LAYOUT_FILE = load_layout_file(Path(__file__).resolve().parents[1] / "layout.toml")
LAYOUT = solve_layout(LAYOUT_FILE)


def in_crate_frame(x: float, y: float) -> tuple[float, float]:
    crate = LAYOUT.crate
    dx, dy = x - crate.x, y - crate.y
    c, s = math.cos(-crate.yaw_radians), math.sin(-crate.yaw_radians)
    return c * dx - s * dy, s * dx + c * dy


@settings(max_examples=300, deadline=None)
@given(st.integers(min_value=0, max_value=2**32 - 1))
def test_every_block_is_reachable_clear_of_the_crate_and_apart(seed: int) -> None:
    blocks = LAYOUT_FILE.blocks
    placements = place_blocks(LAYOUT, blocks, np.random.default_rng(seed))

    clearance = blocks.clearance_cm / 100
    crate = LAYOUT.crate
    assert [p.name for p in placements] == [b.name for b in blocks.items]
    for placement in placements:
        radius = footprint_radius(placement.size_meters)
        arm_distances = [
            math.hypot(placement.x - arm.x, placement.y - arm.y)
            for arm in LAYOUT.arms.values()
        ]
        assert min(arm_distances) >= blocks.reach_min_cm / 100
        assert any(d <= blocks.reach_max_cm / 100 for d in arm_distances)
        local_x, local_y = in_crate_frame(placement.x, placement.y)
        half_x, half_y = crate.half_extents
        assert (
            abs(local_x) >= half_x + radius + clearance
            or abs(local_y) >= half_y + radius + clearance
        )
        table = LAYOUT.table
        assert table.x_min + radius <= placement.x <= table.x_max - radius
        assert table.y_min + radius <= placement.y <= table.y_max - radius
        assert placement.z == pytest.approx(placement.size_meters[2] / 2)
    for i, a in enumerate(placements):
        for b in placements[i + 1 :]:
            gap = math.hypot(a.x - b.x, a.y - b.y)
            assert gap >= (
                footprint_radius(a.size_meters)
                + footprint_radius(b.size_meters)
                + clearance
            )


def test_same_seed_gives_same_placement() -> None:
    first = place_blocks(LAYOUT, LAYOUT_FILE.blocks, np.random.default_rng(7))
    second = place_blocks(LAYOUT, LAYOUT_FILE.blocks, np.random.default_rng(7))

    assert first == second


def test_crowded_table_fails_with_a_clear_message() -> None:
    blocks = BlocksSpec.model_validate(
        {**LAYOUT_FILE.blocks.model_dump(), "clearance_cm": 100}
    )

    with pytest.raises(PlacementImpossible, match="clearance_cm"):
        place_blocks(LAYOUT, blocks, np.random.default_rng(0))


def test_inverted_reach_band_is_rejected_when_loading() -> None:
    with pytest.raises(ValueError, match="reach_max_cm"):
        BlocksSpec.model_validate(
            {**LAYOUT_FILE.blocks.model_dump(), "reach_max_cm": 5}
        )
