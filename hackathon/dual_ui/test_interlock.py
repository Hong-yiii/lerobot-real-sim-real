import pytest
from hypothesis import given
from hypothesis import strategies as st
from interlock import STILL_MODES, UNREADABLE, Current, motion_refusal, start_refusal

ARMS = ("red", "white")
MODES = [
    "disabled",
    "holding",
    "moving",
    "faulted",
    "disconnected",
    "reconnected",
    None,
]


def run(state: str) -> dict[str, object]:
    return {"id": f"run-{state}", "phase": {"state": state}}


STILL = {"red": "holding", "white": "holding"}


@pytest.mark.parametrize("state", ["running", "stopping"])
def test_an_active_run_on_the_other_arm_refuses_the_start(state: str) -> None:
    refusal = start_refusal("white", {"red": run(state), "white": None}, STILL)

    assert refusal is not None
    assert "red" in refusal


def test_a_finished_or_missing_run_allows_the_start() -> None:
    assert start_refusal("white", {"red": run("ended"), "white": None}, STILL) is None


def test_the_same_arm_already_running_refuses_a_second_task() -> None:
    refusal = start_refusal("white", {"red": None, "white": run("running")}, STILL)

    assert refusal is not None
    assert "white" in refusal


def test_an_unreachable_agent_counts_as_busy() -> None:
    # WHY: If we cannot tell whether an arm is moving, do not move the other.
    assert start_refusal("white", {"red": UNREADABLE, "white": None}, STILL) is not None


def test_a_manual_move_on_the_other_arm_refuses_a_start() -> None:
    modes = {"red": "moving", "white": "holding"}

    refusal = start_refusal("white", {"red": None, "white": None}, modes)

    assert refusal is not None
    assert "red" in refusal


def test_a_manual_move_is_refused_while_the_same_arm_runs_a_task() -> None:
    refusal = motion_refusal("white", {"red": None, "white": run("running")}, STILL)

    assert refusal is not None
    assert "agent" in refusal


def test_a_manual_move_is_allowed_when_the_other_arm_is_disabled() -> None:
    modes = {"red": "disabled", "white": "holding"}

    assert motion_refusal("white", {"red": None, "white": None}, modes) is None


arm_currents = st.sampled_from(
    [None, run("running"), run("stopping"), run("ended"), UNREADABLE]
)


@given(
    arm=st.sampled_from(ARMS),
    currents=st.fixed_dictionaries(dict.fromkeys(ARMS, arm_currents)),
    modes=st.fixed_dictionaries({name: st.sampled_from(MODES) for name in ARMS}),
)
def test_no_arm_is_cleared_to_move_unless_every_other_arm_is_still_and_idle(
    arm: str, currents: dict[str, Current], modes: dict[str, str | None]
) -> None:
    # INVARIANT: The two stations share a table but not a collision model, so a
    # clearance for one arm means every other arm is still and has no task.
    others = [name for name in ARMS if name != arm]
    for refusal in (
        start_refusal(arm, currents, modes),
        motion_refusal(arm, currents, modes),
    ):
        if refusal is None:
            for other in others:
                assert modes[other] in STILL_MODES
                current = currents[other]
                assert current is None or (
                    isinstance(current, dict) and current["phase"] == {"state": "ended"}
                )
