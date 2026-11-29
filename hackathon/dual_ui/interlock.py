# ROBOT-SAFETY: The two stations do not know about each other, so nothing in RUA
# stops the arms colliding. An arm may start a task or a manual move only while
# every other arm is still (holding or disabled) and has no task. An arm whose
# state cannot be read counts as moving.
from collections.abc import Mapping
from enum import Enum

ACTIVE_STATES = frozenset({"running", "stopping"})
STILL_MODES = frozenset({"disabled", "holding"})


class Unreadable(Enum):
    ARM_STATE = "unreadable"


UNREADABLE = Unreadable.ARM_STATE

Current = dict[str, object] | None | Unreadable


def is_active(current: Current) -> bool:
    if current is UNREADABLE:
        return True
    if not isinstance(current, dict):
        return False
    phase = current.get("phase")
    return isinstance(phase, dict) and phase.get("state") in ACTIVE_STATES


def _other_arm_refusal(
    arm: str, currents: Mapping[str, Current], modes: Mapping[str, str | None]
) -> str | None:
    for name, current in currents.items():
        if name == arm or not is_active(current):
            continue
        if current is UNREADABLE:
            return f"Cannot read whether the {name} arm's agent is running; not moving the {arm} arm."
        return (
            f"The {name} arm is running a task. Stop it, or wait until it ends "
            f"and is parked, before moving the {arm} arm."
        )
    for name, mode in modes.items():
        if name != arm and mode not in STILL_MODES:
            state = mode or "unreadable"
            return f"The {name} arm is {state}. Wait until it is holding or disabled before moving the {arm} arm."
    return None


def start_refusal(
    arm: str, currents: Mapping[str, Current], modes: Mapping[str, str | None]
) -> str | None:
    if is_active(currents.get(arm)):
        return f"The {arm} arm is already running a task."
    return _other_arm_refusal(arm, currents, modes)


def motion_refusal(
    arm: str, currents: Mapping[str, Current], modes: Mapping[str, str | None]
) -> str | None:
    if is_active(currents.get(arm)):
        return f"The {arm} arm's agent is driving it. Stop the task before moving it by hand."
    return _other_arm_refusal(arm, currents, modes)
