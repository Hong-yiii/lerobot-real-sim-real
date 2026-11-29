# WHY: Lets a crate-scene candidate written for the bimanual simulator drive the
# real table, which RUA 0.1.11 serves as two single-arm stations. `left` is the
# red arm and `right` the white arm. Each real station carries its table-frame
# base pose in its profile (real_profiles.py), so RUA converts poses exactly as
# in the simulator.
# ROBOT-SAFETY: Strict turns. A step that moves both arms is refused, and an arm
# moves only while the other is holding or disabled. With RUA_REAL_PREVIEW_ONLY=1
# every motion is refused after it is described, so a run only previews poses.
import os
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ActionSequenceRequest, StationState
from hebbian_rua.client.station_client import Arm, Lease, LeasedArm, SequenceExecution

STATION_ARM = "arm"
STILL_MODES = frozenset({"disabled", "holding"})
PREVIEW_ONLY = "RUA_REAL_PREVIEW_ONLY"


@dataclass(frozen=True)
class RealArm:
    station: str
    media: str
    robot: str


REAL_ARMS = {
    "left": RealArm("http://127.0.0.1:8794", "http://127.0.0.1:8782", "so101-5B3E090792"),
    "right": RealArm("http://127.0.0.1:8792", "http://127.0.0.1:8781", "so101-5B7B009458"),
}


class StrictTurnsError(RuntimeError):
    pass


def single_arm(request: ActionSequenceRequest) -> str:
    names: set[str] = set()
    for index, step in enumerate(request.steps):
        if len(step.arms) > 1:
            raise StrictTurnsError(
                f"Step {index} moves both arms ({', '.join(step.arms)}). The real table "
                "runs strict turns: split it into one step per arm."
            )
        names.update(step.arms)
    if len(names) != 1:
        raise StrictTurnsError(
            f"A sequence must move exactly one arm; this one moves {sorted(names) or 'none'}. "
            "Send one sequence per arm."
        )
    return names.pop()


def for_station(request: ActionSequenceRequest) -> ActionSequenceRequest:
    steps = [
        step.model_copy(update={"arms": {STATION_ARM: move for move in step.arms.values()}})
        for step in request.steps
    ]
    return request.model_copy(update={"steps": steps})


def wiring_problem(side: str, *, robot: str, has_base_pose: bool) -> str | None:
    expected = REAL_ARMS[side]
    if robot != expected.robot:
        return (
            f"The {side} station at {expected.station} serves {robot}, not "
            f"{expected.robot}. Restart each station with its own --so101-serial."
        )
    if not has_base_pose:
        return (
            f"The {side} station has no table-frame base pose, so table targets would "
            "land in the arm's own frame. Start it with the profile from "
            "hackathon/real_profiles.py."
        )
    return None


@dataclass(frozen=True)
class PreviewSkip:
    completed: bool = True
    was_limited: bool = False
    outcome: str = "skipped (preview only)"
    detail: str = "the arm was not powered"


def preview_only() -> bool:
    return os.environ.get(PREVIEW_ONLY) == "1"


class GuardedObserver:
    # ROBOT-SAFETY: Preview runs never power an arm. Previews and state pass through.
    def __init__(self, name: str, arm: Arm) -> None:
        self._name = name
        self._arm = arm

    async def enable(self) -> object:
        if preview_only():
            print(f"[preview] would enable the {self._name} arm", flush=True)
            return PreviewSkip()
        return await self._arm.enable()

    async def disable(self) -> object:
        return await self._arm.disable()

    def __getattr__(self, attribute: str) -> object:
        return getattr(self._arm, attribute)


class RealTable:
    def __init__(self, clients: dict[str, StationClient]) -> None:
        self.clients = clients

    async def state(self) -> StationState:
        states = {side: await client.state() for side, client in self.clients.items()}
        arms = [
            state.arms[0].model_copy(update={"arm": side}) for side, state in states.items()
        ]
        return states["left"].model_copy(update={"arms": arms})

    def arm(self, name: str) -> GuardedObserver:
        return GuardedObserver(name, self.clients[name].arm(STATION_ARM))

    async def other_arm_still(self, name: str) -> None:
        for side, client in self.clients.items():
            if side == name:
                continue
            mode = (await client.state()).arms[0].mode.value
            if mode not in STILL_MODES:
                raise StrictTurnsError(
                    f"The {side} arm is {mode}; the {name} arm waits until it is holding or disabled."
                )

    @asynccontextmanager
    async def holding_lease(self, label: str, **options: object) -> AsyncGenerator["RealLease"]:
        async with AsyncExitStack() as stack:
            leases = {
                side: await stack.enter_async_context(client.holding_lease(label, **options))  # type: ignore[arg-type]
                for side, client in self.clients.items()
            }
            yield RealLease(self, leases)


class GuardedArm:
    def __init__(self, table: RealTable, name: str, arm: LeasedArm) -> None:
        self._table = table
        self._name = name
        self._arm = arm

    async def _cleared(self, action: str) -> None:
        if preview_only():
            raise StrictTurnsError(f"Preview only: the {self._name} arm would {action}.")
        await self._table.other_arm_still(self._name)

    async def move_to_joints(self, joints: list[float], *args: object, **kwargs: object) -> object:
        await self._cleared(f"move to joints {[round(j, 3) for j in joints]}")
        return await self._arm.move_to_joints(joints, *args, **kwargs)  # type: ignore[arg-type]

    async def set_gripper(self, opening: float, *args: object, **kwargs: object) -> object:
        await self._cleared(f"set its gripper to {opening:.2f}")
        return await self._arm.set_gripper(opening, *args, **kwargs)  # type: ignore[arg-type]

    def __getattr__(self, attribute: str) -> object:
        raise StrictTurnsError(
            f"LeasedArm.{attribute} is not cleared for the real table yet; add it to GuardedArm."
        )


class RealLease:
    def __init__(self, table: RealTable, leases: dict[str, Lease]) -> None:
        self._table = table
        self._leases = leases

    def arm(self, name: str) -> GuardedArm:
        return GuardedArm(self._table, name, self._leases[name].arm(STATION_ARM))

    async def start_sequence_execution(self, request: ActionSequenceRequest) -> SequenceExecution:
        name = single_arm(request)
        if preview_only():
            raise StrictTurnsError(
                f"Preview only: the {name} arm would run {len(request.steps)} step(s): "
                f"{request.model_dump_json()[:400]}"
            )
        await self._table.other_arm_still(name)
        return await self._leases[name].start_sequence_execution(for_station(request))


@asynccontextmanager
async def connect_real_table() -> AsyncGenerator[RealTable]:
    async with AsyncExitStack() as stack:
        clients: dict[str, StationClient] = {}
        for side, arm in REAL_ARMS.items():
            client = await stack.enter_async_context(StationClient(arm.station, media_server=arm.media))
            state = await client.state()
            problem = wiring_problem(
                side, robot=state.robot, has_base_pose=state.arms[0].base_pose is not None
            )
            if problem is not None:
                raise RuntimeError(problem)
            clients[side] = client
        yield RealTable(clients)
