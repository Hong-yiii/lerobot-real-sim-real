import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    ArmMode,
    ArmState,
    StationState,
)
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import (
    CommandResult,
    command_record_finished_unix_nano,
)

ARMS = ("left", "right")
POSTURE = (-1.633, 1.541, 1.255, -1.537)
CASES = {
    "tune-1": (0.06, 0.10, 0.24, 0.18),
    "tune-2": (0.08, 0.08, 0.28, 0.23),
    "tune-3": (0.10, 0.06, 0.32, 0.26),
    "held-1": (0.05, 0.11, 0.26, 0.21),
    "held-2": (0.09, 0.07, 0.30, 0.24),
    "held-3": (0.11, 0.05, 0.34, 0.28),
}


def joint_error(arm: ArmState, target: list[float]) -> float:
    if len(arm.measured_joints) != len(target):
        raise RuntimeError(f"Missing joint feedback from {arm.arm}")
    return max(
        abs(value - goal)
        for value, goal in zip(arm.measured_joints, target, strict=True)
    )


async def settled(
    station: StationClient, goals: dict[str, list[float]], tolerance: float
) -> StationState:
    def ready(state: StationState) -> bool:
        if {arm.arm for arm in state.arms} != set(ARMS):
            raise RuntimeError("Bimanual feedback changed")
        for arm in state.arms:
            if arm.fault or arm.active_trip or arm.interlocks:
                raise RuntimeError(
                    f"{arm.arm}: {arm.fault or arm.active_trip or arm.interlocks}"
                )
        return all(
            arm.mode == ArmMode.holding
            and joint_error(arm, goals[arm.arm]) <= tolerance
            and max(abs(value) for value in arm.measured_joint_velocities) <= 0.05
            for arm in state.arms
        )

    async with asyncio.timeout(4):
        return await station.wait_for_state(ready)


async def move(
    lease: Lease, goals: dict[str, list[float]], cap: float
) -> tuple[dict[str, int], dict[str, int], str]:
    request = ActionSequenceRequest(
        steps=[
            ActionSequenceStep(
                arms={
                    name: ActionSequenceMove(
                        goal=ActionSequenceJointsMovement(joints=goal),
                        max_joint_speed=cap,
                    )
                    for name, goal in goals.items()
                }
            )
        ]
    )
    execution = await lease.start_sequence_execution(request)
    result = await execution.wait()
    if not isinstance(result.phase, ActionSequenceCompleted):
        raise RuntimeError(f"Coordinated motion did not complete: {result.phase}")
    (commands,) = result.steps
    if {entry.arm for entry in commands} != set(ARMS):
        raise RuntimeError("Missing coordinated motion record")
    accepted = {}
    finished = {}
    for entry in commands:
        command = CommandResult(entry.record)
        end = command_record_finished_unix_nano(entry.record)
        if not command.completed or command.was_limited or end is None:
            raise RuntimeError(f"{entry.arm}: {command.outcome} {command.detail}")
        accepted[entry.arm] = int(entry.record.accepted_unix_nano)
        finished[entry.arm] = end
    return accepted, finished, execution.id


async def measure(case: str, speed: float) -> dict[str, object]:
    left_start, right_start, left_travel, right_travel = CASES[case]
    starts = {"left": [left_start, *POSTURE], "right": [right_start, *POSTURE]}
    goals = {
        "left": [left_start + left_travel, *POSTURE],
        "right": [right_start - right_travel, *POSTURE],
    }
    result: dict[str, object] = {
        "case": case,
        "speed_rad_s": speed,
        "reset_targets_rad": starts,
        "goals_rad": goals,
        "run_dir": os.environ["RUA_RUN_DIR"],
    }
    server = os.environ["HEBBIAN_STATION_URL"]
    try:
        async with (
            asyncio.timeout(15),
            StationClient(server, media_server=server) as station,
        ):
            initial = await station.state()
            if initial.robot != "so101-bimanual-mujoco" or {
                arm.arm for arm in initial.arms
            } != set(ARMS):
                raise RuntimeError("Expected the bimanual MuJoCo station")
            async with station.holding_lease("timing comparison") as lease:
                for name in ARMS:
                    enable = await station.arm(name).enable()
                    if not enable.completed:
                        raise RuntimeError(f"Unable to enable {name}: {enable.detail}")
                await move(lease, starts, 0.25)
                reset = await settled(station, starts, 0.02)
                result["reset_measured_rad"] = {
                    arm.arm: arm.measured_joints for arm in reset.arms
                }

                started = time.perf_counter()
                accepted, finished, execution_id = await move(lease, goals, speed)
                final = await settled(station, goals, 0.05)
                result.update(
                    passed=True,
                    elapsed_feedback_s=time.perf_counter() - started,
                    elapsed_controller_s=(
                        max(finished.values()) - min(accepted.values())
                    )
                    / 1e9,
                    finish_skew_s=(max(finished.values()) - min(finished.values()))
                    / 1e9,
                    final_errors_rad={
                        arm.arm: joint_error(arm, goals[arm.arm]) for arm in final.arms
                    },
                    final_measured_rad={
                        arm.arm: arm.measured_joints for arm in final.arms
                    },
                    accepted_unix_ns=accepted,
                    finished_unix_ns=finished,
                    execution_id=execution_id,
                )
    except (RuntimeError, TimeoutError) as error:
        result.update(passed=False, error=f"{type(error).__name__}: {error}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("speed", type=float, nargs="?", default=0.40)
    args = parser.parse_args()
    if not 0 < args.speed <= 0.40:
        parser.error("Speed must be within (0, 0.40] rad/s")
    measured = asyncio.run(measure(args.case, args.speed))
    encoded = json.dumps(measured, sort_keys=True)
    (Path(os.environ["RUA_RUN_DIR"]) / "timing.json").write_text(encoded + "\n")
    print(encoded, flush=True)
    return 0 if measured["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
