import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    ActionSequenceStopped,
    ArmMode,
    ArmState,
    ExecutionCanceled,
    StationState,
)
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import CommandResult

ARMS = {"left", "right"}
PROFILE = "so101-bimanual-mujoco"
LEASE_LABEL = "MuJoCo cancellation recovery experiment"
NEUTRAL = [-1.63, 1.54, 1.255, -1.537]
CASES = {
    "t1": (0.060, 0.075, 0.36),
    "t2": (0.085, 0.085, 0.38),
    "t3": (0.110, 0.095, 0.40),
    "h1": (0.070, 0.095, 0.37),
    "h2": (0.095, 0.070, 0.39),
    "h3": (0.120, 0.105, 0.41),
}
SETTLED_ERROR = 0.05
SETTLED_SPEED = 0.10
CANCEL_FRACTION = 0.30
RECOVERY_LIMIT_SECONDS = 3.0
MAX_SPEED = 0.30


def healthy(arm: ArmState) -> bool:
    return not (arm.fault or arm.active_trip or arm.interlocks or arm.recovery_issue)


def resting(arm: ArmState) -> bool:
    return (
        healthy(arm)
        and arm.mode == ArmMode.holding
        and arm.active_command is None
        and len(arm.measured_joint_velocities) == 5
        and max(map(abs, arm.measured_joint_velocities)) <= SETTLED_SPEED
    )


def feedback_time(arm: ArmState) -> int:
    return int(arm.sampled_unix_nano.root) if arm.sampled_unix_nano is not None else 0


def error(arm: ArmState, goal: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(arm.measured_joints, goal, strict=True))


def settled(state: StationState, goals: dict[str, list[float]]) -> bool:
    return len(state.arms) == len(ARMS) and all(
        resting(arm) and error(arm, goals[arm.arm]) <= SETTLED_ERROR
        for arm in state.arms
    )


def request(
    goals: dict[str, list[float]], state: StationState
) -> ActionSequenceRequest:
    return ActionSequenceRequest(
        expected_revisions={arm.arm: arm.revision for arm in state.arms},
        steps=[
            ActionSequenceStep(
                arms={
                    name: ActionSequenceMove(
                        goal=ActionSequenceJointsMovement(joints=joints),
                        max_joint_speed=MAX_SPEED,
                    )
                    for name, joints in goals.items()
                }
            )
        ],
    )


async def complete(
    station: StationClient,
    lease: Lease,
    goals: dict[str, list[float]],
    checkpoint: StationState,
) -> StationState:
    execution = await lease.start_sequence_execution(request(goals, checkpoint))
    result = await execution.wait()
    if not isinstance(result.phase, ActionSequenceCompleted):
        raise RuntimeError(f"motion {execution.id} failed: {result.phase}")
    (records,) = result.steps
    if {record.arm for record in records} != ARMS or any(
        not command.completed or command.was_limited
        for command in (CommandResult(entry.record) for entry in records)
    ):
        raise RuntimeError(f"motion {execution.id} omitted an arm or was limited")
    return await station.wait_for_state(lambda state: settled(state, goals))


async def evaluate(case: str, variant: str, output: dict[str, Any]) -> None:
    left, right, excursion = CASES[case]
    start_goals = {"left": [left, *NEUTRAL], "right": [right, *NEUTRAL]}
    final_goals = {
        "left": [left + excursion, *NEUTRAL],
        "right": [right - excursion, *NEUTRAL],
    }
    server = os.environ["HEBBIAN_STATION_URL"]
    async with StationClient(server) as station:
        initial = await station.state()
        if initial.robot != PROFILE or {arm.arm for arm in initial.arms} != ARMS:
            raise RuntimeError("Expected both arms of the bimanual MuJoCo fixture")
        async with station.holding_lease(LEASE_LABEL) as lease:
            for name in sorted(ARMS):
                outcome = await station.arm(name).enable()
                if not outcome.completed:
                    raise RuntimeError(f"enable rejected for {name}: {outcome.detail}")
            start = await complete(station, lease, start_goals, await station.state())
            feedback = {arm.arm: arm.measured_joints for arm in start.arms}
            output["start_joints_rad"] = feedback
            output["target_joints_rad"] = final_goals
            if variant == "control":
                output["stage"] = "uninterrupted"
                end = await complete(station, lease, final_goals, start)
            else:
                output["stage"] = "interruption"
                original = await lease.start_sequence_execution(
                    request(final_goals, start)
                )

                def progress(arm: ArmState) -> float:
                    before = feedback[arm.arm][0]
                    return (arm.measured_joints[0] - before) / (
                        final_goals[arm.arm][0] - before
                    )

                trigger = await station.wait_for_state(
                    lambda state: (
                        len(state.arms) == len(ARMS)
                        and all(
                            arm.mode == ArmMode.moving
                            and healthy(arm)
                            and CANCEL_FRACTION <= progress(arm) <= 0.65
                            for arm in state.arms
                        )
                    )
                )
                output["trigger_progress"] = {
                    arm.arm: progress(arm) for arm in trigger.arms
                }
                samples = {arm.arm: feedback_time(arm) for arm in trigger.arms}
                await original.cancel()
                stopped = await original.wait()
                if not (
                    isinstance(stopped.phase, ActionSequenceStopped)
                    and isinstance(stopped.phase.failure, ExecutionCanceled)
                ):
                    raise RuntimeError(
                        f"expected verified cancellation: {stopped.phase}"
                    )
                hold = await station.wait_for_state(
                    lambda state: (
                        len(state.arms) == len(ARMS)
                        and all(
                            resting(arm) and feedback_time(arm) > samples[arm.arm]
                            for arm in state.arms
                        )
                    )
                )
                output["canceled"] = True
                output["stop_error_rad"] = {
                    arm.arm: error(arm, final_goals[arm.arm]) for arm in hold.arms
                }
                if settled(hold, final_goals):
                    raise RuntimeError(
                        "invalid interruption: both goals already reached"
                    )
                if lease.status.label != LEASE_LABEL or station.lease_lost.is_set():
                    raise RuntimeError("original lease is unavailable")
                output["stage"] = "post_stop"
                started = time.monotonic()
                if variant == "replan":
                    async with asyncio.timeout(RECOVERY_LIMIT_SECONDS):
                        end = await complete(station, lease, final_goals, hold)
                    output["recovery_seconds"] = round(time.monotonic() - started, 3)
                else:
                    await asyncio.sleep(RECOVERY_LIMIT_SECONDS)
                    end = await station.state()
                    if len(end.arms) != len(ARMS) or not all(map(resting, end.arms)):
                        raise RuntimeError("abort did not retain healthy holds")
            output["reached"] = settled(end, final_goals)
            output["end_error_rad"] = {
                arm.arm: round(error(arm, final_goals[arm.arm]), 5) for arm in end.arms
            }
            output["healthy_hold"] = all(map(resting, end.arms))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("variant", choices=("abort", "replan", "control"))
    args = parser.parse_args()
    out: dict[str, Any] = {"case": args.case, "variant": args.variant, "reached": False}
    code = 0
    try:
        asyncio.run(
            asyncio.wait_for(evaluate(args.case, args.variant, out), timeout=14)
        )
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        code = 1
    raw = json.dumps(out, sort_keys=True)
    print(raw, flush=True)
    (Path(os.environ["RUA_RUN_DIR"]) / "recovery-result.json").write_text(raw + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
