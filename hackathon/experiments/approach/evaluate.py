import argparse
import asyncio
import importlib
import json
import os
import random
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
    UnixNanos,
)
from hebbian_rua.client.station_client import Lease
from hebbian_rua.client.station_types import CommandResult

type Goals = dict[str, list[float]]
type Samples = dict[str, dict[UnixNanos, tuple[float, float]]]

ARM_SIGNS = {"left": 1.0, "right": -1.0}
LOW_POSE = [-1.42, 1.35, 0.88, -1.55]
SPEED = 0.55
JOINT_TOLERANCE = 0.05


def step(goals: Goals, speed: float) -> ActionSequenceStep:
    return ActionSequenceStep(
        arms={
            name: ActionSequenceMove(
                goal=ActionSequenceJointsMovement(joints=joints),
                max_joint_speed=speed,
            )
            for name, joints in goals.items()
        }
    )


def holding_targets(state: StationState, goals: Goals) -> bool:
    return {arm.arm for arm in state.arms} == goals.keys() and all(
        arm.mode == ArmMode.holding
        and not (arm.fault or arm.active_trip or arm.interlocks)
        and len(arm.measured_joints) == len(goals[arm.arm])
        and max(
            abs(measured - target)
            for measured, target in zip(
                arm.measured_joints, goals[arm.arm], strict=True
            )
        )
        <= JOINT_TOLERANCE
        for arm in state.arms
    )


def observe(state: StationState, samples: Samples) -> None:
    for arm in state.arms:
        if arm.fault or arm.active_trip or arm.interlocks:
            raise RuntimeError(
                f"Unhealthy {arm.arm}: {arm.fault or arm.active_trip or arm.interlocks}"
            )
        if arm.tool is not None and arm.sampled_unix_nano and arm.measured_joints:
            samples[arm.arm][arm.sampled_unix_nano] = (
                arm.measured_joints[0],
                arm.tool.position[2],
            )


async def motion(
    station: StationClient,
    lease: Lease,
    stages: list[Goals],
    speed: float,
    samples: Samples | None = None,
) -> StationState:
    execution = await lease.start_sequence_execution(
        ActionSequenceRequest(steps=[step(goals, speed) for goals in stages])
    )
    if samples is None:
        result = await execution.wait()
    else:
        async with asyncio.TaskGroup() as tasks:
            operation = tasks.create_task(execution.wait())
            while not operation.done():
                observe(await station.state(), samples)
                await asyncio.sleep(0.02)
        result = operation.result()
    if not isinstance(result.phase, ActionSequenceCompleted) or len(
        result.steps
    ) != len(stages):
        raise RuntimeError(f"Sequence stopped: {result.phase}")
    for records in result.steps:
        if {record.arm for record in records} != ARM_SIGNS.keys():
            raise RuntimeError("Missing arm outcome in coordinated step")
        for entry in records:
            outcome = CommandResult(entry.record)
            if not outcome.completed or outcome.was_limited:
                raise RuntimeError(f"{entry.arm}: {outcome.outcome} {outcome.detail}")
    return await station.wait_for_state(
        lambda state: holding_targets(state, stages[-1])
    )


def lateral_clearance(
    samples: Samples, origins: dict[str, ArmState], goals: Goals
) -> tuple[dict[str, float], dict[str, int]]:
    clearance = {}
    counts = {}
    for name, arm in origins.items():
        start = arm.measured_joints[0]
        travel = goals[name][0] - start
        heights = [
            height
            for pan, height in samples[name].values()
            if 0.15 <= (pan - start) / travel <= 0.85
        ]
        if len(heights) < 5:
            raise RuntimeError(f"{name} produced only {len(heights)} lateral samples")
        clearance[name] = round(1000 * min(heights), 2)
        counts[name] = len(heights)
    return clearance, counts


async def evaluate(seed: int, variant: str) -> dict[str, object]:
    rng = random.Random(seed)
    starts = {
        name: [sign * rng.uniform(-0.09, 0.01), *LOW_POSE]
        for name, sign in ARM_SIGNS.items()
    }
    goals = {
        name: [sign * rng.uniform(0.33, 0.43), *LOW_POSE]
        for name, sign in ARM_SIGNS.items()
    }
    stages = (
        [goals]
        if variant == "direct"
        else importlib.import_module(variant).plan(starts, goals)
    )
    if stages[-1] != goals:
        raise RuntimeError("Candidate changed the scored destination")
    server = os.environ["HEBBIAN_STATION_URL"]
    async with StationClient(server, media_server=server) as station:
        initial = await station.state()
        if (
            initial.robot != "so101-bimanual-mujoco"
            or {arm.arm for arm in initial.arms} != ARM_SIGNS.keys()
        ):
            raise RuntimeError("Expected an isolated bimanual MuJoCo station")
        async with station.holding_lease("approach evaluation") as lease:
            for name in ARM_SIGNS:
                response = await station.arm(name).enable()
                if not response.completed:
                    raise RuntimeError(f"Enable failed for {name}: {response.detail}")
            prepared = await motion(station, lease, [starts], 0.75)
            origins = {arm.arm: arm for arm in prepared.arms}
            samples: Samples = {name: {} for name in ARM_SIGNS}
            start = time.monotonic()
            after = await motion(station, lease, stages, SPEED, samples)
            elapsed = time.monotonic() - start
            clearance, counts = lateral_clearance(samples, origins, goals)
            return {
                "seed": seed,
                "variant": variant,
                "passed": True,
                "clearance_mm": clearance,
                "worst_arm_clearance_mm": min(clearance.values()),
                "lateral_samples": counts,
                "motion_seconds": round(elapsed, 3),
                "stages": len(stages),
                "end_pan_rad": {
                    arm.arm: round(arm.measured_joints[0], 4) for arm in after.arms
                },
            }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    try:
        async with asyncio.timeout(20):
            result = await evaluate(args.seed, args.variant)
    except Exception as error:
        result = {
            "seed": args.seed,
            "variant": args.variant,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }
    result["run_dir"] = os.environ["RUA_RUN_DIR"]
    artifact = Path(os.environ["RUA_RUN_DIR"]) / "approach.json"
    artifact.write_text(json.dumps(result) + "\n")
    print(json.dumps(result))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
