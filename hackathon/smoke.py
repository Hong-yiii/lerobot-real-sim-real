import asyncio
import io
import json
import os

from PIL import Image
from run_sim import ARMS

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    ArmMode,
    StationState,
)
from hebbian_rua.client.station_types import CommandResult

# The station profile run_sim.py started, and the three cameras each scene serves.
SCENE_CAMERAS = {
    "so101-bimanual-mujoco": ("sim_overview", "sim_left_wrist", "sim_right_wrist"),
    "so101-two-arm-crate-mujoco": ("sim_scene", "sim_left_wrist", "sim_right_wrist"),
}
PROFILE = os.environ.get("RUA_SCENE", "so101-bimanual-mujoco")
CAMERAS = SCENE_CAMERAS[PROFILE]


async def check_motion() -> dict[str, float]:
    server = os.environ["HEBBIAN_STATION_URL"]
    async with StationClient(server, media_server=server) as station:
        initial = await station.state()
        if initial.robot != PROFILE or {arm.arm for arm in initial.arms} != set(ARMS):
            raise RuntimeError(f"Expected the {PROFILE} station with both arms")
        async with station.holding_lease("bimanual smoke") as lease:
            for name in ARMS:
                enabled = await station.arm(name).enable()
                if not enabled.completed:
                    raise RuntimeError(f"Could not enable {name}: {enabled.detail}")

            start = await station.state()
            before = {arm.arm: arm.measured_joints for arm in start.arms}
            goals = {
                name: [before[name][0] + delta, *before[name][1:]]
                for name, delta in zip(ARMS, (0.14, -0.14), strict=True)
            }
            step = ActionSequenceStep(
                arms={
                    name: ActionSequenceMove(
                        goal=ActionSequenceJointsMovement(joints=joints),
                        max_joint_speed=0.25,
                    )
                    for name, joints in goals.items()
                }
            )
            execution = await lease.start_sequence_execution(
                ActionSequenceRequest(steps=[step])
            )
            result = await execution.wait()
            if not isinstance(result.phase, ActionSequenceCompleted):
                raise RuntimeError(f"Coordinated step failed: {result.phase}")
            (records,) = result.steps
            if {record.arm for record in records} != set(ARMS):
                raise RuntimeError(
                    "The coordinated step did not produce both arm records"
                )
            for entry in records:
                command = CommandResult(entry.record)
                if not command.completed or command.was_limited:
                    raise RuntimeError(
                        f"{entry.arm}: {command.outcome}: {command.detail}"
                    )

            def targets_reached(state: StationState) -> bool:
                return len(state.arms) == len(goals) and all(
                    arm.mode == ArmMode.holding
                    and not (arm.fault or arm.active_trip or arm.interlocks)
                    and len(arm.measured_joints) == len(goals[arm.arm])
                    and all(
                        abs(measured - target) <= 0.05
                        for measured, target in zip(
                            arm.measured_joints, goals[arm.arm], strict=True
                        )
                    )
                    for arm in state.arms
                )

            after = await station.wait_for_state(targets_reached)
            deltas = {
                arm.arm: round(arm.measured_joints[0] - before[arm.arm][0], 4)
                for arm in after.arms
            }
            for camera in CAMERAS:
                frame = await station.camera_jpeg(camera)
                with Image.open(io.BytesIO(frame.jpeg), formats=["JPEG"]) as image:
                    image.verify()
            return deltas


async def main() -> None:
    async with asyncio.timeout(30):
        deltas = await check_motion()
    print(json.dumps({"passed": True, "pan_delta_rad": deltas, "cameras": CAMERAS}))


if __name__ == "__main__":
    asyncio.run(main())
