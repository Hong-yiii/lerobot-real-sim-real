# WHY: The red-to-white log air pass for the real table, in strict turns, built
# on real_table.py. Red (left) picks the log's near end, lifts it and holds it at
# the pass point with the free end towards white; white (right) grips the free
# end; red lets go and backs away; white drops the log in the crate.
# ROBOT-SAFETY: Every pose is previewed on the real stations before anything
# moves, and the run stops before any motion if one is unreachable. Only one arm
# moves at a time (real_table.py refuses anything else). --until stops after a
# stage so a person can check each stage before the next.
#   uv run --project examples/mujoco_sim --locked python hackathon/real_airpass.py            # plan only
#   uv run --project examples/mujoco_sim --locked python hackathon/real_airpass.py --move --until pick
import asyncio
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cyclopts
from real_table import RealTable, connect_real_table

from hebbian_rua.client.contract.station_api import (
    ActionSequenceCompleted,
    ActionSequenceGripper,
    ActionSequenceJointsMovement,
    ActionSequenceMove,
    ActionSequenceRequest,
    ActionSequenceStep,
    GraspOrientation,
)
from hebbian_rua.client.station_types import CommandResult

Point2 = tuple[float, float]
Stage = Literal["pick", "carry", "approach", "receive", "release", "drop"]
STAGES: tuple[Stage, ...] = ("pick", "carry", "approach", "receive", "release", "drop")

# CONSTRAINT: Table frame from crate_scene/layout.toml (cm from the camera corner).
CALIBRATION = Path(__file__).resolve().parent / "real_scene" / "calibration.json"


def calibrated(key: str, fallback: Point2) -> Point2:
    # WHY: calibrate_bases.py measures the real arms; the layout values are the fallback.
    if CALIBRATION.exists():
        value = json.loads(CALIBRATION.read_text()).get("solution", {}).get(key)
        if value:
            return (float(value[0]), float(value[1]))
    return fallback


RED_BASE: Point2 = calibrated("left", (0.7273, 0.0625))
WHITE_BASE: Point2 = calibrated("right", (0.5525, 0.5888))
CRATE_CENTRE: Point2 = calibrated("crate", (0.353, 0.189))
CRATE_HALF: Point2 = (0.125, 0.075)
CRATE_WALL_M = 0.01
CRATE_HEIGHT_M = 0.10
# CONSTRAINT: The measured 10 x 3 x 1.2 cm log standing on its narrow face (as in\n# Hongyi's sim), so the jaws close across 1.2 cm; the tool point sits 1.7 cm inside
# the fixed jaw, and the grip height matches the simulator's bar grasp.
LOG_HALF_LENGTH_M = 0.05
GRIP_REACH_M = 0.035
PAD_OFFSET_M = 0.017
TABLE_GRIP_Z_M = 0.015
# CONSTRAINT: Probed on the real stations: red holds a straight-down grasp only up
# to about 3 cm, white up to about 7 cm, so the hand-over is 1.5 cm above the table.
AIR_Z_M = 0.03
# CONSTRAINT: On the real table the two arms disagree by about 1.3 cm, and a receiver
# 1.5 cm from the free end landed on the very end; 5 cm between the grips (red 3.5 cm
# inside the end) took the log cleanly. The test keeps that margin at 3 cm or more.
GRIP_SPACING_M = 0.05
APPROACH_HEIGHTS = (0.07, 0.06, 0.05, 0.045, 0.04)
DONOR_BACK_OFF_M = 0.04
CLEAR_Z_M = 0.16
# CONSTRAINT: Red's 5 V supply trips when it carries the log high or far out, so it
# drops from the lowest height where the hanging log clears the crate rim.
HANGING_LOG_M = 2 * LOG_HALF_LENGTH_M - (LOG_HALF_LENGTH_M + GRIP_REACH_M - GRIP_SPACING_M)
DROP_Z_M = CRATE_HEIGHT_M + HANGING_LOG_M + 0.025
SLOW = 0.25
CARRY = 0.35
# CONSTRAINT: An opening below this after closing means the jaws met nothing.
EMPTY_GRIP_OPENING = 0.03
# CONSTRAINT: The red arm's 5 V supply sagged to 3.7 V when its gripper opened at full
# speed and tripped the 4.5 V floor. Grippers move slowly and open only as far as the
# 1.2 cm log needs, so the current spike stays small.
GRIPPER_SPEED = {"right": 0.6, "left": 0.3}
OPEN = 0.6
# CONSTRAINT: The log lying flat (3 cm across, 1.2 cm tall) needs wider jaws and a
# lower grip; red still opens slowly so its 5 V supply holds.
FLAT_GRIP_HEIGHTS = (0.008, 0.010, 0.012)
WIDE_OPEN = {"right": 0.9, "left": OPEN}
RED_SPEED = 0.1


def angle_of(vector: Point2) -> float:
    return math.atan2(vector[1], vector[0])


def unit(angle: float) -> Point2:
    return math.cos(angle), math.sin(angle)


def rotate(vector: Point2, angle: float) -> Point2:
    c, s = math.cos(angle), math.sin(angle)
    return c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]


def along(point: Point2, angle: float, distance: float) -> Point2:
    u = unit(angle)
    return point[0] + distance * u[0], point[1] + distance * u[1]


def tool_from_grip(grip: Point2, yaw: float) -> Point2:
    return along(grip, yaw, PAD_OFFSET_M)


def grip_from_tool(tool: Point2, yaw: float) -> Point2:
    return along(tool, yaw, -PAD_OFFSET_M)


def yaw_turning_free_end_to(free: Point2, yaw: float, direction: float) -> float:
    return yaw + direction - angle_of(free)


def pass_points(donor_grip: Point2, *, direction: float, reach: float) -> tuple[Point2, Point2, Point2]:
    return donor_grip, along(donor_grip, direction, reach), along(donor_grip, direction, 2 * reach)


def log_ahead_of_tool(tool: Point2, *, jaw_yaw: float, facing: float, ahead: float) -> tuple[Point2, float]:
    # WHY: A log lying across the jaw line, ahead of closed jaws, has its axis along
    # the jaw yaw and its centre `ahead` in front of the point between the jaws.
    return along(grip_from_tool(tool, jaw_yaw), facing, ahead), jaw_yaw


def pickup_grip(
    centre: Point2, log_axis: float, *, end: int, side: int, pass_axis: float
) -> tuple[Point2, float, float]:
    # INVARIANT: The donor grips GRIP_REACH from the centre and turns its jaws by the
    # angle that brings the centre onto the pass axis on the receiver's side.
    end_angle = log_axis if end > 0 else log_axis + math.pi
    grip = along(centre, end_angle, GRIP_REACH_M)
    pick_yaw = end_angle + side * math.pi / 2
    return grip, pick_yaw, pick_yaw + pass_axis - end_angle


def log_inside_crate(*, centre: Point2, direction: float, margin: float = 0.01) -> bool:
    limit_x = CRATE_HALF[0] - CRATE_WALL_M - margin
    limit_y = CRATE_HALF[1] - CRATE_WALL_M - margin
    ends = (along(centre, direction, LOG_HALF_LENGTH_M), along(centre, direction, -LOG_HALF_LENGTH_M))
    return all(
        abs(x - CRATE_CENTRE[0]) <= limit_x and abs(y - CRATE_CENTRE[1]) <= limit_y for x, y in ends
    )


@dataclass(frozen=True)
class Move:
    arm: str
    step: str
    position: tuple[float, float, float]
    yaw: float
    speed: float
    joints: list[float] | None = None


@dataclass(frozen=True)
class Grip:
    arm: str
    step: str
    opening: float
    expect_object: bool = False


Action = Move | Grip


async def project(table: RealTable, move: Move) -> Move:
    grasp = GraspOrientation(approach="down", jaw_yaw_radians=move.yaw)
    preview = await table.arm(move.arm).preview_pose(list(move.position), grasp)
    outcome = getattr(preview, "outcome", None)
    pose = getattr(outcome, "pose", None)
    if pose is None or getattr(outcome, "kind", "") != "projected":
        raise RuntimeError(f"{move.arm} {move.step}: RUA cannot reach {move.position}: {preview}")
    close = outcome.within_tolerance or (
        pose.position_error_meters <= 0.003
        and (pose.orientation_error_radians or 0.0) <= 0.03
    )
    if not close:
        raise RuntimeError(
            f"{move.arm} {move.step}: nearest pose misses {move.position} by "
            f"{pose.position_error_meters * 1000:.0f} mm"
        )
    return Move(**{**move.__dict__, "joints": list(pose.joints)})


async def first_reachable(table: RealTable, options: list[list[Move]]) -> list[Move]:
    failures = []
    for moves in options:
        try:
            return [await project(table, move) for move in moves]
        except RuntimeError as error:
            failures.append(str(error))
    raise RuntimeError("No reachable option:\n  " + "\n  ".join(failures))


def pass_geometry(heading_deg: float, reach_m: float) -> tuple[Point2, float, Point2, Point2]:
    # WHY: Both arms can only hold a straight-down grasp near table level, so the
    # pass happens low: red's grip G, the log pointing at white, white's grip 9.2 cm on.
    grip = along(RED_BASE, math.radians(heading_deg), reach_m)
    axis = angle_of((WHITE_BASE[0] - grip[0], WHITE_BASE[1] - grip[1]))
    _, centre, receiver = pass_points(grip, direction=axis, reach=GRIP_SPACING_M / 2)
    return grip, axis, centre, receiver


async def highest(
    table: RealTable, arm: str, step: str, xy: Point2, yaw: float, heights: tuple[float, ...], speed: float = SLOW
) -> Move:
    failures = []
    for z in heights:
        try:
            return await project(table, Move(arm, step, (*xy, z), yaw, speed))
        except RuntimeError as error:
            failures.append(str(error))
    raise RuntimeError(f"{arm} {step}: no reachable height: {failures[-1]}")


async def position_only(table: RealTable, move: Move) -> Move:
    preview = await table.arm(move.arm).preview_pose(list(move.position), None)
    outcome = getattr(preview, "outcome", None)
    pose = getattr(outcome, "pose", None)
    if pose is None or pose.position_error_meters > 0.005:
        raise RuntimeError(f"{move.arm} {move.step}: cannot reach {move.position}: {preview}")
    return Move(**{**move.__dict__, "joints": list(pose.joints)})


async def drop_over_crate(table: RealTable, arm: str, yaw: float) -> Move:
    base = RED_BASE if arm == "left" else WHITE_BASE
    spots = sorted(
        (
            (CRATE_CENTRE[0] + dx, CRATE_CENTRE[1] + dy)
            for dx in (0.09, 0.075, 0.06, 0.03, 0.0, -0.03, -0.06, -0.09)
            for dy in (0.05, 0.04, 0.0, -0.04, -0.05)
        ),
        key=lambda spot: math.dist(spot, base),
    )
    failures = []
    for spot in spots:
        try:
            return await position_only(table, Move(arm, "over_crate", (*spot, DROP_Z_M), yaw, CARRY))
        except RuntimeError as error:
            failures.append(str(error))
    raise RuntimeError(f"{arm} cannot reach over the crate: {failures[-1]}")


async def plan(
    table: RealTable, heading_deg: float, reach_m: float, donor: str
) -> tuple[Point2, float, list[tuple[Stage, Action]]]:
    receiver = "left" if donor == "right" else "right"
    red_grip, axis, centre, white_grip = pass_geometry(heading_deg, reach_m)
    grips = {"left": red_grip, "right": white_grip}
    # INVARIANT: Each arm backs away along the log towards its own side.
    away = {"left": axis + math.pi, "right": axis}
    bases = {"left": RED_BASE, "right": WHITE_BASE}

    def top_down(arm: str, step: str, z: float, side: int) -> Move:
        yaw = axis + side * math.pi / 2
        return Move(arm, step, (*tool_from_grip(grips[arm], yaw), z), yaw, SLOW)

    held = await first_reachable(
        table,
        [[top_down(donor, "at_log", TABLE_GRIP_Z_M, side), top_down(donor, "lift_clear", AIR_Z_M, side)] for side in (1, -1)],
    )
    donor_yaw = held[0].yaw
    donor_above = await highest(table, donor, "above_log", held[0].position[:2], donor_yaw, APPROACH_HEIGHTS)
    taking = (await first_reachable(table, [[top_down(receiver, "at_free_end", AIR_Z_M, side)] for side in (1, -1)]))[0]
    receiver_above = await highest(table, receiver, "above_free_end", taking.position[:2], taking.yaw, APPROACH_HEIGHTS)
    back = along(grips[donor], away[donor], DONOR_BACK_OFF_M)
    donor_back = await project(table, Move(donor, "slide_back", (*tool_from_grip(back, donor_yaw), AIR_Z_M), donor_yaw, SLOW))
    toward_log = angle_of((grips[donor][0] - bases[donor][0], grips[donor][1] - bases[donor][1]))
    donor_up = await position_only(table, Move(donor, "clear_up", (*along(bases[donor], toward_log, 0.15), CLEAR_Z_M), donor_yaw, CARRY))
    receiver_up = await position_only(table, Move(receiver, "lift_log", (*taking.position[:2], CLEAR_Z_M), taking.yaw, SLOW))
    drop = await drop_over_crate(table, receiver, taking.yaw)
    actions: list[tuple[Stage, Action]] = [
        ("pick", Grip(donor, "open", OPEN)),
        ("pick", donor_above),
        ("pick", held[0]),
        ("pick", Grip(donor, "close_on_log", 0.0, expect_object=True)),
        ("pick", held[1]),
        ("receive", Grip(receiver, "open", OPEN)),
        ("receive", receiver_above),
        ("receive", taking),
        ("receive", Grip(receiver, "close_on_log", 0.0, expect_object=True)),
        ("release", Grip(donor, "let_go", OPEN)),
        ("release", donor_back),
        ("release", donor_up),
        ("drop", receiver_up),
        ("drop", drop),
        ("drop", Grip(receiver, "drop", OPEN)),
    ]
    return centre, axis, actions


async def plan_from_donor_view(
    table: RealTable, heading_deg: float, reach_m: float, donor: str, ahead_m: float,
    grip_options: tuple[tuple[int, int], ...] = ((1, 1), (1, -1), (-1, 1), (-1, -1)),
) -> tuple[Point2, float, list[tuple[Stage, Action]]]:
    # WHY: The donor's closed jaws were placed pointing at a log lying flat across
    # its jaw line; its tool pose locates the log better than any table mark.
    receiver = "left" if donor == "right" else "right"
    state = await table.arm(donor).state()
    tool = (state.tool.position[0], state.tool.position[1])
    jaw_yaw = state.tool.orientation.jaw_yaw_radians
    base = RED_BASE if donor == "left" else WHITE_BASE
    outward = angle_of((tool[0] - base[0], tool[1] - base[1]))
    facing = max((jaw_yaw + math.pi / 2, jaw_yaw - math.pi / 2), key=lambda a: math.cos(a - outward))
    centre, log_axis = log_ahead_of_tool(tool, jaw_yaw=jaw_yaw, facing=facing, ahead=ahead_m)
    red_grip, axis, _, white_grip = pass_geometry(heading_deg, reach_m)
    donor_pass, receiver_grip = (white_grip, red_grip) if donor == "right" else (red_grip, white_grip)
    pass_axis = axis if donor == "right" else axis + math.pi
    failures = []
    # WHY: Try the grips needing the least wrist turn first.
    options = sorted(
        grip_options,
        key=lambda o: abs(math.remainder(pickup_grip(centre, log_axis, end=o[0], side=o[1], pass_axis=pass_axis)[1] - jaw_yaw, 2 * math.pi)),
    )
    for end, side in options:
        grip, pick_yaw, pass_yaw = pickup_grip(centre, log_axis, end=end, side=side, pass_axis=pass_axis)
        try:
            at_log = None
            for z in FLAT_GRIP_HEIGHTS:
                try:
                    at_log = await project(table, Move(donor, "at_log", (*tool_from_grip(grip, pick_yaw), z), pick_yaw, SLOW))
                    break
                except RuntimeError as error:
                    failures.append(str(error))
            if at_log is None:
                continue
            above = await highest(table, donor, "above_log", at_log.position[:2], pick_yaw, APPROACH_HEIGHTS)
            lifted = await highest(table, donor, "lift", at_log.position[:2], pick_yaw, APPROACH_HEIGHTS)
            pass_tool = tool_from_grip(donor_pass, pass_yaw)
            over_pass = await highest(table, donor, "over_pass", pass_tool, pass_yaw, APPROACH_HEIGHTS)
            holding = await project(table, Move(donor, "hold_at_pass", (*pass_tool, AIR_Z_M), pass_yaw, SLOW))
            break
        except RuntimeError as error:
            failures.append(str(error))
    else:
        raise RuntimeError("The donor cannot pick this log and carry it:\n  " + "\n  ".join(failures[-4:]))

    def receiver_at(step: str, z: float, s: int) -> Move:
        yaw = axis + s * math.pi / 2
        return Move(receiver, step, (*tool_from_grip(receiver_grip, yaw), z), yaw, speed[receiver])

    speed = {"right": SLOW, "left": RED_SPEED}

    taking = (await first_reachable(table, [[receiver_at("at_free_end", AIR_Z_M, s)] for s in (1, -1)]))[0]
    receiver_above = await highest(
        table, receiver, "above_free_end", taking.position[:2], taking.yaw, APPROACH_HEIGHTS, speed[receiver]
    )
    back = along(donor_pass, pass_axis, DONOR_BACK_OFF_M)
    donor_back = await project(table, Move(donor, "slide_back", (*tool_from_grip(back, pass_yaw), AIR_Z_M), pass_yaw, SLOW))
    toward = angle_of((donor_pass[0] - base[0], donor_pass[1] - base[1]))
    donor_up = await position_only(table, Move(donor, "clear_up", (*along(base, toward, 0.15), CLEAR_Z_M), pass_yaw, CARRY))
    receiver_up = await position_only(table, Move(receiver, "lift_log", (*taking.position[:2], DROP_Z_M), taking.yaw, speed[receiver]))
    drop = replace(await drop_over_crate(table, receiver, taking.yaw), speed=speed[receiver])
    print(f"Log seen at ({100 * centre[0]:.1f}, {100 * centre[1]:.1f}) cm along {math.degrees(log_axis):.0f} deg; "
          f"{donor} grips at ({100 * grip[0]:.1f}, {100 * grip[1]:.1f}) cm, jaw {math.degrees(pick_yaw):.0f} -> {math.degrees(pass_yaw):.0f} deg.")
    actions: list[tuple[Stage, Action]] = [
        ("pick", Grip(donor, "open", WIDE_OPEN[donor])),
        ("pick", above),
        ("pick", at_log),
        ("pick", Grip(donor, "close_on_log", 0.0, expect_object=True)),
        ("pick", lifted),
        ("carry", over_pass),
        ("carry", holding),
        ("approach", Grip(receiver, "open", WIDE_OPEN[receiver])),
        ("approach", receiver_above),
        ("receive", taking),
        ("receive", Grip(receiver, "close_on_log", 0.0, expect_object=True)),
        ("release", Grip(donor, "let_go", WIDE_OPEN[donor])),
        ("release", donor_back),
        ("release", donor_up),
        ("drop", receiver_up),
        ("drop", drop),
        ("drop", Grip(receiver, "drop", WIDE_OPEN[receiver])),
    ]
    return centre, axis, actions


LAST_PLAN = Path(__file__).resolve().parent / "real_scene" / "last_plan.json"


def save_plan(actions: list[tuple[Stage, Action]]) -> None:
    LAST_PLAN.write_text(json.dumps([{"stage": st, "kind": type(a).__name__, **a.__dict__} for st, a in actions], indent=1))


def load_plan() -> list[tuple[Stage, Action]]:
    # INVARIANT: A resumed run executes exactly the plan the first stages ran, since
    # the arms' live poses after a pick no longer describe where the log was.
    actions: list[tuple[Stage, Action]] = []
    for entry in json.loads(LAST_PLAN.read_text()):
        stage, kind = entry.pop("stage"), entry.pop("kind")
        if kind == "Move":
            entry["position"] = tuple(entry["position"])
            actions.append((stage, Move(**entry)))
        else:
            actions.append((stage, Grip(**entry)))
    return actions


def describe(action: Action) -> str:
    if isinstance(action, Grip):
        return f"{action.arm:5} gripper {action.step} -> {action.opening:.1f}"
    x, y, z = action.position
    return (
        f"{action.arm:5} {action.step:16} to ({100 * x:5.1f}, {100 * y:5.1f}, {100 * z:4.1f}) cm, "
        f"jaw {math.degrees(action.yaw):6.1f} deg, speed {action.speed}"
    )


def require_completed(result: object, what: str) -> None:
    if not getattr(result, "completed", False) or getattr(result, "was_limited", False):
        raise RuntimeError(f"{what}: {getattr(result, 'outcome', result)}: {getattr(result, 'detail', '')}")


def sequence_for(action: Action) -> ActionSequenceRequest:
    # WHY: Every motion goes through RUA's action-sequence primitive, as in Hongyi's
    # sim runner, so the station admits and supervises each step.
    if isinstance(action, Grip):
        command = ActionSequenceGripper(gripper_opening=action.opening, max_joint_speed=GRIPPER_SPEED[action.arm])
    else:
        if action.joints is None:
            raise RuntimeError(f"{action.arm} {action.step} was not previewed")
        command = ActionSequenceMove(
            goal=ActionSequenceJointsMovement(joints=action.joints), max_joint_speed=action.speed
        )
    return ActionSequenceRequest(steps=[ActionSequenceStep(arms={action.arm: command})])


async def run_sequence(lease: object, action: Action) -> None:
    execution = await lease.start_sequence_execution(sequence_for(action))  # type: ignore[attr-defined]
    record = await execution.wait()
    if not isinstance(record.phase, ActionSequenceCompleted):
        raise RuntimeError(f"{action.arm} {action.step}: {record.phase}")
    for arm_record in record.steps[0]:
        require_completed(CommandResult(arm_record.record), f"{action.arm} {action.step}")


async def perform(table: RealTable, lease: object, action: Action) -> None:
    await run_sequence(lease, action)
    await asyncio.sleep(0.4 if isinstance(action, Grip) else 0.2)
    if isinstance(action, Grip) and action.expect_object:
        opening = (await table.arm(action.arm).state()).gripper_opening
        print(f"        gripper opening after close: {opening:.2f}", flush=True)
        if opening < EMPTY_GRIP_OPENING:
            raise RuntimeError(f"The {action.arm} gripper closed on nothing ({opening:.2f})")


async def execute(table: RealTable, actions: list[tuple[Stage, Action]], until: Stage, start: Stage = "pick") -> None:
    async with table.holding_lease("real air pass") as lease:
        for name in ("left", "right"):
            mode = (await table.arm(name).state()).mode.value
            if mode == "disabled":
                require_completed(await table.arm(name).enable(), f"enable {name}")
            elif mode != "holding":
                raise RuntimeError(f"The {name} arm is {mode}; it must be holding or disabled to start.")
        first = STAGES.index(start)
        for index, (stage, action) in enumerate(actions):
            if STAGES.index(stage) < first:
                continue
            print(f"[{stage}] {describe(action)}", flush=True)
            await perform(table, lease, action)
            stage_ends = index + 1 == len(actions) or actions[index + 1][0] != stage
            if stage == until and stage_ends:
                print(f"Stopped after stage '{until}' as asked; both arms holding.", flush=True)
                return
        print("Air pass finished.", flush=True)


command_line = cyclopts.App(help="Log air pass on the real table (white to red by default), in strict turns.")


@command_line.default
def main(
    *,
    donor: Literal["right", "left"] = "right",
    heading_deg: float = 125.0,
    reach_cm: float = 20.5,
    move: bool = False,
    until: Stage = "drop",
    start: Stage = "pick",
    show_log_spot: bool = False,
    log_ahead_cm: float | None = None,
) -> None:
    async def run() -> None:
        async with connect_real_table() as table:
            if start != "pick":
                actions = load_plan()
                print(f"Resuming the saved plan {LAST_PLAN} from stage '{start}'.")
                if move:
                    await execute(table, actions, until, start)
                return
            if log_ahead_cm is None:
                centre, axis, actions = await plan(table, heading_deg, reach_cm / 100, donor)
            else:
                centre, axis, actions = await plan_from_donor_view(table, heading_deg, reach_cm / 100, donor, log_ahead_cm / 100)
            save_plan(actions)
            print(
                "Plan: every pose below previewed reachable on the real stations.\n"
                f"{'White' if donor == 'right' else 'Red'} passes to {'red' if donor == 'right' else 'white'}. "
                f"Stand the log on its narrow face with its centre at x = {100 * centre[0]:.1f} cm, "
                f"y = {100 * centre[1]:.1f} cm, long side pointing at {math.degrees(axis):.0f} deg "
                "(the line between the two arms; frame of airpass-placement.png)."
            )
            for stage, action in actions:
                print(f"  [{stage:7}] {describe(action)}")
            if show_log_spot:
                # WHY: The donor's open jaws, held above the pickup spot, show where the
                # log goes better than coordinates in a frame nobody can see.
                async with table.holding_lease("show log spot") as lease:
                    for _, action in actions[:2]:
                        print(describe(action), flush=True)
                        await perform(table, lease, action)
                print("The donor's open jaws are over the log spot: slide the log in under them, thin edge between the jaws.")
                return
            if not move:
                print("Plan only. Pass --move (and optionally --until pick|receive|release) to run it.")
                return
            await execute(table, actions, until, start)

    try:
        asyncio.run(run())
    except RuntimeError as error:
        print(json.dumps({"status": "stopped", "reason": str(error)}))
        raise SystemExit(1) from error


if __name__ == "__main__":
    command_line()
