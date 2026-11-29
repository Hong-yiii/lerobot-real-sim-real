import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from crate_scene.layout import load_layout_file
from crate_scene.profile import DEFAULT_LAYOUT
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import TextContent, ToolAnnotations
from pick_place import TRANSFERS, Block, execute_pick_place
from rua_sandbox import CRATE_PROFILE, SCENE_CAMERAS, connect_sandbox, sandbox_profile
from run_opposed_handoff import EndGrasp, run_airpass
from smoke import check_motion

MODEL = "gpt-6.2-sol"
SERVICE_TIER = "fast"
READY_SKILL = "bimanual_readiness"
AIRPASS_REQUEST = {
    "tool": "request_airpass",
    "result": {"block": "bar", "destination": "crate", "status": "queued_for_host"},
}


def transfer_requests(proposals: list[dict]) -> dict[Block, bool]:
    requests: dict[Block, bool] = {}
    pending = None
    for call in proposals:
        result = call["result"]
        block = result.get("block")
        if block not in TRANSFERS or result.get("status") != "queued_for_host":
            raise RuntimeError("Request a supported block in the seed-7 crate scene")
        if call["tool"] == "request_pick" and pending is None and block not in requests:
            pending = block
            requests[block] = False
        elif (
            call["tool"] == "request_place"
            and block == pending
            and result.get("destination") == "crate"
        ):
            requests[block] = True
            pending = None
        else:
            raise RuntimeError("Queue a pick and then a place for each distinct block")
    return requests


def serve(station_url: str, audit: Path) -> None:
    os.environ["HEBBIAN_STATION_URL"] = station_url
    profile = sandbox_profile()
    cameras = SCENE_CAMERAS[profile]
    server = FastMCP("Rua bimanual MuJoCo")
    observed = False
    queued: list[dict] = []

    def record(name: str, result: object) -> None:
        with audit.open("a") as log:
            print(json.dumps({"tool": name, "result": result}), file=log)

    def queue_transfer(name: str, result: dict[str, str]) -> dict[str, str]:
        if not observed:
            raise RuntimeError("Observe the scene before queueing a transfer")
        call = {"tool": name, "result": result}
        transfer_requests([*queued, call])
        record(name, result)
        queued.append(call)
        return result

    @server.tool(
        description="Read both simulated arms and configured objects, with the external and both wrist images. Call before requesting a skill.",
        annotations=ToolAnnotations(readOnlyHint=True),
        structured_output=False,
    )
    async def observe_scene() -> list[TextContent | Image]:
        nonlocal observed
        async with asyncio.timeout(8), connect_sandbox() as station:
            state = await station.state()
            objects = []
            if profile == CRATE_PROFILE:
                layout = load_layout_file(DEFAULT_LAYOUT)
                objects = ["crate", *(block.name for block in layout.blocks.items)]
            report = {
                "fixture": state.robot,
                "scene_camera": cameras[0],
                "configured_objects": objects,
                "arms": {
                    arm.arm: {
                        "mode": arm.mode.value,
                        "joints_rad": arm.measured_joints,
                        "tool_position_m": arm.tool.position if arm.tool else None,
                    }
                    for arm in state.arms
                },
            }
            if profile == CRATE_PROFILE:
                report["seed_7_pick_arms"] = {
                    block: transfer.arm for block, transfer in TRANSFERS.items()
                }
                report["seed_7_handoff"] = {"cube_b": ["right", "left"]}
            frames = [(name, await station.camera_jpeg(name)) for name in cameras]
        report["camera_frames"] = [
            {"name": name, "captured_at_unix_ns": frame.captured_at_unix_ns}
            for name, frame in frames
        ]
        observed = True
        record("observe_scene", report)
        content: list[TextContent | Image] = [
            TextContent(type="text", text=json.dumps(report))
        ]
        for name, frame in frames:
            content.extend(
                [
                    TextContent(type="text", text=name),
                    Image(data=frame.jpeg, format="jpeg"),
                ]
            )
        return content

    @server.tool(
        description="Queue the fixed bimanual readiness check. The authorized host runs it after this agent turn. Use only when the intent calls for readiness or a small coordinated move.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def request_bimanual_readiness() -> dict[str, str]:
        if not observed or queued:
            raise RuntimeError(
                "Observe the scene first and request at most one readiness check"
            )
        proposal = {"skill": READY_SKILL, "status": "queued_for_host"}
        record("request_bimanual_readiness", proposal)
        queued.append({"tool": "request_bimanual_readiness", "result": proposal})
        return proposal

    @server.tool(
        description="Queue a pick of cube_a, cube_b or bar in the seed-7 crate scene. For a transfer, queue its matching place before the next pick.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def request_pick(block: Block) -> dict[str, str]:
        return queue_transfer(
            "request_pick", {"block": block, "status": "queued_for_host"}
        )

    @server.tool(
        description="Queue placement of the block just queued for pick into the crate. The host will place it after verifying the pick.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def request_place(block: Block, destination: Literal["crate"]) -> dict[str, str]:
        return queue_transfer(
            "request_place",
            {"block": block, "destination": destination, "status": "queued_for_host"},
        )

    @server.tool(
        description="Queue an airborne handoff of the bar from the right arm to the left arm, then placement in the crate. The host executes and verifies the sequence after the agent turn.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def request_airpass(
        block: Literal["bar"], destination: Literal["crate"]
    ) -> dict[str, str]:
        if profile != CRATE_PROFILE or not observed or queued:
            raise RuntimeError(
                "Observe the crate scene first and queue only the airpass"
            )
        result = {
            "block": block,
            "destination": destination,
            "status": "queued_for_host",
        }
        record("request_airpass", result)
        queued.append({"tool": "request_airpass", "result": result})
        return result

    server.run(transport="stdio")


def run_agent(
    intent: str,
    allow_readiness_motion: bool,
    allow_pick_place: bool,
    allow_airpass: bool = False,
) -> None:
    station_url = os.environ["HEBBIAN_STATION_URL"]
    run_dir = Path(os.environ["RUA_RUN_DIR"])
    audit = run_dir / "tool-calls.jsonl"
    last_message = run_dir / "agent-answer.txt"
    enabled_tools = ["observe_scene"]
    scope = "This run is observation-only."
    if allow_readiness_motion:
        enabled_tools.append("request_bimanual_readiness")
        scope = (
            "Request the fixed simulated readiness check only if explicitly requested."
        )
    if allow_pick_place:
        enabled_tools.extend(["request_pick", "request_place"])
        scope = (
            "The host has authorized transfers of cube_a, cube_b and bar into the crate. "
            "For each requested block, queue request_pick and then request_place for "
            "that block before starting the next pair. An all-block request needs three "
            "pairs. The host assigns the arms, coordinates the motion and verifies the result."
        )
    if allow_airpass:
        enabled_tools.append("request_airpass")
        scope = (
            "The host can pass the long bar in the air from the right arm to the left "
            "arm, then place it in the crate. If the intent asks for this handoff, "
            'queue request_airpass with block="bar" and destination="crate" once. '
            "White is the right arm and red is the left arm."
        )
    prompt = (
        "Use the Rua MCP tools for the simulated scene. Observe the scene first. "
        f"{scope} "
        "If a requested task needs a missing object or skill, report what is missing. "
        "After queueing anything, report that the host will run it after this turn. User intent: "
        + json.dumps(intent)
    )
    settings = {
        "service_tier": SERVICE_TIER,
        "model_reasoning_effort": "low",
        "web_search": "disabled",
        "mcp_servers.rua.command": sys.executable,
        "mcp_servers.rua.args": [
            str(Path(__file__).resolve()),
            "--serve",
            station_url,
            str(audit),
        ],
        "mcp_servers.rua.required": True,
        "mcp_servers.rua.env.RUA_SCENE": sandbox_profile(),
        "mcp_servers.rua.enabled_tools": enabled_tools,
    }
    command = [
        "codex",
        "exec",
        "--ignore-user-config",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--disable",
        "shell_tool",
        "--disable",
        "unified_exec",
        "--disable",
        "code_mode_host",
        "--disable",
        "code_mode_host_grpc",
        "--color",
        "never",
        "--json",
        "--output-last-message",
        str(last_message),
        "--model",
        MODEL,
    ]
    for key, value in settings.items():
        command.extend(["-c", f"{key}={json.dumps(value)}"])
    command.append("-")

    auth_env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
        auth_env.pop(key, None)
    with (
        (run_dir / "codex-events.jsonl").open("w") as events,
        (run_dir / "codex.log").open("w") as errors,
    ):
        subprocess.run(
            command,
            input=prompt,
            text=True,
            env=auth_env,
            stdout=events,
            stderr=errors,
            timeout=90,
            check=True,
        )
    calls = (
        [json.loads(line) for line in audit.read_text().splitlines()]
        if audit.is_file()
        else []
    )
    if not calls or calls[0]["tool"] != "observe_scene":
        raise RuntimeError("The agent did not observe the Rua sandbox")
    proposals = [call for call in calls if call["tool"] != "observe_scene"]
    readiness = {
        "tool": "request_bimanual_readiness",
        "result": {
            "skill": READY_SKILL,
            "status": "queued_for_host",
        },
    }
    execution: dict[str, object] = {"status": "no_motion"}
    error = None
    try:
        if allow_readiness_motion and proposals == [readiness]:
            execution = {
                "status": "verified",
                "pan_delta_rad": asyncio.run(
                    asyncio.wait_for(check_motion(), timeout=30)
                ),
                "valid_camera_frames": len(SCENE_CAMERAS[sandbox_profile()]),
            }
        elif allow_pick_place and proposals:
            execution = asyncio.run(execute_pick_place(transfer_requests(proposals)))
        elif allow_airpass and proposals == [AIRPASS_REQUEST]:
            execution = asyncio.run(run_airpass(EndGrasp(pad_offset=0.012)))
            if execution["status"] != "verified":
                error = RuntimeError(execution["reason"])
        elif proposals:
            raise RuntimeError("Unexpected skill request")
    except (RuntimeError, TimeoutError) as failure:
        execution = {
            "status": "failed",
            "reason": str(failure) or type(failure).__name__,
        }
        error = failure
    summary = json.dumps(
        {
            "intent": intent,
            "model": MODEL,
            "service_tier_requested": SERVICE_TIER,
            "agent_reply_before_execution": last_message.read_text().strip(),
            "tool_calls": calls,
            "execution": execution,
        }
    )
    (run_dir / "agent-result.json").write_text(summary + "\n")
    print(summary)
    if error is not None:
        raise error


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve(sys.argv[2], Path(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(
            description="Run an agent inside the Rua sandbox"
        )
        skills = parser.add_mutually_exclusive_group()
        skills.add_argument("--allow-readiness-motion", action="store_true")
        skills.add_argument("--allow-pick-place", action="store_true")
        skills.add_argument("--allow-airpass", action="store_true")
        parser.add_argument("intent")
        args = parser.parse_args()
        run_agent(
            args.intent,
            args.allow_readiness_motion,
            args.allow_pick_place,
            args.allow_airpass,
        )
