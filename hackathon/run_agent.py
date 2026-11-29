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
from pick_place import execute_pick_place
from rua_sandbox import CRATE_PROFILE, SCENE_CAMERAS, connect_sandbox, sandbox_profile
from smoke import check_motion

MODEL = "gpt-6.2-sol"
SERVICE_TIER = "fast"
READY_SKILL = "bimanual_readiness"


def serve(station_url: str, audit: Path) -> None:
    os.environ["HEBBIAN_STATION_URL"] = station_url
    profile = sandbox_profile()
    cameras = SCENE_CAMERAS[profile]
    server = FastMCP("Rua bimanual MuJoCo")
    observed = False
    queued: list[str] = []

    def record(name: str, result: object) -> None:
        with audit.open("a") as log:
            print(json.dumps({"tool": name, "result": result}), file=log)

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
        queued.append("readiness")
        proposal = {"skill": READY_SKILL, "status": "queued_for_host"}
        record("request_bimanual_readiness", proposal)
        return proposal

    @server.tool(
        description="Queue a pick of cube_a, the supported block in the seed-7 crate scene. The host will execute it after this turn.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def request_pick(block: Literal["cube_a"]) -> dict[str, str]:
        if not observed or queued:
            raise RuntimeError("Observe the scene first and queue at most one pick")
        queued.append("pick")
        proposal = {"block": block, "status": "queued_for_host"}
        record("request_pick", proposal)
        return proposal

    @server.tool(
        description="Queue placement of the block just queued for pick into the crate. The host will place it after verifying the pick.",
        annotations=ToolAnnotations(readOnlyHint=True),
    )
    def request_place(
        block: Literal["cube_a"], destination: Literal["crate"]
    ) -> dict[str, str]:
        if queued != ["pick"]:
            raise RuntimeError("Queue a pick first and at most one place")
        queued.append("place")
        proposal = {
            "block": block,
            "destination": destination,
            "status": "queued_for_host",
        }
        record("request_place", proposal)
        return proposal

    server.run(transport="stdio")


def run_agent(
    intent: str, allow_readiness_motion: bool, allow_pick_place: bool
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
            "The host has authorized picking cube_a with the right arm and placing it "
            "into the crate. To put a block in the crate, queue request_pick and then "
            "request_place for the same block. A queued pick can be followed by a place "
            "in this turn. The host verifies the pick before running the place."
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
    pick = {
        "tool": "request_pick",
        "result": {
            "block": "cube_a",
            "status": "queued_for_host",
        },
    }
    place = {
        "tool": "request_place",
        "result": {
            "block": "cube_a",
            "destination": "crate",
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
        elif allow_pick_place and proposals in ([pick], [pick, place]):
            execution = asyncio.run(execute_pick_place(place=proposals[-1] == place))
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
        parser.add_argument("intent")
        args = parser.parse_args()
        run_agent(args.intent, args.allow_readiness_motion, args.allow_pick_place)
