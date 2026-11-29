import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import cast
from urllib.parse import urlsplit

from crate_scene import PROFILE_NAME as CRATE_PROFILE

from hebbian_rua import StationClient

ARMS = ("left", "right")
TABLE_PROFILE = "so101-bimanual-mujoco"
WRIST_CAMERAS = ("sim_left_wrist", "sim_right_wrist")
SCENE_CAMERAS = {
    TABLE_PROFILE: ("sim_overview", *WRIST_CAMERAS),
    CRATE_PROFILE: ("sim_scene", *WRIST_CAMERAS),
}


def sandbox_profile() -> str:
    profile = os.environ.get("RUA_SCENE", TABLE_PROFILE)
    if profile not in SCENE_CAMERAS:
        raise RuntimeError(f"Unknown Rua sandbox profile {profile}")
    return profile


@asynccontextmanager
async def connect_sandbox() -> AsyncGenerator[StationClient]:
    if os.environ.get("RUA_TABLE") == "real":
        # WHY: hackathon/run_real.py runs the same candidate on the two real stations.
        from real_table import connect_real_table

        async with connect_real_table() as table:
            yield cast(StationClient, table)
        return
    server = os.environ.get("HEBBIAN_STATION_URL", "")
    url = urlsplit(server)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or url.port is None
        or server != f"http://127.0.0.1:{url.port}"
    ):
        raise RuntimeError("Start the Rua simulator with hackathon/run_sim.py")
    profile = sandbox_profile()
    async with StationClient(server, media_server=server) as station:
        state = await station.state()
        if state.robot != profile or {arm.arm for arm in state.arms} != set(ARMS):
            raise RuntimeError(f"Expected both arms of the {profile} fixture")
        yield station
