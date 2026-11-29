import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from hebbian_rua import StationClient

ARMS = ("left", "right")
PROFILE = "so101-bimanual-mujoco"


@asynccontextmanager
async def connect_sandbox() -> AsyncGenerator[StationClient]:
    server = os.environ.get("HEBBIAN_STATION_URL", "")
    url = urlsplit(server)
    if (
        url.scheme != "http"
        or url.hostname != "127.0.0.1"
        or url.port is None
        or server != f"http://127.0.0.1:{url.port}"
    ):
        raise RuntimeError("Start the Rua simulator with hackathon/run_sim.py")
    async with StationClient(server, media_server=server) as station:
        state = await station.state()
        if state.robot != PROFILE or {arm.arm for arm in state.arms} != set(ARMS):
            raise RuntimeError(f"Expected both arms of the {PROFILE} fixture")
        yield station
