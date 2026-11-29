# WHY: Talks to one RUA station and one viewer agent server for one arm, with the
# same lease and command shapes as RUA's own viewer (schemas/openapi.json).
import json
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from http import HTTPStatus
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from interlock import UNREADABLE, Current, is_active

UPSTREAM_TIMEOUT_SECONDS = 5
STATION_ARM = "arm"
LEASE_LABEL = "table console"
# CONSTRAINT: Renew well inside the lease so one slow request does not lose it.
LEASE_RENEW_FRACTION = 0.3


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    content_type: str

    def json(self) -> object:
        if not self.body:
            return None
        try:
            return json.loads(self.body)
        except json.JSONDecodeError:
            return {"detail": self.body.decode(errors="replace")}


def command_submission(
    instance_id: str, command: dict[str, object], lease_token: str | None
) -> dict[str, object]:
    return {
        "arm": STATION_ARM,
        "command": command,
        "operation_id": str(uuid.uuid4()),
        "station_instance_id": instance_id,
        "lease_token": lease_token,
    }


def lease_acquisition(instance_id: str, label: str) -> dict[str, object]:
    return {
        "request_id": str(uuid.uuid4()),
        "station_instance_id": instance_id,
        "request": {
            "holder": "manual",
            "label": label,
            "on_interruption": "return_lease",
        },
    }


class Stoppable(Protocol):
    def stop(self) -> dict[str, object]: ...


def stop_every(links: Mapping[str, Stoppable]) -> list[dict[str, object]]:
    # ROBOT-SAFETY: Each arm is stopped on its own, so a failure on one arm can
    # never keep the stop from the other.
    results: list[dict[str, object]] = []
    for name, link in links.items():
        try:
            results.append({"arm": name, **link.stop()})
        except Exception as error:
            results.append({"arm": name, "error": f"{type(error).__name__}: {error}"})
    return results


def fetch(
    url: str, payload: object = None, headers: dict[str, str] | None = None
) -> Reply:
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="GET" if data is None else "POST",
    )
    try:
        with urlopen(request, timeout=UPSTREAM_TIMEOUT_SECONDS) as response:
            return Reply(
                response.status,
                response.read(),
                response.headers.get("Content-Type", ""),
            )
    except HTTPError as error:
        return Reply(error.code, error.read(), error.headers.get("Content-Type", ""))
    except (URLError, TimeoutError, OSError) as error:
        detail = json.dumps({"detail": f"Unreachable: {error}"}).encode()
        return Reply(HTTPStatus.BAD_GATEWAY, detail, "application/json")


class ArmLink:
    def __init__(self, station: str, agent: str) -> None:
        self.station = station
        self.agent = agent
        self._token: str | None = None
        self._lease_seconds = 0.0
        self._lock = threading.Lock()
        self._renewer: threading.Timer | None = None

    def holds_lease(self) -> bool:
        return self._token is not None

    def state(self) -> dict[str, object] | None:
        reply = fetch(f"{self.station}/state")
        body = reply.json() if reply.status == HTTPStatus.OK else None
        return body if isinstance(body, dict) else None

    def current_run(self) -> Current:
        reply = fetch(f"{self.agent}/api/runs/current")
        if reply.status != HTTPStatus.OK:
            return UNREADABLE
        body = reply.json()
        return body if isinstance(body, dict) or body is None else UNREADABLE

    def instance_id(self) -> str | Reply:
        # WHY: Read per request: a restarted station has a new instance and refuses the old one.
        reply = fetch(f"{self.station}/instance")
        body = reply.json()
        if reply.status == HTTPStatus.OK and isinstance(body, dict) and "id" in body:
            return str(body["id"])
        return reply

    def take_lease(self) -> Reply:
        instance = self.instance_id()
        if isinstance(instance, Reply):
            return instance
        reply = fetch(
            f"{self.station}/leases", lease_acquisition(instance, LEASE_LABEL)
        )
        grant = reply.json()
        if (
            reply.status == HTTPStatus.OK
            and isinstance(grant, dict)
            and "lease_token" in grant
        ):
            with self._lock:
                self._token = str(grant["lease_token"])
                self._lease_seconds = float(grant["lease_seconds"])
            self._schedule_renew()
        return reply

    def _schedule_renew(self) -> None:
        if self._renewer is not None:
            self._renewer.cancel()
        self._renewer = threading.Timer(
            self._lease_seconds * LEASE_RENEW_FRACTION, self._renew
        )
        self._renewer.daemon = True
        self._renewer.start()

    def _renew(self) -> None:
        token = self._token
        if token is None:
            return
        reply = fetch(f"{self.station}/leases/renew", {"lease_token": token})
        if reply.status == HTTPStatus.OK:
            self._schedule_renew()
            return
        with self._lock:
            if self._token == token:
                self._token = None

    def release_lease(self) -> Reply | None:
        with self._lock:
            token, self._token = self._token, None
        if self._renewer is not None:
            self._renewer.cancel()
        if token is None:
            return None
        return fetch(f"{self.station}/leases/release", {"lease_token": token})

    def command(self, command: dict[str, object]) -> Reply:
        # SAFETY: stop needs no lease, so a stop always reaches the station.
        token = None if command.get("kind") == "stop" else self._token
        instance = self.instance_id()
        if isinstance(instance, Reply):
            return instance
        return fetch(
            f"{self.station}/commands", command_submission(instance, command, token)
        )

    def start_run(self, request: dict[str, object], api_key: str | None) -> Reply:
        headers = {"X-Model-Api-Key": api_key} if api_key else {}
        return fetch(f"{self.agent}/api/runs", request, headers)

    def stop(self) -> dict[str, object]:
        # ROBOT-SAFETY: Halt the arm first; ending the agent's task can wait a moment.
        station = self.command({"kind": "stop"})
        current = self.current_run()
        run_stopped = None
        if is_active(current) and isinstance(current, dict):
            run_stopped = fetch(
                f"{self.agent}/api/runs/{current['id']}/stop", {}
            ).status
        return {"station_stop": station.json(), "run_stop_status": run_stopped}
