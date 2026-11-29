import json
from pathlib import Path

import pytest
from stations import Reply, command_submission, lease_acquisition, stop_every

RUA_OPENAPI = Path(__file__).resolve().parents[3] / "rua" / "schemas" / "openapi.json"


def required_fields(schema_name: str) -> set[str]:
    if not RUA_OPENAPI.exists():
        pytest.skip(f"RUA checkout with {RUA_OPENAPI.name} not found next to this repo")
    schemas = json.loads(RUA_OPENAPI.read_text())["components"]["schemas"]
    return set(schemas[schema_name]["required"])


def test_a_command_carries_every_field_the_station_requires() -> None:
    # WHY: A missing station_instance_id made the station refuse every command, stop included.
    submission = command_submission("instance-1", {"kind": "stop"}, lease_token=None)

    assert required_fields("CommandSubmissionRequest") <= submission.keys()


def test_a_lease_request_carries_every_field_the_station_requires() -> None:
    acquisition = lease_acquisition("instance-1", "table console")

    request = acquisition["request"]
    assert isinstance(request, dict)
    assert required_fields("LeaseAcquireRequest") <= acquisition.keys()
    assert required_fields("LeaseRequest") <= request.keys()


def test_a_plain_text_reply_reads_as_a_detail_instead_of_raising() -> None:
    reply = Reply(422, b"missing field `station_instance_id`", "text/plain")

    assert reply.json() == {"detail": "missing field `station_instance_id`"}


class Link:
    def __init__(self, fails: bool) -> None:
        self.fails = fails
        self.stopped = False

    def stop(self) -> dict[str, object]:
        self.stopped = True
        if self.fails:
            raise RuntimeError("station unreachable")
        return {"station_stop": "accepted"}


def test_every_arm_is_stopped_even_when_one_stop_fails() -> None:
    first, second = Link(fails=True), Link(fails=False)

    results = stop_every({"red": first, "white": second})

    assert first.stopped
    assert second.stopped
    assert results[0]["arm"] == "red"
    assert "station unreachable" in str(results[0]["error"])
    assert results[1] == {"arm": "white", "station_stop": "accepted"}
