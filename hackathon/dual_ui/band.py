# CONSTRAINT: The band contract agreed with the BCI teammate. The band laptop is
# the client of ws://<mac-ip>:8765/band. It sends signals and a heartbeat about
# every second; the controller sends cues and the band answers a cue with a gaze
# carrying the cue's choice_id.
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

HEARTBEAT_TIMEOUT_SECONDS = 2.0
SignalType = Literal["tilt", "gaze", "double_blink", "clench"]
SIGNAL_TYPES: tuple[SignalType, ...] = ("tilt", "gaze", "double_blink", "clench")


class _Message(BaseModel):
    # WHY: Extra fields are kept, so a richer adapter does not break the contract.
    model_config = ConfigDict(extra="allow", frozen=True)


class Signal(_Message):
    type: SignalType
    direction: str | None = None
    confidence: Annotated[float, Field(ge=0, le=1)] | None = None
    source: str | None = None
    timestamp: float | None = None
    choice_id: str | None = None


class Heartbeat(_Message):
    type: Literal["heartbeat"]
    timestamp: float | None = None


BandMessage = Annotated[Signal | Heartbeat, Field(discriminator="type")]
_MESSAGE = TypeAdapter(BandMessage)


def parse_band_message(raw: str | bytes) -> Signal | Heartbeat:
    try:
        return _MESSAGE.validate_json(raw)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'message'}: {issue['msg']}"
            for issue in error.errors()
        )
        raise ValueError(
            f"Not a band message ({problems}). Expected type heartbeat or one of "
            f"{', '.join(SIGNAL_TYPES)}, with confidence between 0 and 1."
        ) from error


def cue(choice_id: str) -> str:
    return json.dumps({"type": "cue", "choice_id": choice_id})


class HeartbeatWatchdog:
    # ROBOT-SAFETY: Once the band has been heard, silence longer than the timeout
    # stops both arms. It fires once per silence, so an operator can re-enable
    # the arms by hand while the band is still away.
    def __init__(self, timeout_seconds: float = HEARTBEAT_TIMEOUT_SECONDS) -> None:
        self.timeout_seconds = timeout_seconds
        self._last_heard: float | None = None
        self._fired = False

    def heard(self, now: float) -> None:
        self._last_heard = now
        self._fired = False

    def connected(self, now: float) -> None:
        # ROBOT-SAFETY: The silence clock starts at connection, so a band that
        # connects and never speaks still stops the arms.
        self.heard(now)

    def silence_seconds(self, now: float) -> float | None:
        return None if self._last_heard is None else now - self._last_heard

    def should_stop(self, now: float) -> bool:
        silence = self.silence_seconds(now)
        if silence is None or self._fired or silence <= self.timeout_seconds:
            return False
        self._fired = True
        return True
