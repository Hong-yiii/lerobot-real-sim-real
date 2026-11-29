import json

import pytest
from band import Heartbeat, HeartbeatWatchdog, Signal, cue, parse_band_message
from hypothesis import given
from hypothesis import strategies as st

TIMEOUT = 2.0


@pytest.mark.parametrize("kind", ["tilt", "gaze", "double_blink", "clench"])
def test_each_signal_in_the_contract_parses(kind: str) -> None:
    raw = json.dumps(
        {
            "type": kind,
            "direction": "left",
            "confidence": 0.82,
            "source": "bci",
            "timestamp": 1795933000.5,
        }
    )

    message = parse_band_message(raw)

    assert isinstance(message, Signal)
    assert message.type == kind
    assert message.direction == "left"


def test_a_heartbeat_parses() -> None:
    assert isinstance(
        parse_band_message('{"type": "heartbeat", "timestamp": 1.0}'), Heartbeat
    )


def test_a_gaze_answer_keeps_its_choice() -> None:
    raw = '{"type": "gaze", "choice_id": "crate", "direction": "right", "confidence": 0.9}'

    message = parse_band_message(raw)

    assert isinstance(message, Signal)
    assert message.choice_id == "crate"


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        '{"type": "wink"}',
        '{"type": "tilt", "confidence": 1.5}',
        '{"direction": "left"}',
    ],
)
def test_messages_outside_the_contract_are_refused_with_a_reason(raw: str) -> None:
    with pytest.raises(ValueError, match=r"\S"):
        parse_band_message(raw)


def test_a_cue_is_the_contract_shape() -> None:
    assert json.loads(cue("block_2")) == {"type": "cue", "choice_id": "block_2"}


def test_the_watchdog_is_quiet_until_the_band_is_first_heard() -> None:
    watchdog = HeartbeatWatchdog(TIMEOUT)

    assert not watchdog.should_stop(now=100.0)


def test_the_watchdog_stops_once_after_two_seconds_of_silence() -> None:
    watchdog = HeartbeatWatchdog(TIMEOUT)
    watchdog.heard(now=10.0)

    assert not watchdog.should_stop(now=11.9)
    assert watchdog.should_stop(now=12.1)
    assert not watchdog.should_stop(now=13.0)


# WHY: A gap equal to the timeout is a float tie that step-wise checking cannot
# place on either side, so gaps within 10 ms of it are left out.
@given(
    st.lists(
        st.floats(min_value=0.0, max_value=5.0).filter(lambda gap: abs(gap - TIMEOUT) > 0.01),
        min_size=1,
        max_size=30,
    )
)
def test_the_watchdog_stops_exactly_once_per_silence_longer_than_the_timeout(
    gaps: list[float],
) -> None:
    # INVARIANT: Checked often between messages, the watchdog fires once for each
    # gap longer than the timeout and never for a shorter one.
    watchdog = HeartbeatWatchdog(TIMEOUT)
    now = 0.0
    watchdog.heard(now)
    stops = 0
    for gap in gaps:
        step = 0.05
        elapsed = 0.0
        while elapsed + step <= gap:
            elapsed += step
            stops += watchdog.should_stop(now + elapsed)
        now += gap
        stops += watchdog.should_stop(now)
        watchdog.heard(now)
    expected = sum(1 for gap in gaps if gap > TIMEOUT)
    assert stops == expected


def test_a_band_that_connects_and_stays_silent_stops_the_arms_once() -> None:
    watchdog = HeartbeatWatchdog(TIMEOUT)
    watchdog.connected(now=50.0)

    assert not watchdog.should_stop(now=51.9)
    assert watchdog.should_stop(now=52.1)
    assert not watchdog.should_stop(now=60.0)


def test_heartbeats_every_half_second_after_connecting_never_stop_the_arms() -> None:
    watchdog = HeartbeatWatchdog(TIMEOUT)
    watchdog.connected(now=0.0)
    stops = 0
    for tick in range(1, 41):
        now = tick * 0.5
        stops += watchdog.should_stop(now - 0.01)
        watchdog.heard(now)
    assert stops == 0
