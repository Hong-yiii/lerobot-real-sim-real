import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import run_sim
from run_sim import stop


def test_stop_tolerates_a_process_that_exits_between_check_and_signal() -> None:
    # WHY: The race: stop() sees the process running, then it exits before killpg.
    # macOS answers killpg with EPERM, not ESRCH, while the exited leader is unreaped.
    process = subprocess.Popen(["true"], start_new_session=True)
    time.sleep(0.3)
    real_poll = process.poll
    # WHY: stop()'s first check sees the process still running.
    answers = [None]
    process.poll = lambda: answers.pop() if answers else real_poll()

    stop(process)

    assert process.returncode == 0


def test_stop_terminates_a_running_process_group() -> None:
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)

    stop(process)

    assert process.returncode is not None


def refuse_signals(monkeypatch: pytest.MonkeyPatch) -> None:
    def killpg(pid: int, signum: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(run_sim.os, "killpg", killpg)


def test_stop_waits_for_a_process_that_refuses_signals_while_exiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # WHY: macOS refuses signals to a process that is part-way through exiting.
    process = subprocess.Popen(["sleep", "0.5"], start_new_session=True)
    refuse_signals(monkeypatch)

    stop(process)

    assert process.returncode == 0


def test_stop_raises_when_a_refusing_process_never_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = subprocess.Popen(["sleep", "30"], start_new_session=True)
    refuse_signals(monkeypatch)
    monkeypatch.setattr(run_sim, "STOP_TIMEOUT_SECONDS", 0.5)

    with pytest.raises(PermissionError):
        stop(process)
    process.kill()
    process.wait()
