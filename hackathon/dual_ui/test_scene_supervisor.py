from scene_supervisor import capture_needs_restart

STALE_AFTER = 3.0


def test_a_fresh_frame_from_a_live_capture_needs_nothing() -> None:
    assert not capture_needs_restart(running=True, frame_age_s=0.2, stale_after_s=STALE_AFTER)


def test_a_frozen_frame_restarts_the_capture_even_if_ffmpeg_still_runs() -> None:
    # WHY: After a USB replug ffmpeg keeps running on the vanished device and the frame freezes.
    assert capture_needs_restart(running=True, frame_age_s=17 * 60, stale_after_s=STALE_AFTER)


def test_a_dead_capture_restarts() -> None:
    assert capture_needs_restart(running=False, frame_age_s=0.1, stale_after_s=STALE_AFTER)


def test_no_frame_yet_waits_for_the_first_one() -> None:
    assert not capture_needs_restart(running=True, frame_age_s=None, stale_after_s=STALE_AFTER)
