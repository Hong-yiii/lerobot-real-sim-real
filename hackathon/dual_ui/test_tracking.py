from tracking import Tracker


def wood(box: list[float], label: str = "wooden block") -> dict[str, object]:
    return {"label": label, "confidence": 0.9, "box": box}


def ids(detections: list[dict[str, object]]) -> list[object]:
    return [d["id"] for d in detections]


def test_an_object_keeps_its_id_while_it_moves() -> None:
    tracker = Tracker()
    first = tracker.update([wood([100, 100, 160, 160])], now=0.0)
    moved = tracker.update([wood([112, 104, 172, 164])], now=0.07)

    assert ids(first) == ids(moved)


def test_an_object_keeps_its_id_through_a_short_miss() -> None:
    tracker = Tracker()
    first = tracker.update([wood([100, 100, 160, 160])], now=0.0)
    tracker.update([], now=0.3)
    back = tracker.update([wood([104, 100, 164, 160])], now=0.6)

    assert ids(first) == ids(back)


def test_a_log_standing_up_keeps_its_id() -> None:
    tracker = Tracker()
    flat = tracker.update([wood([100, 100, 220, 140], "wooden bar")], now=0.0)
    upright = tracker.update([wood([130, 80, 180, 150], "wooden block")], now=0.07)

    assert ids(flat) == ids(upright)


def test_two_objects_keep_their_own_ids() -> None:
    tracker = Tracker()
    first = tracker.update([wood([100, 100, 160, 160]), wood([400, 100, 460, 160])], now=0.0)
    later = tracker.update([wood([404, 102, 464, 162]), wood([102, 101, 162, 161])], now=0.07)

    by_x = {d["box"][0] < 300: d["id"] for d in first}
    assert {d["box"][0] < 300: d["id"] for d in later} == by_x


def test_a_new_object_gets_a_new_id_and_an_old_one_expires() -> None:
    tracker = Tracker(max_missing_seconds=1.0)
    first = tracker.update([wood([100, 100, 160, 160])], now=0.0)
    later = tracker.update([wood([100, 100, 160, 160])], now=2.0)

    assert ids(first) != ids(later)


def test_the_crate_never_takes_a_wooden_object_id() -> None:
    tracker = Tracker()
    first = tracker.update([wood([100, 100, 160, 160])], now=0.0)
    crate = tracker.update([{"label": "red crate", "confidence": 0.8, "box": [100, 100, 160, 160]}], now=0.07)

    assert ids(first) != ids(crate)
