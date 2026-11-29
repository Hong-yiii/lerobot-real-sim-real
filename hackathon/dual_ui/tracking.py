# WHY: Gives each object on the table one id across frames, so a question's options
# can follow the object they name. Pure code: the detector feeds it boxes per frame.
from dataclasses import dataclass

# CONSTRAINT: A log lying flat and standing up is the same object, so wooden labels
# share one family; the crate never matches a wooden object.
FAMILIES = {"wooden block": "wood", "wooden bar": "wood", "wooden log": "wood", "red crate": "crate"}
MATCH_IOU = 0.15
MAX_MISSING_SECONDS = 1.0


def family(label: str) -> str:
    return FAMILIES.get(label, label)


def iou(a: list[float], b: list[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def centre_close(a: list[float], b: list[float]) -> bool:
    # WHY: A quick move can leave no overlap; a centre within one object size still matches.
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    size = max(a[2] - a[0], a[3] - a[1])
    return (ax - bx) ** 2 + (ay - by) ** 2 <= size**2


@dataclass
class Track:
    id: int
    family: str
    box: list[float]
    last_seen: float


class Tracker:
    def __init__(self, max_missing_seconds: float = MAX_MISSING_SECONDS) -> None:
        self.max_missing_seconds = max_missing_seconds
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: list[dict[str, object]], now: float) -> list[dict[str, object]]:
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.max_missing_seconds]
        pairs = []
        for d_index, detection in enumerate(detections):
            box = detection["box"]
            for track in self.tracks:
                if track.family != family(str(detection["label"])):
                    continue
                overlap = iou(track.box, box)  # type: ignore[arg-type]
                if overlap >= MATCH_IOU or centre_close(track.box, box):  # type: ignore[arg-type]
                    pairs.append((overlap, d_index, track))
        assigned: dict[int, Track] = {}
        used: set[int] = set()
        for _, d_index, track in sorted(pairs, key=lambda p: -p[0]):
            if d_index in assigned or track.id in used:
                continue
            assigned[d_index] = track
            used.add(track.id)
        out = []
        for d_index, detection in enumerate(detections):
            track = assigned.get(d_index)
            if track is None:
                track = Track(self.next_id, family(str(detection["label"])), list(detection["box"]), now)  # type: ignore[call-overload]
                self.next_id += 1
                self.tracks.append(track)
            track.box = list(detection["box"])  # type: ignore[call-overload]
            track.last_seen = now
            out.append({**detection, "id": track.id})
        return out
