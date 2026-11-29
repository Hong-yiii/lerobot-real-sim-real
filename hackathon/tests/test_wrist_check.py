import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
from wrist_check import analyse, verdict

WOOD = (214, 184, 140)
TABLE = (235, 236, 238)


def frame(angle_deg: float, centre_x: float) -> bytes:
    image = Image.new("RGB", (1280, 720), TABLE)
    draw = ImageDraw.Draw(image)
    half_length, half_width = 260, 45
    a = math.radians(angle_deg)
    along = (math.sin(a), math.cos(a))
    across = (math.cos(a), -math.sin(a))
    cx, cy = centre_x, 330
    corners = [
        (cx + s * half_length * along[0] + t * half_width * across[0], cy + s * half_length * along[1] + t * half_width * across[1])
        for s, t in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    ]
    draw.polygon(corners, fill=WOOD)
    out = io.BytesIO()
    image.save(out, format="JPEG")
    return out.getvalue()


def test_a_log_running_between_the_jaws_passes() -> None:
    seen = analyse(frame(3, 645))

    assert seen is not None
    assert abs(seen.angle_deg) < 6
    assert verdict(seen) is None


def test_a_twisted_log_is_reported_with_its_angle() -> None:
    seen = analyse(frame(30, 640))

    assert seen is not None
    assert 24 < abs(seen.angle_deg) < 36
    problem = verdict(seen)
    assert problem is not None and "turn" in problem


def test_an_off_centre_log_says_which_way_to_nudge_it() -> None:
    seen = analyse(frame(0, 900))

    assert seen is not None
    problem = verdict(seen)
    assert problem is not None and "right" in problem


def test_no_wood_in_view_is_not_a_log() -> None:
    out = io.BytesIO()
    Image.new("RGB", (1280, 720), TABLE).save(out, format="JPEG")

    assert analyse(out.getvalue()) is None
