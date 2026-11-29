# WHY: Before a top-down grasp, the donor's wrist camera looks straight down at
# the log. The log is the only wood-coloured thing on the white table, so its
# pixels give its axis and centre. In this camera the jaws close across the
# image's horizontal axis, so a graspable log runs up the image through the
# centre column, as in the successful pick.
import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

# CONSTRAINT: Wood is a low-to-mid saturation orange-yellow; the table, jaws and
# shadows are unsaturated, and the red arm's parts are a deeper red-orange.
HUE_RANGE = (18 / 360, 50 / 360)
SATURATION_RANGE = (0.12, 0.65)
MIN_VALUE = 0.18
MIN_PIXELS = 3000
MAX_ANGLE_DEG = 12.0
MAX_OFFSET_PX = 70
IMAGE_CENTRE_X = 640


@dataclass(frozen=True)
class LogView:
    centre_x: float
    centre_y: float
    angle_deg: float
    pixels: int


def wood_mask(jpeg: bytes) -> np.ndarray:
    hsv = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB").convert("HSV"), dtype=np.float32) / 255.0
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (
        (hue >= HUE_RANGE[0]) & (hue <= HUE_RANGE[1])
        & (saturation >= SATURATION_RANGE[0]) & (saturation <= SATURATION_RANGE[1])
        & (value >= MIN_VALUE)
    )


def analyse(jpeg: bytes) -> LogView | None:
    ys, xs = np.nonzero(wood_mask(jpeg))
    if len(xs) < MIN_PIXELS:
        return None
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    centre = points.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((points - centre).T))
    major = vectors[:, -1]
    # WHY: Angle of the log's long axis from the image vertical, in (-90, 90].
    angle = math.degrees(math.atan2(major[0], major[1]))
    if angle > 90:
        angle -= 180
    if angle <= -90:
        angle += 180
    return LogView(float(centre[0]), float(centre[1]), angle, len(xs))


def verdict(view: LogView | None) -> str | None:
    if view is None:
        return "No log under the jaws: the wrist camera sees no wood. Slide the log under the jaws."
    if abs(view.angle_deg) > MAX_ANGLE_DEG:
        way = "clockwise" if view.angle_deg > 0 else "anticlockwise"
        return f"The log is {abs(view.angle_deg):.0f} deg off the jaw line: turn it {way} (as seen from the camera)."
    offset = view.centre_x - IMAGE_CENTRE_X
    if abs(offset) > MAX_OFFSET_PX:
        side = "right" if offset > 0 else "left"
        return f"The log is {abs(offset):.0f} px to the {side} of the jaws (as seen from the camera): slide it towards the centre."
    return None
