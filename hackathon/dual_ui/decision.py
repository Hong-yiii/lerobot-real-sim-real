# WHY: The decision step. A vision model looks at the webcam frame and the
# detector's boxes and turns them into a question with numbered choices; the BCI
# band then picks one. YOLO-World misses small plain blocks, so an option either
# names a detector box or gives its own box, marked as the model's; a model box
# must lie inside the image with a real area.
import base64
import json
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RESPONSES_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-6.2-astra"
DEFAULT_EFFORT = "medium"
MAX_OPTIONS = 6
REQUEST_TIMEOUT_SECONDS = 90

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["question", "options"],
    "properties": {
        "question": {"type": "string"},
        "options": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["detection_id", "box", "label", "reason"],
                "properties": {
                    "detection_id": {"type": "integer"},
                    "box": {"type": "array", "items": {"type": "number"}},
                    "label": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}


class DecisionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Option:
    choice_id: str
    detection_id: int
    label: str
    reason: str
    box: tuple[float, float, float, float]
    source: str


def prompt(instruction: str, detections: list[dict[str, object]], size: tuple[int, int]) -> str:
    listing = "\n".join(
        f"- id {d['id']}: {d['label']} (confidence {float(d['confidence']):.2f}), box {d['box']}"
        for d in detections
    )
    return (
        "You choose between objects on a robot table for a person who answers with a "
        f"brain-computer interface. The image is the webcam, {size[0]}x{size[1]} pixels. "
        "A fast detector found these boxes (it often misses small wooden blocks):\n"
        f"{listing or '- nothing'}\n\n"
        f"Instruction: {instruction}\n"
        f"Write one short question for the person and up to {MAX_OPTIONS} options, most "
        "useful first. Each option is one distinct physical object. If a detector box "
        "covers it, set detection_id to that id and box to []. Otherwise set detection_id "
        "to -1 and box to [x1, y1, x2, y2] in image pixels, tight around the object. "
        "Labels are two to four words a person can match to the image."
    )


def request_body(
    frame_jpeg: bytes,
    detections: list[dict[str, object]],
    instruction: str,
    model: str,
    effort: str,
    size: tuple[int, int],
) -> dict[str, object]:
    image = base64.b64encode(frame_jpeg).decode()
    return {
        "model": model,
        "reasoning": {"effort": effort},
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt(instruction, detections, size)},
                    {"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"},
                ],
            }
        ],
        "text": {"format": {"type": "json_schema", "name": "choice", "schema": SCHEMA, "strict": True}},
    }


def output_text(response: dict[str, object]) -> str:
    output = response.get("output")
    if not isinstance(output, list):
        raise DecisionError(f"The model reply has no output: {json.dumps(response)[:300]}")
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "refusal":
                raise DecisionError(f"The model refused: {part.get('refusal')}")
            if isinstance(part, dict) and part.get("type") == "output_text":
                return str(part.get("text", ""))
    raise DecisionError("The model reply has no output text.")


def _model_box(raw: object, size: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, list) or len(raw) != 4 or not all(isinstance(v, int | float) for v in raw):
        return None
    x1, y1, x2, y2 = (float(v) for v in raw)
    width, height = size
    inside = 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    return (x1, y1, x2, y2) if inside else None


def validated_options(
    parsed: dict[str, object], detections: list[dict[str, object]], size: tuple[int, int]
) -> tuple[str, list[Option]]:
    boxes = {int(d["id"]): d for d in detections}  # type: ignore[call-overload]
    question = str(parsed.get("question", "")).strip()
    raw = parsed.get("options")
    if not question or not isinstance(raw, list):
        raise DecisionError("The model reply needs a question and a list of options.")
    options: list[Option] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        detection_id = item.get("detection_id")
        label = str(item.get("label", "")).strip()
        if isinstance(detection_id, int) and detection_id in boxes:
            if detection_id in seen:
                continue
            seen.add(detection_id)
            box = tuple(float(v) for v in boxes[detection_id]["box"])  # type: ignore[union-attr]
            source = "detector"
            label = label or str(boxes[detection_id]["label"])
        elif detection_id == -1 and (model_box := _model_box(item.get("box"), size)) is not None:
            box, source = model_box, "model"
        else:
            continue
        options.append(
            Option(
                choice_id=f"choice_{len(options) + 1}",
                detection_id=detection_id,
                label=label or "object",
                reason=str(item.get("reason", "")).strip(),
                box=box,  # type: ignore[arg-type]
                source=source,
            )
        )
        if len(options) == MAX_OPTIONS:
            break
    if not options:
        raise DecisionError("None of the model's options named a detected object or a valid box.")
    return question, options


def ask(
    frame_jpeg: bytes,
    detections: list[dict[str, object]],
    instruction: str,
    key: str,
    size: tuple[int, int],
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
) -> tuple[str, list[Option]]:
    body = json.dumps(request_body(frame_jpeg, detections, instruction, model, effort, size)).encode()
    request = Request(
        RESPONSES_URL,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as reply:
            response = json.loads(reply.read())
    except HTTPError as error:
        detail = error.read().decode(errors="replace")[:400]
        raise DecisionError(f"OpenAI answered {error.code}: {detail}") from error
    except (URLError, TimeoutError, OSError) as error:
        raise DecisionError(f"Could not reach OpenAI: {error}") from error
    try:
        parsed = json.loads(output_text(response))
    except json.JSONDecodeError as error:
        raise DecisionError("The model reply was not the requested JSON.") from error
    return validated_options(parsed, detections, size)


Status = Literal["asking", "chosen", "cancelled"]


@dataclass(frozen=True)
class DecisionSession:
    id: str
    question: str
    options: tuple[Option, ...]
    instruction: str
    created_at: float
    status: Status = "asking"
    chosen: str | None = None
    chosen_by: dict[str, object] | None = None
    ignored: tuple[dict[str, object], ...] = field(default=())

    def to_json(self) -> dict[str, object]:
        return {
            "id": self.id,
            "question": self.question,
            "instruction": self.instruction,
            "created_at": self.created_at,
            "status": self.status,
            "chosen": self.chosen,
            "chosen_by": self.chosen_by,
            "ignored": list(self.ignored),
            "options": [
                {
                    "choice_id": o.choice_id,
                    "detection_id": o.detection_id,
                    "label": o.label,
                    "reason": o.reason,
                    "box": list(o.box),
                    "source": o.source,
                }
                for o in self.options
            ],
        }


def new_session(question: str, options: list[Option], instruction: str) -> DecisionSession:
    return DecisionSession(
        id=uuid.uuid4().hex[:8], question=question, options=tuple(options),
        instruction=instruction, created_at=time.time(),
    )


def refusal(session: DecisionSession, choice_id: str | None, source: str, confidence: float | None) -> str | None:
    # INVARIANT: Only a real band gaze that names one of this session's options and
    # carries a confidence is a choice. Nothing else ever chooses: no default, no
    # timer, no model pick, no earlier session. The band also sends gazes without a
    # confidence (e.g. "busy (look)" acknowledgements of a cue); those are not choices.
    if source != "band":
        return "not from the BCI band"
    if choice_id not in {o.choice_id for o in session.options}:
        return "not an option of this question"
    if confidence is None or not 0.0 <= confidence <= 1.0:
        return "no confidence, so not a choice"
    return None


def answer(session: DecisionSession, choice_id: str | None, source: str, confidence: float | None) -> DecisionSession:
    if session.status != "asking":
        return session
    reason = refusal(session, choice_id, source, confidence)
    if reason is not None:
        ignored = {"choice_id": choice_id, "source": source, "confidence": confidence, "reason": reason}
        return replace(session, ignored=(*session.ignored, ignored))
    return replace(
        session, status="chosen", chosen=choice_id,
        chosen_by={"source": source, "confidence": confidence, "at": time.time()},
    )


def cancel(session: DecisionSession) -> DecisionSession:
    return replace(session, status="cancelled") if session.status == "asking" else session


class DecisionBoard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.session: DecisionSession | None = None

        self.thinking: str | None = None

    def clear(self, instruction: str) -> None:
        # WHY: A new Ask wipes the old question at once, so no earlier choice stays on screen.
        with self._lock:
            self.session = None
            self.thinking = instruction

    def fail(self) -> None:
        with self._lock:
            self.thinking = None

    def start(self, session: DecisionSession) -> None:
        with self._lock:
            self.session = session
            self.thinking = None

    def waiting_choices(self) -> list[str]:
        with self._lock:
            session = self.session
        if session is None or session.status != "asking":
            return []
        return [o.choice_id for o in session.options]

    def answer(self, choice_id: str | None, source: str, confidence: float | None) -> None:
        with self._lock:
            if self.session is not None:
                self.session = answer(self.session, choice_id, source, confidence)
