import json

import pytest
from decision import (
    DecisionError,
    answer,
    cancel,
    new_session,
    output_text,
    request_body,
    validated_options,
)

DETECTIONS = [
    {"id": 3, "label": "wooden block", "confidence": 0.8, "box": [10, 20, 30, 40]},
    {"id": 7, "label": "wooden log", "confidence": 0.6, "box": [50, 60, 90, 80]},
]


def reply(payload: dict[str, object]) -> dict[str, object]:
    return {
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(payload)}]},
        ]
    }


def test_the_message_text_is_found_after_reasoning_items() -> None:
    text = output_text(reply({"question": "Which?", "options": []}))

    assert json.loads(text)["question"] == "Which?"


def test_a_refusal_is_reported() -> None:
    refused = {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]}

    with pytest.raises(DecisionError, match="refused"):
        output_text(refused)


SIZE = (1280, 720)


def test_options_keep_detected_ids_and_valid_model_boxes_in_order() -> None:
    parsed = {
        "question": "Which object?",
        "options": [
            {"detection_id": 7, "box": [], "label": "the log", "reason": "closest"},
            {"detection_id": 99, "box": [], "label": "imagined", "reason": "unknown id"},
            {"detection_id": 7, "box": [], "label": "log again", "reason": "duplicate"},
            {"detection_id": -1, "box": [800, 540, 860, 600], "label": "second cube", "reason": "missed"},
            {"detection_id": -1, "box": [1200, 700, 1400, 800], "label": "off image", "reason": "outside"},
            {"detection_id": -1, "box": [50, 50, 40, 60], "label": "inverted", "reason": "no area"},
        ],
    }

    question, options = validated_options(parsed, DETECTIONS, SIZE)

    assert question == "Which object?"
    assert [(o.choice_id, o.detection_id, o.source) for o in options] == [
        ("choice_1", 7, "detector"),
        ("choice_2", -1, "model"),
    ]
    assert options[0].box == (50.0, 60.0, 90.0, 80.0)
    assert options[1].box == (800.0, 540.0, 860.0, 600.0)


def test_a_reply_naming_no_object_is_an_error() -> None:
    reply_options = {"question": "Q", "options": [{"detection_id": 99, "box": [], "label": "x", "reason": ""}]}

    with pytest.raises(DecisionError, match="detected object"):
        validated_options(reply_options, DETECTIONS, SIZE)


def test_the_request_carries_the_image_effort_and_strict_schema() -> None:
    body = request_body(b"\xff\xd8jpeg", DETECTIONS, "Pick one", "gpt-6.2-astra", "medium", SIZE)

    content = body["input"][0]["content"]  # type: ignore[index]
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert body["reasoning"] == {"effort": "medium"}
    assert body["text"]["format"]["strict"] is True  # type: ignore[index]


def session():
    _, options = validated_options(
        {
            "question": "Q",
            "options": [
                {"detection_id": 3, "box": [], "label": "a", "reason": ""},
                {"detection_id": 7, "box": [], "label": "b", "reason": ""},
            ],
        },
        DETECTIONS,
        SIZE,
    )
    return new_session("Q", options, "Pick one")


def test_a_matching_gaze_chooses_its_option() -> None:
    chosen = answer(session(), "choice_2", "band", 0.92)

    assert chosen.status == "chosen"
    assert chosen.chosen == "choice_2"
    assert chosen.chosen_by is not None and chosen.chosen_by["source"] == "band"


def test_an_unknown_choice_is_ignored_and_recorded() -> None:
    still = answer(session(), "choice_9", "band", 0.5)

    assert still.status == "asking"
    assert still.ignored == ({"choice_id": "choice_9", "source": "band"},)


def test_a_finished_session_does_not_change() -> None:
    chosen = answer(session(), "choice_1", "keyboard", None)

    assert answer(chosen, "choice_2", "band", 0.9) == chosen
    assert cancel(chosen) == chosen
