"""The System One schemas a runtime speaks: vllm-sr/5.0 and the vllm-sr/4.0 superset, read into the internal form."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from vllm_srun import assets as assetlib
from vllm_srun.api import schemas
from vllm_srun.errors import QuestionError, RequestError
from vllm_srun.families.vela2.request import read_state
from vllm_srun.families.vela3_d3 import spans
from vllm_srun.systemone import (
    IMPLICIT_ROLES,
    REQUEST_ROLES,
    implicit_roles,
    normalize_presets,
    read_roles,
)

from .conftest import start_runtime

FIVE, FOUR = schemas.SCHEMA_50, schemas.SCHEMA_40
NOUL = {"q": {"type": "noul", "instructions": "Supported?"}}
GROUNDED = {"context": "Refunds within 30 days.", "answer": "You have 90 days."}
# The cases the Router's Go tests share (config/schemas/systemone/implicit-roles.json).
IMPLICIT_CASES = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "config/schemas/systemone/implicit-roles.json"
    ).read_text(encoding="utf-8")
)["cases"]
# The requests without a valid question the Router's Go tests share
# (config/schemas/systemone/no-valid-question.json).
NO_VALID_QUESTION = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "config/schemas/systemone/no-valid-question.json"
    ).read_text(encoding="utf-8")
)["cases"]
# The requests with media in front of the state the Router's Go tests share
# (config/schemas/systemone/placed-media.json).
PLACED_MEDIA = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "config/schemas/systemone/placed-media.json"
    ).read_text(encoding="utf-8")
)["cases"]


def read(schema, path, body, headers=None):
    return schemas.read(schema, path, body, headers or {})


def test_a_five_request_is_read_strictly_into_the_internal_form() -> None:
    internal = read(
        FIVE,
        schemas.PATH_SYSTEMONE,
        {"model": "m", "state": GROUNDED, "questions": NOUL},
    ).body
    assert internal == {
        "model": "m",
        "state": GROUNDED,
        "questions": NOUL,
        "roles": None,
    }
    text = read(
        FIVE, schemas.PATH_SYSTEMONE, {"state": "plain", "questions": NOUL}
    ).body
    assert "roles" not in text
    for body, message in (
        (
            {
                "state": "x",
                "questions": {"q": {"type": "choice", "choices": [{"key": "a"}]}},
            },
            "use criteria",
        ),
        ({"state": "x", "images": [], "questions": NOUL}, "use assets"),
        (
            {"states": {"a": {"state": "x", "questions": NOUL}}},
            "use POST /v1/systemone/batch",
        ),
        (
            {"state": "x", "questions": NOUL, "options": {"long_context": True}},
            "TypeSafe-Danger-Zone-Long-Context",
        ),
        (
            {"state": "x", "questions": {"q": {"type": "noul", "colour": "red"}}},
            "colour is not a field",
        ),
        ({"state": "x", "questions": {"q": {"preset": "pii"}}}, "type is required"),
        (
            {"state": "x", "roles": {"x": "user"}, "questions": NOUL},
            "roles name the keys of an object state",
        ),
        (
            {"state": {"a": "x"}, "roles": {"b": "user"}, "questions": NOUL},
            "roles.b names no key",
        ),
    ):
        with pytest.raises(schemas.ReadError, match=message):
            read(FIVE, schemas.PATH_SYSTEMONE, body)


def test_media_leading_a_five_state_is_read_in_front_of_it() -> None:
    body = {
        "state": ["img", "clip", {"request": "What happens?"}],
        "questions": NOUL,
        "assets": {
            "img": {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="},
            "clip": {"type": "video", "format": "mp4", "data_base64": "AAAA"},
        },
    }
    internal = read(
        FIVE, schemas.PATH_SYSTEMONE, body, {schemas.LONG_CONTEXT_HEADER: "true"}
    ).body
    assert internal["state"] == {"request": "What happens?"}
    assert internal["images"] == ["data:image/png;base64,iVBORw0KGgo="]
    assert internal["videos"] == ["data:video/mp4;base64,AAAA"]
    assert "assets" not in internal and internal["options"] == {"long_context": True}
    inline = {
        "state": ["look at", "img"],
        "questions": NOUL,
        "assets": {"img": body["assets"]["img"]},
    }
    assert read(FIVE, schemas.PATH_SYSTEMONE, inline).body["assets"] == inline["assets"]


@pytest.mark.parametrize("case", PLACED_MEDIA, ids=lambda case: case["name"])
def test_a_placed_image_used_again_stays_where_its_placeholder_is(case) -> None:
    assert read(FIVE, schemas.PATH_SYSTEMONE, case["request"]).body == case["internal"]


@pytest.mark.parametrize(
    "names,limit,message",
    [
        (["<a>", "k" * 65534], 1024, "are 1 to 1,024 bytes and not blank"),
        ([" "], 1024, "are 1 to 1,024 bytes and not blank"),
        (
            [f"{index:04d}" + "r" * 1016 for index in range(65)],
            65536,
            "take 66,300 bytes together, over 65,536",
        ),
    ],
    ids=["long", "blank", "long together"],
)
def test_placed_media_keep_to_the_rules_for_references(names, limit, message) -> None:
    image = {"type": "image", "format": "png", "data_base64": "AAAA"}
    request = {
        "state": [*names, f"Look at {names[0]}."],
        "questions": NOUL,
        "assets": dict.fromkeys(names, image),
    }
    batch = {"model": "d3", "requests": {"a": request}}
    for path, body, at in (
        (schemas.PATH_SYSTEMONE, request, ""),
        (schemas.PATH_BATCH, batch, "requests.a."),
    ):
        with pytest.raises(RequestError) as caught:
            read(FIVE, path, body)
        assert str(caught.value) == f"{at}assets: asset references {message}"
        assert (caught.value.reason, caught.value.limit) == ("asset_reference", limit)


@pytest.mark.parametrize(
    "where",
    [
        lambda name: (f"Look at {name}.", {"type": "noul", "instructions": "Red?"}),
        lambda name: ("A page.", {"type": "noul", "instructions": f"Is {name} red?"}),
        lambda name: (
            "A page.",
            {
                "type": "choice",
                "instructions": "Which?",
                "criteria": {"x": name, "y": "b"},
            },
        ),
    ],
    ids=["state", "instructions", "criteria"],
)
@pytest.mark.parametrize("package", ["d3_package", "d3_turbo_package"])
def test_a_placed_image_used_again_answers_as_an_asset_of_its_own(
    request, png_url, package: str, where
) -> None:
    from starlette.testclient import TestClient
    from vllm_srun.api.app import create_app

    image = {"type": "image", "data_base64": png_url(64, 48, 3).split(",", 1)[1]}

    def ask(client, name: str, assets: dict):
        text, question = where(name)
        response = client.post(
            "/v1/systemone",
            json={
                "state": ["<p>", text],
                "questions": {"q": question},
                "assets": assets,
            },
        )
        return response.status_code, response.json()

    runtime = start_runtime(request.getfixturevalue(package))
    try:
        with TestClient(create_app(runtime, systemone_schema=FIVE)) as client:
            again = ask(client, "<p>", {"<p>": image})
            own = ask(client, "<q>", {"<p>": image, "<q>": image})
    finally:
        runtime.stop()
    assert again == own


def test_an_image_is_not_read_inside_a_videos_placeholder(png_url) -> None:
    image = png_url(64, 48, 3).split(",", 1)[1]
    body = read(
        FIVE,
        schemas.PATH_SYSTEMONE,
        {
            "state": ["<photo>", "<photo>-clip", "Read <photo> and then <photo>-clip."],
            "questions": NOUL,
            "assets": {
                "<photo>": {"type": "image", "data_base64": image},
                "<photo>-clip": {
                    "type": "video",
                    "format": "mp4",
                    "data_base64": "AAAA",
                },
            },
        },
    ).body
    body = assetlib.prepare(body, 1 << 20)
    resolved = assetlib.resolve(body["state"], body["questions"], body["assets"])
    before, photo, after = resolved.state.parts
    assert (before, after) == ("Read ", " and then <photo>-clip.")
    assert photo.asset.text == image
    assert resolved.uses == [photo]


@pytest.mark.parametrize(
    "name,mime",
    [
        ("mp4", "video/mp4"),
        ("webm", "video/webm"),
        ("mov", "video/quicktime"),
        ("mkv", "video/x-matroska"),
        ("ts", "video/mp2t"),
    ],
)
def test_a_five_video_asset_is_read_as_the_data_url_of_its_format(
    name: str, mime: str
) -> None:
    body = {
        "state": ["clip", "What happens?"],
        "questions": NOUL,
        "assets": {"clip": {"type": "video", "format": name, "data_base64": "AAAA"}},
    }
    internal = read(FIVE, schemas.PATH_SYSTEMONE, body).body
    assert internal["videos"] == [f"data:{mime};base64,AAAA"]
    body["assets"]["clip"]["format"] = "avi"
    with pytest.raises(schemas.ReadError, match="mp4, webm, mov, mkv or ts"):
        read(FIVE, schemas.PATH_SYSTEMONE, body)


def test_a_batch_is_named_requests_on_either_schema() -> None:
    body = {
        "model": "m",
        "requests": {
            "a": {"state": "one", "questions": NOUL},
            "b": {"model": "m", "state": GROUNDED, "questions": NOUL},
        },
        "options": {"deadline_ms": 800},
    }
    five = read(FIVE, schemas.PATH_BATCH, body)
    assert five.names == ["a", "b"]
    assert five.body == {
        "model": "m",
        "states": {
            "a": {"state": "one", "questions": NOUL},
            "b": {"state": GROUNDED, "questions": NOUL, "roles": None},
        },
        "options": {"deadline_ms": 800},
    }
    four = read(FOUR, schemas.PATH_BATCH, body)
    assert "roles" not in four.body["states"]["b"]
    with pytest.raises(schemas.ReadError, match="is not the batch's model"):
        read(
            FIVE,
            schemas.PATH_BATCH,
            {
                "model": "m",
                "requests": {"a": {"model": "n", "state": "x", "questions": NOUL}},
            },
        )
    answered = schemas.answer(
        five,
        {"model": "m", "states": {"a": {"answers": {}}}, "usage": {"input_tokens": 1}},
    )
    assert answered == {
        "model": "m",
        "responses": {"a": {"answers": {}}},
        "usage": {"input_tokens": 1},
    }


def test_a_four_runtime_reads_every_request_as_it_came() -> None:
    body = {
        "state": {"request": "x"},
        "questions": {"q": {"type": "choice", "choices": [{"key": "a"}, {"key": "b"}]}},
        "images": [],
    }
    assert read(FOUR, schemas.PATH_SYSTEMONE, body).body is body
    assert read(FIVE, schemas.PATH_DECISIONS, body).body is body


def test_errors_follow_the_clients_schema() -> None:
    native = {
        "error": {
            "code": "question_failed",
            "message": "question 'q' cannot be answered",
            "reason": "question_malformed",
            "question": "q",
            "state": "b",
            "question_error": "invalid_question",
        }
    }
    status, body, _ = schemas.error(FOUR, schemas.PATH_SYSTEMONE, 422, native)
    assert (
        status == 422
        and body["error"] == native["error"]
        and body["detail"] == "question 'q' cannot be answered"
    )
    assert (
        body["code"] == "question_failed"
        and body["question"] == "q"
        and body["state"] == "b"
    )
    status, body, _ = schemas.error(FIVE, schemas.PATH_BATCH, 422, native, batch=True)
    assert status == 422 and "error" not in body
    assert body["detail"] == [
        {
            "loc": ["body", "requests", "b", "questions", "q"],
            "msg": "question 'q' cannot be answered",
            "type": "invalid_question",
        }
    ]
    status, body, headers = schemas.error(
        FIVE,
        schemas.PATH_SYSTEMONE,
        429,
        {"error": {"code": "overloaded", "message": "busy"}},
    )
    assert (status, body, headers) == (
        529,
        {"detail": "busy", "code": "overloaded"},
        {"Retry-After": "1"},
    )
    status, body, _ = schemas.error(
        FIVE,
        schemas.PATH_DECISIONS,
        400,
        {"error": {"code": "invalid_request", "message": "bad"}},
    )
    assert (
        status == 400
        and body["error"]["code"] == "invalid_request"
        and body["detail"] == "bad"
    )


def test_the_five_listing_carries_version_features_and_card() -> None:
    cards = [{"id": "m", "question_types": ["choice", "noul"]}]
    listed = [{"name": "m", "description": "d", "release_date": ""}]
    assert schemas.listing(FIVE, cards, listed) == [
        {
            "name": "m",
            "description": "d",
            "release_date": "",
            "version": "5.0",
            "features": ["choice", "noul"],
            "card": cards[0],
        }
    ]
    assert schemas.listing(FOUR, cards, listed) == listed


def typed(state, roles):
    token = REQUEST_ROLES.set(roles)
    try:
        return read_state(state)
    finally:
        REQUEST_ROLES.reset(token)


def test_roles_that_name_what_the_keys_imply_read_the_state_as_before() -> None:
    state = {
        "request": "Again, the export.",
        "history": "How do I export?",
        "previous_answer": "Use the menu.",
        "answer": "Retry.",
    }
    implicit = typed(state, IMPLICIT_ROLES)
    explicit = typed(
        state,
        {
            "request": "user",
            "history": "context",
            "previous_answer": "context",
            "answer": "answer",
        },
    )
    assert (explicit.parts, explicit.fields) == (implicit.parts, implicit.fields)


@pytest.mark.parametrize("case", IMPLICIT_CASES)
def test_roles_a_router_writes_for_a_four_request_read_as_it_was_written(case) -> None:
    """The Router gives a 4.0 request's keys the roles the runtime's implicit roles give them, whatever their case;
    roles equal to them are the implicit roles, so every family (a vela3_d3 span's target too) reads the state as
    the implicit roles do.
    """
    state, roles = case["state"], case["roles"]
    assert implicit_roles(state) == roles
    read = read_roles({"state": state, "roles": roles})
    assert read is IMPLICIT_ROLES
    implicit, explicit = typed(state, IMPLICIT_ROLES), typed(state, read)
    assert (explicit.parts, explicit.fields) == (implicit.parts, implicit.fields)
    # A span's target: the answer part, else the user part, else the only part; several parts with neither name none.
    wanted = [key for role in ("answer", "user") for key in state if roles[key] == role]
    token = REQUEST_ROLES.set(read)
    try:
        if wanted or len(state) == 1:
            assert spans.default_target(list(state)) == (wanted or list(state))[0]
        else:
            with pytest.raises(QuestionError, match="name the part with over"):
                spans.default_target(list(state))
    finally:
        REQUEST_ROLES.reset(token)


def test_roles_other_than_the_implicit_ones_stay_explicit() -> None:
    state = {"Prompt": "Is the sky green?", "Response": "Yes."}
    roles = {"Prompt": "context", "Response": "answer"}
    assert read_roles({"state": state, "roles": roles}) == roles
    assert read_roles({"state": state, "roles": None}) is None


def test_a_five_state_without_roles_is_the_users_content_as_documented() -> None:
    """The documented difference: {context, answer} is a context and an answer part under vllm-sr/4.0's implicit
    roles, and one user part holding both keys under vllm-sr/5.0 without roles."""
    four = typed(
        GROUNDED,
        read_roles(
            read(
                FOUR, schemas.PATH_SYSTEMONE, {"state": GROUNDED, "questions": NOUL}
            ).body
        ),
    )
    five = typed(
        GROUNDED,
        read_roles(
            read(
                FIVE, schemas.PATH_SYSTEMONE, {"state": GROUNDED, "questions": NOUL}
            ).body
        ),
    )
    assert [part.role for part in four.parts] == ["context", "answer"]
    assert [part.role for part in five.parts] == ["user"]
    assert (
        five.text("user")
        == "context:\nRefunds within 30 days.\n\nanswer:\nYou have 90 days."
    )
    assert (
        four.text("context") == "Refunds within 30 days."
        and four.text("answer") == "You have 90 days."
    )


def test_a_span_reads_the_answer_its_roles_name() -> None:
    token = REQUEST_ROLES.set({"claim": "answer", "notes": "context"})
    try:
        assert spans.default_target(["claim", "notes"]) == "claim"
    finally:
        REQUEST_ROLES.reset(token)
    assert spans.default_target(["request", "answer"]) == "answer"
    assert spans.default_target(["Response", "user"]) == "Response"
    token = REQUEST_ROLES.set(None)
    try:
        assert spans.parts_of({"a": "x", "b": "y"}) == [
            ("user", '{"a": "x", "b": "y"}')
        ]
    finally:
        REQUEST_ROLES.reset(token)


def test_a_span_without_an_answer_reads_the_user_part_never_the_last_by_position() -> (
    None
):
    # The contract's default: the answer part, else the user part, else the only part, whatever the key order.
    assert spans.default_target(["user", "channel"]) == "user"
    assert spans.default_target(["notes", "Request", "channel"]) == "Request"
    assert spans.default_target(["notes"]) == "notes"
    token = REQUEST_ROLES.set({"message": "user", "channel": "context"})
    try:
        assert spans.default_target(["message", "channel"]) == "message"
    finally:
        REQUEST_ROLES.reset(token)
    # Several parts with neither: no part is picked for the question.
    with pytest.raises(QuestionError, match="name the part with over"):
        spans.default_target(["notes", "channel"])
    token = REQUEST_ROLES.set({"a": "context", "b": "context"})
    try:
        with pytest.raises(QuestionError, match=r"one of \['a', 'b'\]"):
            spans.default_target(["a", "b"])
    finally:
        REQUEST_ROLES.reset(token)


def test_a_five_preset_question_asks_the_trained_preset_when_the_model_has_one() -> (
    None
):
    questions = {
        "pii": {
            "type": "span",
            "instructions": "Find personal data.",
            "criteria": {"EMAIL": None},
            "preset": "pii",
            "threshold": 0.4,
        },
        "jailbreak": {
            "type": "choice",
            "instructions": "Attack?",
            "criteria": {"yes": None, "no": None},
            "preset": "jailbreak",
        },
        "legacy": {"preset": "halu"},
    }
    normalized = normalize_presets(questions, ("pii", "halu"))
    assert normalized["pii"] == {"preset": "pii", "threshold": 0.4}
    assert normalized["jailbreak"] == {
        "type": "choice",
        "instructions": "Attack?",
        "criteria": {"yes": None, "no": None},
    }
    assert normalized["legacy"] is questions["legacy"]


@pytest.fixture(scope="module")
def vela2_runtimes(tmp_path_factory):
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.runtime import Runtime
    from vllm_srun.testing.vela2 import write_encoder_package

    package = write_encoder_package(tmp_path_factory.mktemp("schemas") / "vela2")
    started = {}
    for schema in (FIVE, FOUR):
        runtime = Runtime(
            ServeConfig(
                models=(ModelConfig(model=str(package), device="cpu"),),
                systemone_schema=schema,
            )
        )
        runtime.start(background=False)
        started[schema] = runtime
    yield started
    for runtime in started.values():
        runtime.stop()


def post(runtime, path, body, headers=None):
    from starlette.testclient import TestClient
    from vllm_srun.api.app import create_app

    with TestClient(create_app(runtime)) as client:
        response = client.post(path, json=body, headers=headers or {})
    return response.status_code, response.json(), response.headers


def test_a_five_runtime_and_a_four_runtime_read_the_same_object_state_differently(
    vela2_runtimes,
) -> None:
    body = {"state": GROUNDED, "questions": NOUL}
    five = post(vela2_runtimes[FIVE], "/v1/systemone", body)
    four = post(vela2_runtimes[FOUR], "/v1/systemone", body)
    assert five[0] == four[0] == 200
    assert five[1]["usage"]["input_tokens"] != four[1]["usage"]["input_tokens"]
    roles = {"context": "context", "answer": "answer"}
    explicit = post(vela2_runtimes[FIVE], "/v1/systemone", {**body, "roles": roles})
    assert (
        explicit[1]["answers"] == four[1]["answers"]
        and explicit[1]["usage"] == four[1]["usage"]
    )


def test_a_runtime_answers_the_batch_endpoint_and_shapes_its_errors(
    vela2_runtimes,
) -> None:
    status, body, _ = post(
        vela2_runtimes[FIVE],
        "/v1/systemone/batch",
        {
            "model": vela2_runtimes[FIVE].served[0].served_id,
            "requests": {"a": {"state": "one", "questions": NOUL}},
        },
    )
    assert status == 200 and set(body["responses"]) == {"a"} and "states" not in body
    status, body, _ = post(
        vela2_runtimes[FIVE],
        "/v1/systemone",
        {"state": "x", "questions": {"q": {"type": "noul", "colour": "red"}}},
    )
    assert status == 400 and "error" not in body and "colour" in body["detail"]
    status, body, _ = post(
        vela2_runtimes[FOUR],
        "/v1/systemone",
        {"state": "x", "questions": NOUL, "colour": "red"},
    )
    assert (
        status == 400 and body["error"]["code"] == "invalid_request" and body["detail"]
    )


@pytest.mark.parametrize("schema", [FIVE, FOUR])
@pytest.mark.parametrize("case", NO_VALID_QUESTION, ids=lambda case: case["name"])
def test_a_request_without_a_valid_question_answers_as_the_router_answers_it(
    vela2_runtimes, schema, case
) -> None:
    status, body, _ = post(vela2_runtimes[schema], "/v1/decisions", case["request"])
    assert status == case["status"], body
    if "error" in case:
        assert {key: body["error"].get(key) for key in case["error"]} == case[
            "error"
        ], body
    for name, failed in case.get("failed", {}).items():
        for question, reason in failed.items():
            answer = body["states"][name]["answers"][question]
            assert (answer["error"], answer.get("reason")) == (
                "invalid_question",
                reason,
            ), body


EMPTY_STATE_MESSAGE = "the state is empty: send the text the questions are about"
WRONG_TYPE_MESSAGE = "state must be a text or an object of text parts"
SAMPLE_IMAGE = {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="}
SAMPLE_VIDEO = {"type": "video", "format": "mp4", "data_base64": "AAAA"}


@pytest.mark.parametrize("schema", [FIVE, FOUR])
def test_an_empty_or_wrong_typed_state_without_media_is_refused(schema: str) -> None:
    empty_cases = ("", "   ", "\t\n\r", "\u00a0", "\u3000", "\u2028", "\u0085", {})
    for state in empty_cases:
        for extra in (
            {},
            {"assets": {}},
            *([{"images": []}, {"videos": []}] if schema == FOUR else []),
        ):
            with pytest.raises(schemas.ReadError, match=EMPTY_STATE_MESSAGE):
                read(
                    schema,
                    schemas.PATH_SYSTEMONE,
                    {"state": state, "questions": NOUL, **extra},
                )
    for bad in (5, True, False, 3.14):
        with pytest.raises(schemas.ReadError, match=WRONG_TYPE_MESSAGE):
            read(schema, schemas.PATH_SYSTEMONE, {"state": bad, "questions": NOUL})
    if schema == FIVE:
        with pytest.raises(schemas.ReadError, match=WRONG_TYPE_MESSAGE):
            read(
                schema,
                schemas.PATH_SYSTEMONE,
                {
                    "state": ["img", 5],
                    "questions": NOUL,
                    "assets": {"img": SAMPLE_IMAGE},
                },
            )
    # Normal text, Go-non-whitespace U+001C/U+001F, object with a part, array, and null pass.
    for state in ("Hi there", "\x1c", "\x1f", {"user": ""}, ["a"], None):
        read(schema, schemas.PATH_SYSTEMONE, {"state": state, "questions": NOUL})
    # Empty states are accepted when media is present.
    for state in ("", "   ", {}):
        media = [
            {"state": ["img", state], "assets": {"img": SAMPLE_IMAGE}},
            {"state": ["clip", state], "assets": {"clip": SAMPLE_VIDEO}},
            {"state": state, "assets": {"img": SAMPLE_IMAGE}},
        ]
        if schema == FOUR:
            media += [
                {"state": state, "images": ["data:image/png;base64,iVBORw0KGgo="]},
                {"state": state, "videos": ["data:video/mp4;base64,AAAA"]},
            ]
        for payload in media:
            read(schema, schemas.PATH_SYSTEMONE, {**payload, "questions": NOUL})


@pytest.mark.parametrize("schema", [FIVE, FOUR])
def test_a_batch_names_an_entry_with_an_empty_or_wrong_typed_state(schema: str) -> None:
    for state, message in (
        ("", EMPTY_STATE_MESSAGE),
        ("   ", EMPTY_STATE_MESSAGE),
        ({}, EMPTY_STATE_MESSAGE),
        (5, WRONG_TYPE_MESSAGE),
        (True, WRONG_TYPE_MESSAGE),
    ):
        with pytest.raises(schemas.ReadError, match=rf"^requests\.b\.{message}$"):
            read(
                schema,
                schemas.PATH_BATCH,
                {
                    "model": "m",
                    "requests": {
                        "a": {"state": "one", "questions": NOUL},
                        "b": {"state": state, "questions": NOUL},
                    },
                },
            )
    batch_ok: dict[str, object] = {
        "a": {"state": "one", "questions": NOUL},
        "b": {"state": ["img", ""], "questions": NOUL, "assets": {"img": SAMPLE_IMAGE}},
        "d": {"state": "", "questions": NOUL, "assets": {"img": SAMPLE_IMAGE}},
    }
    if schema == FIVE:
        batch_ok["c"] = {
            "state": ["clip", ""],
            "questions": NOUL,
            "assets": {"clip": SAMPLE_VIDEO},
        }
    read(schema, schemas.PATH_BATCH, {"model": "m", "requests": batch_ok})
    if schema == FOUR:
        # Both plain and shared-assets 4.0 states batches refuse an empty entry, matching Go.
        for extra in ({}, {"assets": {"img": SAMPLE_IMAGE}}):
            with pytest.raises(
                schemas.ReadError, match=rf"^states\.b\.{EMPTY_STATE_MESSAGE}$"
            ):
                read(
                    schema,
                    schemas.PATH_SYSTEMONE,
                    {
                        **extra,
                        "states": {
                            "a": {"state": "one", "questions": NOUL},
                            "b": {"state": "", "questions": NOUL},
                        },
                    },
                )
        read(
            schema,
            schemas.PATH_SYSTEMONE,
            {
                "states": {
                    "a": {"state": "one", "questions": NOUL},
                    "b": {
                        "state": "",
                        "images": ["data:image/png;base64,iVBORw0KGgo="],
                        "questions": NOUL,
                    },
                }
            },
        )


@pytest.mark.parametrize("schema", [FIVE, FOUR])
def test_systemone_refuses_empty_states_before_inference_on_decision2_and_decision3(
    qwen3_runtime, d3_runtime, png_url, mp4_url, monkeypatch, schema: str
) -> None:
    from starlette.testclient import TestClient
    from vllm_srun.api.app import create_app

    image_url = png_url(64, 48, 7)
    image_asset = {
        "type": "image",
        "format": "png",
        "data_base64": image_url.split(",", 1)[1],
    }
    video_url = mp4_url(64, 48, 4, 4.0, 7)
    video_asset = {
        "type": "video",
        "format": "mp4",
        "data_base64": video_url.split(",", 1)[1],
    }

    for runtime in (qwen3_runtime, d3_runtime):
        calls = 0
        real_call = runtime.call

        async def counted_call(*args, _real=real_call, **kwargs):
            nonlocal calls
            calls += 1
            return await _real(*args, **kwargs)

        monkeypatch.setattr(runtime, "call", counted_call)
        with TestClient(create_app(runtime, systemone_schema=schema)) as client:
            for empty in ("", "   ", {}):
                refused = client.post(
                    "/v1/systemone", json={"state": empty, "questions": NOUL}
                )
                assert refused.status_code == 400, refused.text
                body = refused.json()
                assert (body["code"], body["detail"]) == (
                    "invalid_request",
                    EMPTY_STATE_MESSAGE,
                )
                assert (
                    ("error" not in body)
                    if schema == FIVE
                    else (body["error"]["message"] == EMPTY_STATE_MESSAGE)
                )
            batch_refused = client.post(
                "/v1/systemone/batch",
                json={
                    "model": runtime.served[0].served_id,
                    "requests": {
                        "a": {"state": "What is 2+2?", "questions": NOUL},
                        "b": {"state": "   ", "questions": NOUL},
                    },
                },
            )
            assert batch_refused.status_code == 400, batch_refused.text
            assert (batch_refused.json()["code"], batch_refused.json()["detail"]) == (
                "invalid_request",
                f"requests.b.{EMPTY_STATE_MESSAGE}",
            )
            assert calls == 0
            answered = client.post(
                "/v1/systemone", json={"state": "What is 2+2?", "questions": NOUL}
            )
            assert (
                answered.status_code == 200
                and 0.0 <= answered.json()["answers"]["q"]["noul"] <= 1.0
            )
            assert calls > 0

    with TestClient(create_app(d3_runtime, systemone_schema=schema)) as client:
        for empty in ("", "   ", {}):
            payloads = (
                (
                    {"state": ["<p>", empty], "assets": {"<p>": image_asset}},
                    {"state": ["<v>", empty], "assets": {"<v>": video_asset}},
                )
                if schema == FIVE
                else (
                    {"state": empty, "images": [image_url]},
                    {"state": empty, "videos": [video_url]},
                    {"state": ["<p>", empty], "assets": {"<p>": image_asset}},
                )
            )
            for payload in payloads:
                ok = client.post("/v1/systemone", json={**payload, "questions": NOUL})
                assert (
                    ok.status_code == 200
                    and 0.0 <= ok.json()["answers"]["q"]["noul"] <= 1.0
                )
        # An unplaced asset beside an empty state passes the empty-state check and reaches question validation.
        with_asset = client.post(
            "/v1/systemone",
            json={
                "state": "",
                "questions": {"q": {"type": "noul", "instructions": "Is <p> red?"}},
                "assets": {"<p>": image_asset},
            },
        )
        assert with_asset.status_code == 422, with_asset.text
        assert with_asset.json()["reason"] == "question_images_unsupported"
