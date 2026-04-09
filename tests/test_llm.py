from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from logicmatch.errors import LLMError
from logicmatch.llm import (
    LLMResponse,
    OpenRouterClient,
    ResponseArtifactError,
    StructuredOutputError,
    extract_json_object,
)
from logicmatch.runner import model_request_options


def test_extract_json_object_accepts_plain_and_fenced() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_object_rejects_trailing_text() -> None:
    with pytest.raises(LLMError, match="after"):
        extract_json_object('{"a": 1} commentary')


def test_request_key_is_stable_and_sensitive() -> None:
    one = OpenRouterClient._request_key({"a": 1, "b": 2})
    two = OpenRouterClient._request_key({"b": 2, "a": 1})
    three = OpenRouterClient._request_key({"a": 2, "b": 2})
    assert one == two
    assert one != three


def test_parse_response_empty_content_preserves_response_id() -> None:
    response = {
        "model": "m",
        "provider": "test-provider",
        "choices": [{"message": {"content": None}, "finish_reason": "stop"}],
    }

    with pytest.raises(ResponseArtifactError, match="content is empty") as caught:
        OpenRouterClient._parse_response(
            {"model": "m"},
            response,
            response_id="empty-response-id",
        )

    assert caught.value.response_id == "empty-response-id"


def test_identical_payloads_are_sent_again_and_recorded_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"model": "m"}
    request_key = OpenRouterClient._request_key(payload)
    replies = [
        {"model": "m", "choices": [{"message": {"content": "first"}, "finish_reason": "stop"}], "usage": {"cost": 0.1}},
        {"model": "m", "choices": [{"message": {"content": "second"}, "finish_reason": "stop"}], "usage": {"cost": 0.1}},
    ]

    class Reply:
        def __init__(self, body: dict[str, object]) -> None:
            self.body = json.dumps(body).encode("utf-8")

        def __enter__(self) -> "Reply":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return self.body

    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: Reply(replies.pop(0)))
    client = OpenRouterClient(
        api_key="test-key",
        raw_response_dir=tmp_path / "raw",
        max_retries=0,
    )

    first = client._chat(payload)
    second = client._chat(payload)

    assert (first.content, second.content) == ("first", "second")
    assert first.response_id != second.response_id
    assert not replies
    assert len(list((tmp_path / "raw").glob(f"{request_key}-*.json"))) == 2


def test_empty_reply_without_usage_is_retried_and_not_recorded_as_a_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"model": "m"}
    request_key = OpenRouterClient._request_key(payload)
    replies = [
        {"model": "m", "choices": [{"message": {"content": None}, "finish_reason": "stop"}]},
        {"model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"cost": 0.1}},
    ]

    class Reply:
        def __init__(self, body: dict[str, object]) -> None:
            self.body = json.dumps(body).encode("utf-8")

        def __enter__(self) -> "Reply":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return self.body

    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: Reply(replies.pop(0)))
    monkeypatch.setattr("logicmatch.llm.time.sleep", lambda seconds: None)
    client = OpenRouterClient(
        api_key="test-key",
        raw_response_dir=tmp_path / "raw",
        max_retries=1,
    )

    response = client._chat(payload)

    assert response.content == "ok"
    records = list((tmp_path / "raw").glob(f"{request_key}-*.json"))
    assert len(records) == 1
    assert json.loads(records[0].read_text(encoding="utf-8"))["choices"][0]["message"]["content"] == "ok"
    assert len(list((tmp_path / "raw").glob(f"{request_key}.empty-*.json"))) == 1


def test_error_body_is_retried_and_not_recorded_as_a_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"model": "m"}
    request_key = OpenRouterClient._request_key(payload)
    replies = [
        {"id": "gen-1", "error": {"message": "Upstream error", "code": 502}},
        {"model": "m", "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"cost": 0.1}},
    ]

    class Reply:
        def __init__(self, body: dict[str, object]) -> None:
            self.body = json.dumps(body).encode("utf-8")

        def __enter__(self) -> "Reply":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return self.body

    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: Reply(replies.pop(0)))
    monkeypatch.setattr("logicmatch.llm.time.sleep", lambda seconds: None)
    client = OpenRouterClient(
        api_key="test-key",
        raw_response_dir=tmp_path / "raw",
        max_retries=1,
    )

    assert client._chat(payload).content == "ok"
    assert len(list((tmp_path / "raw").glob(f"{request_key}.error-*.json"))) == 1


def test_gpt_oss_profile_excludes_failed_provider_and_uses_low_reasoning() -> None:
    options = model_request_options("openai/gpt-oss-120b")
    assert options["provider_preferences"]["ignore"] == ["coreweave"]
    assert options["provider_preferences"]["require_parameters"] is True
    assert options["reasoning"] == {"effort": "low", "exclude": True}


def test_chat_json_builds_strict_response_format_payload() -> None:
    class CapturingClient(OpenRouterClient):
        def __init__(self) -> None:
            super().__init__(api_key="test-key")
            self.payload: dict[str, object] = {}

        def _chat(self, payload):  # type: ignore[no-untyped-def]
            self.payload = dict(payload)
            return LLMResponse(
                content='{"a": 1}',
                model_requested="m",
                model_returned="m",
                provider="test",
                prompt_tokens=1,
                completion_tokens=1,
                total_cost=0.0,
                response_id="h",
            )

    client = CapturingClient()
    value, _ = client.chat_json(
        model="m",
        messages=[{"role": "user", "content": "return JSON"}],
        max_tokens=100,
        schema_name="simple",
        schema={"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
        provider_preferences={"require_parameters": True},
        reasoning={"effort": "low"},
    )

    assert value == {"a": 1}
    assert client.payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "simple",
            "strict": True,
            "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
        },
    }
    assert "tools" not in client.payload
    assert client.payload["provider"] == {"require_parameters": True}
    assert client.payload["reasoning"] == {"effort": "low"}


def test_chat_json_preserves_id_for_invalid_structured_output() -> None:
    class InvalidClient(OpenRouterClient):
        def __init__(self) -> None:
            super().__init__(api_key="test-key")

        def _chat(self, payload):  # type: ignore[no-untyped-def]
            return LLMResponse(
                content='{"truncated":',
                model_requested="m",
                model_returned="m",
                provider="test",
                prompt_tokens=1,
                completion_tokens=1,
                total_cost=0.0,
                response_id="paid-response-id",
            )

    with pytest.raises(StructuredOutputError) as caught:
        InvalidClient().chat_json(
            model="m",
            messages=[{"role": "user", "content": "return JSON"}],
            max_tokens=10,
            schema_name="simple",
            schema={"type": "object"},
        )

    assert caught.value.response.response_id == "paid-response-id"
