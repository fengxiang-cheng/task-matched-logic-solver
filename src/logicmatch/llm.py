from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import LLMError


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model_requested: str
    model_returned: str
    provider: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_cost: float | None
    response_id: str


class ResponseArtifactError(LLMError):
    """A terminal model-response failure backed by a saved response artifact.

    A response that arrived and was paid for has a saved record, and its shape
    or content cannot be repaired after the fact. Keeping that record's
    identity on the error lets the runner count the failure exactly once
    instead of paying for another attempt on every resume.
    """

    def __init__(self, message: str, response_id: str) -> None:
        super().__init__(message)
        self.response_id = response_id


class StructuredOutputError(ResponseArtifactError):
    """A provider response existed but its final content was unusable.

    Either the JSON transport received content that is not a valid object, or
    the text transport received nothing to hand to a solver.
    """

    def __init__(self, message: str, response: LLMResponse) -> None:
        super().__init__(message, response.response_id)
        self.response = response


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract exactly one JSON object, tolerating a Markdown code fence."""
    stripped = text.strip()
    if stripped.startswith("```"):
        first_newline = stripped.find("\n")
        if first_newline < 0 or not stripped.endswith("```"):
            raise LLMError("Malformed Markdown fence in model response")
        stripped = stripped[first_newline + 1 : -3].strip()
    decoder = json.JSONDecoder()
    try:
        value, end = decoder.raw_decode(stripped)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model response is not valid JSON: {exc}") from exc
    if stripped[end:].strip():
        raise LLMError("Model response contains text after the JSON object")
    if not isinstance(value, dict):
        raise LLMError("Model response must be a JSON object")
    return value


def is_empty_without_usage(response_payload: Any) -> bool:
    """Whether a reply has no content, no tool call, and no usage."""
    try:
        message = response_payload["choices"][0]["message"]
        usage = response_payload.get("usage")
        tool_calls = message.get("tool_calls")
        content = message.get("content")
    except (AttributeError, KeyError, IndexError, TypeError):
        return False
    return not usage and not tool_calls and not (isinstance(content, str) and content.strip())


def delivery_failure(response_payload: Any) -> str | None:
    """Name a reply that is an error body or empty without usage; None for a model output."""
    if isinstance(response_payload, Mapping) and response_payload.get("error") and not response_payload.get("choices"):
        return "error"
    return "empty" if is_empty_without_usage(response_payload) else None


class OpenRouterClient:
    """Small auditable OpenAI-compatible client."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        raw_response_dir: str | Path = "artifacts/raw_responses",
        timeout_seconds: int = 180,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise LLMError("Set OPENROUTER_API_KEY in the environment")
        self.base_url = base_url.rstrip("/")
        self.raw_response_dir = Path(raw_response_dir)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @staticmethod
    def _request_key(payload: Mapping[str, Any]) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def chat_text(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
        seed: int = 20260813,
        provider_preferences: Mapping[str, Any] | None = None,
        reasoning: Mapping[str, Any] | None = None,
    ) -> tuple[str, LLMResponse]:
        """Request free-form text, used for solver source translations.

        The response carries the solver's own syntax, so no response format,
        schema or tool call is attached: constraining the shape of the reply
        would mean re-encoding the source inside JSON.
        """

        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
        }
        if provider_preferences is not None:
            payload["provider"] = dict(provider_preferences)
        if reasoning is not None:
            payload["reasoning"] = dict(reasoning)
        response = self._chat(payload)
        content = response.content.strip()
        if not content:
            raise StructuredOutputError("Model returned empty translation", response)
        return content, response

    def chat_json(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
        seed: int = 20260813,
        schema_name: str,
        schema: Mapping[str, Any],
        provider_preferences: Mapping[str, Any] | None = None,
        reasoning: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
        }
        if provider_preferences is not None:
            payload["provider"] = dict(provider_preferences)
        if reasoning is not None:
            payload["reasoning"] = dict(reasoning)
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        }
        response = self._chat(payload)
        try:
            value = extract_json_object(response.content)
        except LLMError as exc:
            # Preserve the response identity so an invalid, already-paid model
            # output remains auditable and is not mistaken for a transient API
            # failure on resume.
            raise StructuredOutputError(str(exc), response) from exc
        return value, response

    def _chat(self, payload: Mapping[str, Any]) -> LLMResponse:
        key = self._request_key(payload)
        request_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=request_data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-OpenRouter-Title": "LogicMatch",
            },
            method="POST",
        )
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts += 1
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as handle:
                    raw = handle.read().decode("utf-8")
                response_payload = json.loads(raw)
                failure = delivery_failure(response_payload)
                if failure:
                    # A failed delivery is not a model output: keep it for audit and retry.
                    self._atomic_json(self.raw_response_dir / f"{key}.{failure}-{time.time_ns()}.json", response_payload)
                    last_error = LLMError(f"Provider delivery failed ({failure})")
                else:
                    response_id = f"{key}-{uuid.uuid4().hex}"
                    self._atomic_json(self.raw_response_dir / f"{response_id}.json", response_payload)
                    return self._parse_response(payload, response_payload, response_id=response_id)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[-2000:]
                last_error = LLMError(f"OpenRouter HTTP {exc.code}: {body}")
                if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_error = exc
            if attempt < self.max_retries:
                delay = min(30.0, 1.5 * (2**attempt)) + random.Random(f"{key}:{attempt}").random()
                time.sleep(delay)
        attempt_label = "attempt" if attempts == 1 else "attempts"
        raise LLMError(f"Model request failed after {attempts} {attempt_label}: {last_error}")

    @staticmethod
    def _atomic_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".tmp-{os.getpid()}")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    @staticmethod
    def _parse_response(
        request_payload: Mapping[str, Any], response_payload: Mapping[str, Any], *, response_id: str
    ) -> LLMResponse:
        try:
            choice = response_payload["choices"][0]
            message = choice["message"]
            content = message.get("content")
            usage_payload = response_payload.get("usage")
            usage = usage_payload if isinstance(usage_payload, Mapping) else {}
            provider = response_payload.get("provider")
            returned_model = response_payload.get("model") or request_payload["model"]
        except ResponseArtifactError:
            raise
        except (AttributeError, KeyError, IndexError, TypeError) as exc:
            raise ResponseArtifactError(
                f"Unexpected model response shape: {exc}", response_id
            ) from exc
        if not isinstance(content, str) or not content.strip():
            raise ResponseArtifactError("Model response content is empty", response_id)
        cost = usage.get("cost")
        return LLMResponse(
            content=content,
            model_requested=str(request_payload["model"]),
            model_returned=str(returned_model),
            provider=str(provider) if provider is not None else None,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_cost=float(cost) if isinstance(cost, (int, float)) else None,
            response_id=response_id,
        )
