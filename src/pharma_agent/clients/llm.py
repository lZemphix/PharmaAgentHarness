"""OpenAI-compatible LLM client for local llama.cpp (MedGemma 2 E4B, Qwen, etc.)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI

from pharma_agent.config import AppConfig, ReasoningMode


class LLMConnectionError(RuntimeError):
    """Raised when the local inference server cannot be reached or fails."""


@dataclass
class LLMCallResponse:
    """Normalized LLM response with timing, reasoning, cache, speed, and full raw API telemetry."""

    content: str | None
    tool_calls: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning_tokens: int | None
    cached_tokens: int | None
    latency_sec: float
    tokens_per_sec: float | None
    finish_reason: str | None
    max_tokens_requested: int | None = None
    reasoning_content: str | None = None
    request_params: dict[str, Any] = field(default_factory=dict)
    raw_api_response: dict[str, Any] = field(default_factory=dict)


def _safe_serialize_obj(obj: Any, depth: int = 0) -> Any:
    """Safely convert OpenAI SDK Pydantic objects or test SimpleNamespaces into JSON-serializable dicts."""
    if depth > 6:
        return str(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _safe_serialize_obj(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize_obj(x, depth + 1) for x in obj]
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
            extra = getattr(obj, "model_extra", None)
            if isinstance(dumped, dict) and isinstance(extra, dict):
                for k, v in extra.items():
                    if k not in dumped:
                        dumped[k] = _safe_serialize_obj(v, depth + 1)
            return _safe_serialize_obj(dumped, depth + 1)
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return {
            str(k): _safe_serialize_obj(v, depth + 1)
            for k, v in vars(obj).items()
            if not str(k).startswith("_")
        }
    return str(obj)


def _extract_reasoning_content(msg: Any) -> str | None:
    """Extract reasoning_content / reasoning from OpenAI-compatible message or model_extra."""
    rc = getattr(msg, "reasoning_content", None)
    if not rc and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
        rc = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
    if not rc:
        rc = getattr(msg, "reasoning", None)
    if isinstance(rc, str) and rc.strip():
        return rc
    return None


def _extract_llama_tokens_per_sec(raw_response: Any) -> float | None:
    """Extract generation speed if llama-server provides timings metadata."""
    timings = getattr(raw_response, "timings", None)
    if timings is None and hasattr(raw_response, "model_extra") and isinstance(raw_response.model_extra, dict):
        timings = raw_response.model_extra.get("timings")
    if isinstance(timings, dict):
        pps = timings.get("predicted_per_second")
        if isinstance(pps, (int, float)) and pps > 0:
            return float(pps)
        pred_n = timings.get("predicted_n")
        pred_ms = timings.get("predicted_ms")
        if isinstance(pred_n, (int, float)) and isinstance(pred_ms, (int, float)) and pred_ms > 0:
            return float(pred_n) / (float(pred_ms) / 1000.0)
    return None


def _extract_optional_token_detail(usage: Any, detail_attr: str, field_name: str) -> int | None:
    if usage is None:
        return None
    details = getattr(usage, detail_attr, None)
    if details is None and hasattr(usage, "model_extra") and isinstance(usage.model_extra, dict):
        details = usage.model_extra.get(detail_attr)
    if isinstance(details, dict):
        val = details.get(field_name)
        return int(val) if isinstance(val, int) else None
    if details is not None:
        val = getattr(details, field_name, None)
        return int(val) if isinstance(val, int) else None
    return None


class LLMClient:
    """Wrapper around OpenAI Python SDK targeting local llama-server or compatible endpoints."""

    def __init__(self, config: AppConfig, sdk_client: Any | None = None) -> None:
        self._config = config
        self._client = sdk_client or OpenAI(
            base_url=config.llm_base_url,
            api_key=config.llm_api_key,
            timeout=config.llm_timeout_sec,
            max_retries=1,
        )
        self._discovered_model_id: str | None = None
        self._supports_json_schema = config.llm_use_json_schema
        self._supports_reasoning_extra = True
        self._supports_seed = config.llm_seed is not None

    def discover_model(self) -> str:
        """Fetch active model identifier from GET /v1/models (or use configured override)."""
        if self._config.llm_model:
            self._discovered_model_id = self._config.llm_model
            return self._discovered_model_id
        if self._discovered_model_id:
            return self._discovered_model_id

        try:
            models_page = self._client.models.list()
        except (APIConnectionError, APITimeoutError) as exc:
            raise LLMConnectionError(
                f"Cannot connect to local llama-server at {self._config.llm_base_url}: {exc}"
            ) from exc
        except Exception as exc:
            raise LLMConnectionError(f"Failed to query /v1/models: {exc}") from exc

        data = getattr(models_page, "data", None) or []
        if not data:
            raise LLMConnectionError(
                f"No models returned by {self._config.llm_base_url}/models"
            )
        model_id = getattr(data[0], "id", None)
        if not model_id:
            raise LLMConnectionError("Model object returned by /v1/models has no 'id'")
        self._discovered_model_id = str(model_id)
        return self._discovered_model_id

    def list_models(self) -> list[str]:
        """List all available model IDs from /v1/models."""
        try:
            models_page = self._client.models.list()
        except Exception as exc:
            raise LLMConnectionError(
                f"Failed to connect to {self._config.llm_base_url}/models: {exc}"
            ) from exc
        return [str(m.id) for m in (getattr(models_page, "data", None) or []) if getattr(m, "id", None)]

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        model_id: str | None = None,
        response_schema: dict[str, Any] | None = None,
        schema_name: str = "structured_response",
        reasoning_mode: ReasoningMode = "auto",
        max_tokens: int | None = None,
        use_json_schema: bool | None = None,
    ) -> LLMCallResponse:
        """Execute a chat completion request with optional JSON schema, seed, per-stage max_tokens, and reasoning controls."""
        resolved_model = model_id or self.discover_model()
        resolved_max_tokens = max_tokens if max_tokens is not None else self._config.llm_max_tokens
        kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": self._config.llm_temperature,
            "max_tokens": resolved_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        if self._supports_seed and self._config.llm_seed is not None:
            kwargs["seed"] = self._config.llm_seed

        schema_allowed = self._supports_json_schema if use_json_schema is None else (use_json_schema and self._supports_json_schema)
        if response_schema is not None and schema_allowed and not tools:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": response_schema,
                },
            }

        if reasoning_mode in ("on", "off") and self._supports_reasoning_extra:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": reasoning_mode == "on",
                }
            }

        t0 = time.perf_counter()
        response, actual_kwargs = self._create_with_graceful_fallback(kwargs)
        elapsed = time.perf_counter() - t0

        choice = response.choices[0]
        msg = choice.message
        raw_tool_calls = getattr(msg, "tool_calls", None) or []
        parsed_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = getattr(tc, "function", None)
            parsed_calls.append(
                {
                    "id": getattr(tc, "id", None) or f"call_{idx}",
                    "name": getattr(fn, "name", "") if fn else "",
                    "arguments": getattr(fn, "arguments", "{}") if fn else "{}",
                }
            )

        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
        reasoning_tokens = _extract_optional_token_detail(usage, "completion_tokens_details", "reasoning_tokens")
        cached_tokens = _extract_optional_token_detail(usage, "prompt_tokens_details", "cached_tokens")
        tps = _extract_llama_tokens_per_sec(response)
        reasoning_content = _extract_reasoning_content(msg)

        sanitized_request_params: dict[str, Any] = {
            "model": actual_kwargs.get("model"),
            "temperature": actual_kwargs.get("temperature"),
            "max_tokens": actual_kwargs.get("max_tokens"),
            "seed": actual_kwargs.get("seed"),
            "messages_count": len(messages),
            "tools_enabled": bool(actual_kwargs.get("tools")),
            "tool_choice": actual_kwargs.get("tool_choice"),
            "response_format_type": (
                actual_kwargs["response_format"].get("type")
                if isinstance(actual_kwargs.get("response_format"), dict)
                else None
            ),
            "response_format_schema_name": (
                actual_kwargs["response_format"].get("json_schema", {}).get("name")
                if isinstance(actual_kwargs.get("response_format"), dict)
                else None
            ),
            "reasoning_mode_requested": reasoning_mode,
            "extra_body": actual_kwargs.get("extra_body"),
        }
        raw_api_dict = _safe_serialize_obj(response)
        if not isinstance(raw_api_dict, dict):
            raw_api_dict = {"raw": str(raw_api_dict)}

        return LLMCallResponse(
            content=getattr(msg, "content", None),
            tool_calls=parsed_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
            latency_sec=elapsed,
            tokens_per_sec=tps,
            finish_reason=getattr(choice, "finish_reason", None),
            max_tokens_requested=actual_kwargs.get("max_tokens"),
            reasoning_content=reasoning_content,
            request_params=sanitized_request_params,
            raw_api_response=raw_api_dict,
        )

    def _create_with_graceful_fallback(self, kwargs: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        """Retry without optional parameters (response_format, extra_body, seed) if server rejects them."""
        attempt_kwargs = dict(kwargs)
        for _ in range(4):
            try:
                resp = self._client.chat.completions.create(**attempt_kwargs)
                return resp, attempt_kwargs
            except BadRequestError as exc:
                msg = str(exc).lower()
                if "response_format" in attempt_kwargs and ("response_format" in msg or "schema" in msg or "grammar" in msg):
                    attempt_kwargs.pop("response_format", None)
                    self._supports_json_schema = False
                    continue
                if "extra_body" in attempt_kwargs and (
                    "chat_template_kwargs" in msg or "enable_thinking" in msg or "extra" in msg or "unknown" in msg
                ):
                    attempt_kwargs.pop("extra_body", None)
                    self._supports_reasoning_extra = False
                    continue
                if "seed" in attempt_kwargs and "seed" in msg:
                    attempt_kwargs.pop("seed", None)
                    self._supports_seed = False
                    continue
                raise LLMConnectionError(f"LLM rejected request (400): {exc}") from exc
            except TypeError as exc:
                err = str(exc)
                if "extra_body" in attempt_kwargs and "extra_body" in err:
                    attempt_kwargs.pop("extra_body", None)
                    self._supports_reasoning_extra = False
                    continue
                if "response_format" in attempt_kwargs and "response_format" in err:
                    attempt_kwargs.pop("response_format", None)
                    self._supports_json_schema = False
                    continue
                if "seed" in attempt_kwargs and "seed" in err:
                    attempt_kwargs.pop("seed", None)
                    self._supports_seed = False
                    continue
                raise LLMConnectionError(f"LLM client type error: {exc}") from exc
            except (APIConnectionError, APITimeoutError) as exc:
                raise LLMConnectionError(f"LLM inference error/timeout: {exc}") from exc
            except Exception as exc:
                raise LLMConnectionError(f"LLM chat completion failed: {exc}") from exc

        raise LLMConnectionError("LLM request failed after parameter fallback.")
