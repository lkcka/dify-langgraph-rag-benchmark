"""Клиент OpenRouter с rate limit, retry и парсингом в Pydantic-модели."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Literal, TypeVar

from dotenv import load_dotenv
from openai import APIStatusError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from rag_compare.common.schemas import LlmCallStats

T = TypeVar("T", bound=BaseModel)

StepName = Literal["generate", "verify", "correct"]

# Пауза между ЛЮБЫМИ запросами (~20 req/min → ~3–4 с)
_RATE_LIMIT_SECONDS = 3.5
_MAX_RETRIES = 3
_BACKOFF_BASE_SECONDS = 1.0
_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Глобальный rate limiter (общий на процесс)
_rate_lock = asyncio.Lock()
_last_call_monotonic: float | None = None

_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class LlmClientError(Exception):
    """Техническая ошибка вызова LLM после исчерпания retry."""

    def __init__(self, message: str, stats: LlmCallStats) -> None:
        super().__init__(message)
        self.stats = stats


def _strip_json_fences(text: str) -> str:
    """Убрать markdown-ограждения ```json ... ```, если модель их добавила."""
    match = _FENCE_RE.match(text.strip())
    if match:
        return match.group(1).strip()
    return text.strip()


def _extract_usage(
    response: object,
) -> tuple[int | None, int | None, int | None]:
    """Достать token usage из ответа OpenAI SDK (если есть)."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None, None
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    return prompt, completion, total


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


async def _await_rate_limit() -> None:
    """Глобальный throttle: минимум 3.5 с между любыми вызовами."""
    global _last_call_monotonic
    async with _rate_lock:
        now = time.monotonic()
        if _last_call_monotonic is not None:
            elapsed = now - _last_call_monotonic
            remaining = _RATE_LIMIT_SECONDS - elapsed
            if remaining > 0:
                await asyncio.sleep(remaining)
        _last_call_monotonic = time.monotonic()


class OpenRouterClient:
    """Async-клиент OpenRouter через openai SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        load_dotenv()
        resolved_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        resolved_model = model or os.environ.get("OPENROUTER_MODEL")
        if not resolved_key:
            raise ValueError("OPENROUTER_API_KEY не задан в окружении / .env")
        if not resolved_model:
            raise ValueError("OPENROUTER_MODEL не задан в окружении / .env")

        self.model = resolved_model
        self.temperature = temperature
        self._client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=_OPENROUTER_BASE_URL,
        )

    async def complete(
        self,
        *,
        step: StepName,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, LlmCallStats]:
        """Вызвать модель, распарсить JSON в `response_model`, вернуть объект + stats.

        Rate limit применяется перед каждой HTTP-попыткой.
        При 429/5xx — exponential backoff, максимум `_MAX_RETRIES` повторов.
        """
        last_error: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None
        started = time.perf_counter()

        for attempt in range(_MAX_RETRIES + 1):
            await _await_rate_limit()
            try:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                prompt_tokens, completion_tokens, total_tokens = _extract_usage(
                    response
                )
                raw = response.choices[0].message.content or ""
                parsed = self._parse_response(raw, response_model)
                latency_ms = (time.perf_counter() - started) * 1000.0
                stats = LlmCallStats(
                    step=step,
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    ok=True,
                    error=None,
                )
                return parsed, stats

            except (RateLimitError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                if isinstance(exc, RateLimitError):
                    status = 429
                if status is None or not _is_retryable_status(int(status)):
                    last_error = str(exc)
                    break
                last_error = str(exc)
                if attempt >= _MAX_RETRIES:
                    break
                await asyncio.sleep(_BACKOFF_BASE_SECONDS * (2**attempt))

            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                # Ошибка парсинга: один дополнительный retry по DESIGN §8 (≤1),
                # учитываем в общем лимите попыток.
                last_error = f"parse_error: {exc}"
                if attempt >= _MAX_RETRIES:
                    break
                await asyncio.sleep(_BACKOFF_BASE_SECONDS * (2**attempt))

            except Exception as exc:  # noqa: BLE001 — фиксируем любую сетевую/SDK ошибку
                last_error = str(exc)
                break

        latency_ms = (time.perf_counter() - started) * 1000.0
        stats = LlmCallStats(
            step=step,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            ok=False,
            error=last_error,
        )
        raise LlmClientError(last_error or "unknown LLM error", stats=stats)

    @staticmethod
    def _parse_response(raw: str, response_model: type[T]) -> T:
        """Разобрать текст модели в Pydantic-модель; заполнить raw_response при наличии."""
        cleaned = _strip_json_fences(raw)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("ожидался JSON-объект")
        # raw_response — отладочное поле схем Generate/Verify; в JSON модели его нет
        if "raw_response" in response_model.model_fields:
            data = {**data, "raw_response": raw}
        return response_model.model_validate(data)


async def reset_rate_limiter_for_tests() -> None:
    """Сбросить глобальный throttle (только для unit-тестов)."""
    global _last_call_monotonic
    async with _rate_lock:
        _last_call_monotonic = None
