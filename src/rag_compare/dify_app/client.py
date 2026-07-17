"""Клиент Dify Workflow API: тот же вход/выход, что у LangGraph."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from rag_compare.common.llm_client import _await_rate_limit
from rag_compare.common.schemas import (
    ContextParagraph,
    LlmCallStats,
    PipelineInput,
    PipelineOutput,
    SupportingFact,
)

# Таймаут HTTP: LLM-workflow может отвечать долго
_HTTP_TIMEOUT_SECONDS = 120.0
# Идентификатор пользователя для Dify API (трейсинг, не секрет)
_DIFY_USER = "rag-compare-runner"


def format_context_text(paragraphs: list[ContextParagraph]) -> str:
    """Сериализация 10 параграфов в формат из DESIGN.md §2."""
    blocks: list[str] = []
    for paragraph in paragraphs:
        header = f"[{paragraph.index}] Title: {paragraph.title}"
        body = "\n".join(paragraph.sentences)
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def _parse_supporting_facts(raw: Any) -> list[SupportingFact]:
    """Разобрать final_supporting_facts: список или JSON-строка от Dify."""
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list):
        raise ValueError(
            f"final_supporting_facts: ожидался list или JSON-строка, получено {type(raw)}"
        )
    return [SupportingFact.model_validate(item) for item in raw]


def _error_output(
    question_id: str,
    *,
    error: str,
    total_latency_ms: float,
) -> PipelineOutput:
    """PipelineOutput при технической ошибке (success=False)."""
    return PipelineOutput(
        question_id=question_id,
        system="dify",
        success=False,
        corrected=False,
        final_answer="",
        final_supporting_facts=[],
        verification=None,
        calls=[],
        total_latency_ms=total_latency_ms,
        total_llm_calls=0,
        error=error,
    )


async def run_dify_workflow(input_data: PipelineInput) -> PipelineOutput:
    """Вызвать Dify Workflow (blocking) и смапить ответ в PipelineOutput.

    Перед запросом — тот же глобальный rate limit 3.5 с, что в llm_client.
    При HTTP/таймауте/парсинге возвращает success=False, не бросает исключение.
    """
    load_dotenv()
    api_url = os.environ.get("DIFY_API_URL")
    api_key = os.environ.get("DIFY_API_KEY")
    started = time.perf_counter()

    if not api_url:
        return _error_output(
            input_data.question_id,
            error="DIFY_API_URL не задан в окружении / .env",
            total_latency_ms=(time.perf_counter() - started) * 1000.0,
        )
    if not api_key:
        return _error_output(
            input_data.question_id,
            error="DIFY_API_KEY не задан в окружении / .env",
            total_latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    context_text = format_context_text(input_data.paragraphs)
    endpoint = f"{api_url.rstrip('/')}/workflows/run"
    payload = {
        "inputs": {
            "question": input_data.question,
            "context_text": context_text,
            "question_id": input_data.question_id,
        },
        "response_mode": "blocking",
        "user": _DIFY_USER,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        # Тот же throttle, что у OpenRouter (общая дневная квота)
        await _await_rate_limit()

        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT_SECONDS) as client:
            response = await client.post(endpoint, json=payload, headers=headers)
            response.raise_for_status()
            body = response.json()

        data = body.get("data")
        if not isinstance(data, dict):
            raise ValueError("в ответе Dify нет data-объекта")

        outputs = data.get("outputs")
        if not isinstance(outputs, dict):
            raise ValueError("в ответе Dify нет data.outputs")

        final_answer = outputs.get("final_answer")
        if not isinstance(final_answer, str):
            raise ValueError("outputs.final_answer должен быть строкой")

        final_supporting_facts = _parse_supporting_facts(
            outputs.get("final_supporting_facts")
        )

        total_tokens_raw = data.get("total_tokens")
        total_tokens: int | None = (
            int(total_tokens_raw) if total_tokens_raw is not None else None
        )

        corrected_raw = outputs.get("corrected", False)
        corrected = bool(corrected_raw) if corrected_raw is not None else False

        total_latency_ms = (time.perf_counter() - started) * 1000.0
        # Один агрегированный «вызов» по usage Dify (сумма по нодам workflow)
        calls: list[LlmCallStats] = [
            LlmCallStats(
                step="generate",
                latency_ms=total_latency_ms,
                total_tokens=total_tokens,
                ok=True,
                error=None,
            )
        ]

        return PipelineOutput(
            question_id=input_data.question_id,
            system="dify",
            success=True,
            corrected=corrected,
            final_answer=final_answer,
            final_supporting_facts=final_supporting_facts,
            verification=None,
            calls=calls,
            total_latency_ms=total_latency_ms,
            total_llm_calls=len(calls),
            error=None,
        )

    except Exception as exc:  # noqa: BLE001 — не роняем раннер бенчмарка
        return _error_output(
            input_data.question_id,
            error=str(exc),
            total_latency_ms=(time.perf_counter() - started) * 1000.0,
        )
