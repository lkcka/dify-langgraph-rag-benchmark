"""Мок-тесты LangGraph: маршрутизация valid / invalid без сети."""

from __future__ import annotations

import asyncio
from typing import Any, TypeVar

import pytest
from pydantic import BaseModel

from rag_compare.common.llm_client import OpenRouterClient
from rag_compare.common.schemas import (
    ContextParagraph,
    LlmCallStats,
    PipelineInput,
    SupportingFact,
    VerificationResult,
)
from rag_compare.langgraph_app.graph import run_langgraph

T = TypeVar("T", bound=BaseModel)


def _sample_input() -> PipelineInput:
    """Минимальный валидный PipelineInput (10 параграфов)."""
    return PipelineInput(
        question_id="q-test-1",
        question="Who directed the film?",
        paragraphs=[
            ContextParagraph(
                index=i,
                title=f"Title {i}",
                sentences=[f"Sentence 0 of {i}.", f"Sentence 1 of {i}."],
            )
            for i in range(1, 11)
        ],
        gold_answer="Scott Derrickson",
        gold_supporting_facts=[SupportingFact(title="Title 1", sentence_idx=0)],
    )


def _patch_llm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_valid: bool,
) -> list[str]:
    """Подменить OpenRouterClient: без API-ключа, dummy JSON по шагам.

    Возвращает список вызванных step-имён для проверки маршрута.
    """
    steps_seen: list[str] = []

    def fake_init(self: OpenRouterClient, **_kwargs: Any) -> None:
        self.model = "mock-model"
        self.temperature = 0.0

    async def fake_complete(
        self: OpenRouterClient,
        *,
        step: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, LlmCallStats]:
        del self, system_prompt, user_prompt  # не используем в моке
        steps_seen.append(step)

        if step == "generate":
            payload: dict[str, Any] = {
                "answer": "Scott Derrickson",
                "supporting_facts": [{"title": "Title 1", "sentence_idx": 0}],
                "raw_response": '{"answer":"Scott Derrickson"}',
            }
            parsed = response_model.model_validate(payload)
        elif step == "verify":
            payload = {
                "is_valid": is_valid,
                "rationale": "Grounded." if is_valid else "Not grounded in context.",
                "raw_response": f'{{"is_valid":{str(is_valid).lower()}}}',
            }
            parsed = response_model.model_validate(payload)
        elif step == "correct":
            payload = {
                "answer": "Corrected Answer",
                "supporting_facts": [{"title": "Title 2", "sentence_idx": 1}],
                "raw_response": '{"answer":"Corrected Answer"}',
            }
            parsed = response_model.model_validate(payload)
        else:
            raise AssertionError(f"Неожиданный step: {step}")

        stats = LlmCallStats(step=step, latency_ms=1.0, ok=True, error=None)  # type: ignore[arg-type]
        return parsed, stats  # type: ignore[return-value]

    monkeypatch.setattr(OpenRouterClient, "__init__", fake_init)
    monkeypatch.setattr(OpenRouterClient, "complete", fake_complete)
    return steps_seen


def test_langgraph_valid_path_skips_correct(monkeypatch: pytest.MonkeyPatch) -> None:
    """is_valid=True → только generate + verify, без correct."""
    steps_seen = _patch_llm(monkeypatch, is_valid=True)
    out = asyncio.run(run_langgraph(_sample_input()))

    assert out.success is True
    assert out.system == "langgraph"
    assert out.corrected is False
    assert out.final_answer == "Scott Derrickson"
    assert out.verification is not None
    assert out.verification.is_valid is True
    assert out.total_llm_calls == 2
    assert [c.step for c in out.calls] == ["generate", "verify"]
    assert steps_seen == ["generate", "verify"]
    assert out.total_latency_ms >= 0.0
    assert out.error is None


def test_langgraph_invalid_path_runs_correct(monkeypatch: pytest.MonkeyPatch) -> None:
    """is_valid=False → generate + verify + correct."""
    steps_seen = _patch_llm(monkeypatch, is_valid=False)
    out = asyncio.run(run_langgraph(_sample_input()))

    assert out.success is True
    assert out.corrected is True
    assert out.final_answer == "Corrected Answer"
    assert out.final_supporting_facts[0].title == "Title 2"
    assert out.verification is not None
    assert out.verification.is_valid is False
    assert out.total_llm_calls == 3
    assert [c.step for c in out.calls] == ["generate", "verify", "correct"]
    assert steps_seen == ["generate", "verify", "correct"]
    assert all(isinstance(c, LlmCallStats) for c in out.calls)
    assert isinstance(out.verification, VerificationResult)
