"""Pydantic v2 схемы пайплайна (контракт из docs/DESIGN.md §3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class SupportingFact(BaseModel):
    """Supporting fact в формате HotpotQA: title + 0-based индекс предложения."""

    title: str
    sentence_idx: int  # 0-based внутри параграфа с этим title


class ContextParagraph(BaseModel):
    """Один параграф HotpotQA (= чанк). Без субчанков."""

    index: int  # 1..10, позиция в промпте
    title: str
    sentences: list[str]  # 0-based индексы предложений для supporting facts


class PipelineInput(BaseModel):
    """Нормализованный вход одного вопроса (шаг Prepare)."""

    question_id: str
    question: str
    paragraphs: list[ContextParagraph]  # len == 10
    # gold — только для офлайн-метрик, в LLM-промпты не передаётся
    gold_answer: str
    gold_supporting_facts: list[SupportingFact]


class GeneratedAnswer(BaseModel):
    """Ответ шагов Generate / Correct."""

    answer: str
    supporting_facts: list[SupportingFact]
    raw_response: str | None = None  # полный текст ответа модели (для отладки)


class VerificationResult(BaseModel):
    """Результат шага Verify (анти-галлюцинация)."""

    is_valid: bool
    rationale: str  # кратко: почему valid/invalid
    raw_response: str | None = None


class LlmCallStats(BaseModel):
    """Метрики одного вызова LLM."""

    step: Literal["generate", "verify", "correct"]
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    ok: bool  # HTTP/парсинг без технической ошибки
    error: str | None = None


class PipelineOutput(BaseModel):
    """Финальный выход пайплайна для JSONL и офлайн-оценки."""

    question_id: str
    system: Literal["langgraph", "dify"]
    success: bool  # технический успех пайплайна
    corrected: bool  # был ли шаг Correct
    final_answer: str
    final_supporting_facts: list[SupportingFact]
    verification: VerificationResult | None
    calls: list[LlmCallStats]
    total_latency_ms: float
    total_llm_calls: int  # 2 или 3 при success; иначе сколько успели
    error: str | None = None  # заполняется при success=false


__all__ = [
    "ContextParagraph",
    "PipelineInput",
    "SupportingFact",
    "GeneratedAnswer",
    "VerificationResult",
    "LlmCallStats",
    "PipelineOutput",
]
