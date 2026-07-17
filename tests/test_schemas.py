"""Юнит-тесты парсинга JSON → Pydantic-схемы (без сетевых вызовов)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from rag_compare.common.schemas import (
    ContextParagraph,
    GeneratedAnswer,
    LlmCallStats,
    PipelineInput,
    PipelineOutput,
    SupportingFact,
    VerificationResult,
)


def _sample_paragraphs() -> list[ContextParagraph]:
    """Ровно 10 параграфов для PipelineInput."""
    return [
        ContextParagraph(
            index=i,
            title=f"Title {i}",
            sentences=[f"Sentence 0 of {i}.", f"Sentence 1 of {i}."],
        )
        for i in range(1, 11)
    ]


def test_supporting_fact_from_json() -> None:
    raw = '{"title": "Ed Wood", "sentence_idx": 0}'
    fact = SupportingFact.model_validate_json(raw)
    assert fact.title == "Ed Wood"
    assert fact.sentence_idx == 0


def test_generated_answer_from_json() -> None:
    payload = {
        "answer": "Scott Derrickson",
        "supporting_facts": [
            {"title": "Ed Wood", "sentence_idx": 0},
            {"title": "Scott Derrickson", "sentence_idx": 2},
        ],
    }
    parsed = GeneratedAnswer.model_validate_json(json.dumps(payload))
    assert parsed.answer == "Scott Derrickson"
    assert len(parsed.supporting_facts) == 2
    assert parsed.supporting_facts[1].sentence_idx == 2
    assert parsed.raw_response is None


def test_generated_answer_with_raw_response() -> None:
    payload = {
        "answer": "yes",
        "supporting_facts": [],
        "raw_response": '{"answer":"yes","supporting_facts":[]}',
    }
    parsed = GeneratedAnswer.model_validate(payload)
    assert parsed.raw_response is not None
    assert "yes" in parsed.raw_response


def test_verification_result_from_json() -> None:
    payload = {
        "is_valid": False,
        "rationale": "Answer claims X, but context only supports Y.",
    }
    parsed = VerificationResult.model_validate_json(json.dumps(payload))
    assert parsed.is_valid is False
    assert "context" in parsed.rationale


def test_pipeline_input_roundtrip() -> None:
    data = PipelineInput(
        question_id="q1",
        question="Who directed the film?",
        paragraphs=_sample_paragraphs(),
        gold_answer="Scott Derrickson",
        gold_supporting_facts=[
            SupportingFact(title="Ed Wood", sentence_idx=0),
        ],
    )
    restored = PipelineInput.model_validate_json(data.model_dump_json())
    assert restored.question_id == "q1"
    assert len(restored.paragraphs) == 10
    assert restored.paragraphs[0].index == 1
    assert restored.gold_supporting_facts[0].title == "Ed Wood"


def test_pipeline_output_from_dict() -> None:
    payload = {
        "question_id": "q1",
        "system": "langgraph",
        "success": True,
        "corrected": False,
        "final_answer": "Scott Derrickson",
        "final_supporting_facts": [{"title": "Ed Wood", "sentence_idx": 0}],
        "verification": {
            "is_valid": True,
            "rationale": "Grounded in context.",
        },
        "calls": [
            {
                "step": "generate",
                "latency_ms": 120.5,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "ok": True,
                "error": None,
            },
            {
                "step": "verify",
                "latency_ms": 80.0,
                "ok": True,
            },
        ],
        "total_latency_ms": 200.5,
        "total_llm_calls": 2,
        "error": None,
    }
    out = PipelineOutput.model_validate(payload)
    assert out.system == "langgraph"
    assert out.verification is not None
    assert out.verification.is_valid is True
    assert out.calls[0].step == "generate"
    assert out.calls[1].prompt_tokens is None


def test_llm_call_stats_step_literal() -> None:
    stats = LlmCallStats(step="correct", latency_ms=10.0, ok=False, error="timeout")
    assert stats.step == "correct"
    assert stats.ok is False


def test_generated_answer_rejects_missing_answer() -> None:
    with pytest.raises(ValidationError):
        GeneratedAnswer.model_validate(
            {"supporting_facts": [{"title": "A", "sentence_idx": 0}]}
        )


def test_verification_rejects_non_bool_is_valid() -> None:
    with pytest.raises(ValidationError):
        VerificationResult.model_validate(
            {"is_valid": ["not", "a", "bool"], "rationale": "x"}
        )


def test_pipeline_output_rejects_unknown_system() -> None:
    with pytest.raises(ValidationError):
        PipelineOutput.model_validate(
            {
                "question_id": "q",
                "system": "other",
                "success": True,
                "corrected": False,
                "final_answer": "a",
                "final_supporting_facts": [],
                "verification": None,
                "calls": [],
                "total_latency_ms": 0.0,
                "total_llm_calls": 0,
            }
        )
