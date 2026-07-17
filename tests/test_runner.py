"""Тесты раннера бенчмарка с моками LangGraph / Dify (без сети)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from rag_compare.benchmark.runner import run_benchmark, run_one_system
from rag_compare.common.schemas import (
    ContextParagraph,
    PipelineInput,
    PipelineOutput,
    SupportingFact,
)


def _sample_input(question_id: str = "q-1") -> PipelineInput:
    """Минимальный валидный PipelineInput (10 параграфов)."""
    return PipelineInput(
        question_id=question_id,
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


def _ok_output(question_id: str, system: str) -> PipelineOutput:
    """Успешный PipelineOutput для мока."""
    return PipelineOutput(
        question_id=question_id,
        system=system,  # type: ignore[arg-type]
        success=True,
        corrected=False,
        final_answer="Scott Derrickson",
        final_supporting_facts=[SupportingFact(title="Title 1", sentence_idx=0)],
        verification=None,
        calls=[],
        total_latency_ms=10.0,
        total_llm_calls=2,
        error=None,
    )


def _write_dataset(path: Path, items: list[PipelineInput]) -> None:
    """Записать список PipelineInput в JSONL."""
    path.write_text(
        "\n".join(item.model_dump_json() for item in items) + "\n",
        encoding="utf-8",
    )


def test_run_benchmark_both_systems_appends_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """both: вызывает оба мока, пишет 2 строки JSONL, sleep между вопросами."""
    dataset = tmp_path / "smoke.jsonl"
    output = tmp_path / "results.jsonl"
    items = [_sample_input("q-1"), _sample_input("q-2")]
    _write_dataset(dataset, items)

    langgraph_mock = AsyncMock(
        side_effect=lambda inp: _ok_output(inp.question_id, "langgraph"),
    )
    dify_mock = AsyncMock(
        side_effect=lambda inp: _ok_output(inp.question_id, "dify"),
    )
    sleep_mock = AsyncMock()
    monkeypatch.setattr("rag_compare.benchmark.runner.asyncio.sleep", sleep_mock)

    results = asyncio.run(
        run_benchmark(
            dataset_path=dataset,
            system_choice="both",
            output_path=output,
            langgraph_runner=langgraph_mock,
            dify_runner=dify_mock,
        )
    )

    assert len(results) == 4
    assert langgraph_mock.await_count == 2
    assert dify_mock.await_count == 2
    # Одна пауза между q-1 и q-2 (не между системами одного вопроса)
    assert sleep_mock.await_count == 1
    sleep_mock.assert_awaited_with(4.0)

    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    parsed: list[dict[str, Any]] = [json.loads(line) for line in lines]
    assert [row["system"] for row in parsed] == [
        "langgraph",
        "dify",
        "langgraph",
        "dify",
    ]
    assert all(row["success"] is True for row in parsed)
    assert all(row["gold_answer"] == "Scott Derrickson" for row in parsed)
    assert all(len(row["gold_supporting_facts"]) == 1 for row in parsed)


def test_run_one_system_catches_crash() -> None:
    """Падение системы → PipelineOutput(success=False), без проброса исключения."""

    async def boom(_inp: PipelineInput) -> PipelineOutput:
        raise RuntimeError("simulated crash")

    out = asyncio.run(
        run_one_system(_sample_input("q-crash"), "langgraph", runner=boom)
    )
    assert out.success is False
    assert out.system == "langgraph"
    assert out.question_id == "q-crash"
    assert out.error is not None
    assert "simulated crash" in out.error


def test_run_benchmark_continues_after_system_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """После краша одной системы раннер пишет error-строку и идёт дальше."""
    dataset = tmp_path / "one.jsonl"
    output = tmp_path / "out.jsonl"
    _write_dataset(dataset, [_sample_input("q-1"), _sample_input("q-2")])

    async def crash_then_ok(inp: PipelineInput) -> PipelineOutput:
        if inp.question_id == "q-1":
            raise RuntimeError("boom")
        return _ok_output(inp.question_id, "langgraph")

    monkeypatch.setattr(
        "rag_compare.benchmark.runner.asyncio.sleep",
        AsyncMock(),
    )

    results = asyncio.run(
        run_benchmark(
            dataset_path=dataset,
            system_choice="langgraph",
            output_path=output,
            langgraph_runner=crash_then_ok,
        )
    )

    assert len(results) == 2
    assert results[0].success is False
    assert results[0].error is not None and "boom" in results[0].error
    assert results[1].success is True

    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
