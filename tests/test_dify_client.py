"""Мок-тесты Dify Workflow-клиента (без сети)."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from rag_compare.common.llm_client import reset_rate_limiter_for_tests
from rag_compare.common.schemas import ContextParagraph, PipelineInput, SupportingFact
from rag_compare.dify_app.client import format_context_text, run_dify_workflow


def _sample_input() -> PipelineInput:
    """Минимальный валидный PipelineInput (10 параграфов)."""
    return PipelineInput(
        question_id="q-dify-1",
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


def _dify_success_body(*, facts_as_string: bool = False) -> dict[str, Any]:
    """Типичный успешный JSON ответа Dify Workflow API."""
    facts = [{"title": "Title 1", "sentence_idx": 0}]
    return {
        "workflow_run_id": "run-1",
        "task_id": "task-1",
        "data": {
            "id": "run-1",
            "workflow_id": "wf-1",
            "status": "succeeded",
            "outputs": {
                "final_answer": "Scott Derrickson",
                "final_supporting_facts": (
                    json.dumps(facts) if facts_as_string else facts
                ),
                "corrected": False,
            },
            "error": None,
            "elapsed_time": 1.2,
            "total_tokens": 1234,
            "total_steps": 3,
        },
    }


def test_format_context_text_matches_design() -> None:
    paragraphs = [
        ContextParagraph(index=1, title="Ed Wood", sentences=["a.", "b."]),
        ContextParagraph(index=2, title="Other", sentences=["c."]),
    ]
    text = format_context_text(paragraphs)
    assert text == "[1] Title: Ed Wood\na.\nb.\n\n[2] Title: Other\nc."


def test_run_dify_workflow_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Успешный blocking-ответ Dify → PipelineOutput(success=True)."""
    monkeypatch.setenv("DIFY_API_URL", "http://localhost/v1")
    monkeypatch.setenv("DIFY_API_KEY", "test-key")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(return_value=_dify_success_body())

    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "rag_compare.dify_app.client.httpx.AsyncClient",
        MagicMock(return_value=mock_client),
    )
    monkeypatch.setattr(
        "rag_compare.dify_app.client._await_rate_limit",
        AsyncMock(),
    )

    async def _run() -> None:
        await reset_rate_limiter_for_tests()
        result = await run_dify_workflow(_sample_input())

        assert result.success is True
        assert result.system == "dify"
        assert result.question_id == "q-dify-1"
        assert result.final_answer == "Scott Derrickson"
        assert len(result.final_supporting_facts) == 1
        assert result.final_supporting_facts[0].title == "Title 1"
        assert result.error is None
        assert result.calls[0].total_tokens == 1234

        mock_client.post.assert_awaited_once()
        call_kwargs = mock_client.post.await_args
        assert call_kwargs.args[0] == "http://localhost/v1/workflows/run"
        body = call_kwargs.kwargs["json"]
        assert body["response_mode"] == "blocking"
        assert body["inputs"]["question"] == "Who directed the film?"
        assert body["inputs"]["question_id"] == "q-dify-1"
        assert "[1] Title: Title 1" in body["inputs"]["context_text"]
        assert call_kwargs.kwargs["headers"]["Authorization"] == "Bearer test-key"

    asyncio.run(_run())


def test_run_dify_workflow_facts_as_json_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dify иногда отдаёт final_supporting_facts строкой — парсим через json.loads."""
    monkeypatch.setenv("DIFY_API_URL", "http://localhost/v1")
    monkeypatch.setenv("DIFY_API_KEY", "test-key")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json = MagicMock(
        return_value=_dify_success_body(facts_as_string=True)
    )

    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "rag_compare.dify_app.client.httpx.AsyncClient",
        MagicMock(return_value=mock_client),
    )
    monkeypatch.setattr(
        "rag_compare.dify_app.client._await_rate_limit",
        AsyncMock(),
    )

    async def _run() -> None:
        await reset_rate_limiter_for_tests()
        result = await run_dify_workflow(_sample_input())
        assert result.success is True
        assert result.final_supporting_facts[0].sentence_idx == 0

    asyncio.run(_run())


def test_run_dify_workflow_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP-ошибка → success=False, без исключения наружу."""
    monkeypatch.setenv("DIFY_API_URL", "http://localhost/v1")
    monkeypatch.setenv("DIFY_API_KEY", "test-key")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock(
        side_effect=httpx.HTTPStatusError(
            "server error",
            request=MagicMock(),
            response=MagicMock(status_code=500),
        )
    )

    mock_client = MagicMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "rag_compare.dify_app.client.httpx.AsyncClient",
        MagicMock(return_value=mock_client),
    )
    monkeypatch.setattr(
        "rag_compare.dify_app.client._await_rate_limit",
        AsyncMock(),
    )

    async def _run() -> None:
        await reset_rate_limiter_for_tests()
        result = await run_dify_workflow(_sample_input())
        assert result.success is False
        assert result.system == "dify"
        assert result.error is not None
        assert result.final_answer == ""

    asyncio.run(_run())
