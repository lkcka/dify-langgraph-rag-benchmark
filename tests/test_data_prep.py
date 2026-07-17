"""Тесты подготовки данных HotpotQA (smoke.jsonl → PipelineInput)."""

from __future__ import annotations

import json
from pathlib import Path

from rag_compare.common.schemas import PipelineInput

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_PATH = REPO_ROOT / "data" / "smoke.jsonl"


def test_smoke_jsonl_validates_as_pipeline_input() -> None:
    """Каждая строка smoke.jsonl должна валидироваться как PipelineInput."""
    assert SMOKE_PATH.is_file(), f"Файл не найден: {SMOKE_PATH}"

    lines = SMOKE_PATH.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2, f"Ожидалось 2 строки в smoke.jsonl, получено {len(lines)}"

    for line in lines:
        raw = json.loads(line)
        item = PipelineInput.model_validate(raw)
        assert len(item.paragraphs) == 10
        assert item.paragraphs[0].index == 1
        assert item.paragraphs[-1].index == 10
        assert item.question_id
        assert item.question
        assert item.gold_answer
        assert isinstance(item.gold_supporting_facts, list)
