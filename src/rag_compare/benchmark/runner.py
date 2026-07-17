"""CLI-раннер бенчмарка: датасет JSONL → LangGraph / Dify → results JSONL."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Literal

from tqdm import tqdm

from rag_compare.common.schemas import PipelineInput, PipelineOutput
from rag_compare.dify_app.client import run_dify_workflow
from rag_compare.langgraph_app.graph import run_langgraph

logger = logging.getLogger(__name__)

# Пауза между вопросами: жёсткий лимит free-tier OpenRouter (~20 req/min, ~50/day)
QUESTION_DELAY_SECONDS = 4.0

SystemName = Literal["langgraph", "dify"]
SystemChoice = Literal["langgraph", "dify", "both"]

# Сигнатура async-раннера одной системы
SystemRunner = Callable[[PipelineInput], Awaitable[PipelineOutput]]


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы CLI."""
    parser = argparse.ArgumentParser(
        description="Прогон HotpotQA-выборки через LangGraph и/или Dify Workflow.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Путь к JSONL с объектами PipelineInput (по строке на вопрос).",
    )
    parser.add_argument(
        "--system",
        choices=("langgraph", "dify", "both"),
        required=True,
        help="Какую систему (или обе) прогонять на каждом вопросе.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Путь к выходному JSONL (PipelineOutput, append по строке).",
    )
    return parser.parse_args(argv)


def load_dataset(path: Path) -> list[PipelineInput]:
    """Загрузить JSONL и провалидировать каждую строку как PipelineInput."""
    items: list[PipelineInput] = []
    text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            items.append(PipelineInput.model_validate_json(line))
        except Exception as exc:
            raise ValueError(
                f"Строка {line_no} в {path}: невалидный PipelineInput: {exc}"
            ) from exc
    return items


def _systems_for_choice(choice: SystemChoice) -> list[SystemName]:
    """Развернуть --system в упорядоченный список имён систем."""
    if choice == "both":
        return ["langgraph", "dify"]
    return [choice]


def _runner_for(system: SystemName) -> SystemRunner:
    """Вернуть async-функцию для выбранной системы."""
    if system == "langgraph":
        return run_langgraph
    return run_dify_workflow


def _failed_output(
    question_id: str,
    system: SystemName,
    error: str,
) -> PipelineOutput:
    """Собрать PipelineOutput(success=False) при падении системы на уровне раннера."""
    return PipelineOutput(
        question_id=question_id,
        system=system,
        success=False,
        corrected=False,
        final_answer="",
        final_supporting_facts=[],
        verification=None,
        calls=[],
        total_latency_ms=0.0,
        total_llm_calls=0,
        error=error,
    )


def append_output(
    path: Path,
    output: PipelineOutput,
    item: PipelineInput,
) -> None:
    """Дописать одну строку JSON: PipelineOutput + gold для офлайн-оценки."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(output.model_dump_json())
    record["gold_answer"] = item.gold_answer
    record["gold_supporting_facts"] = [
        sf.model_dump() for sf in item.gold_supporting_facts
    ]
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


async def run_one_system(
    item: PipelineInput,
    system: SystemName,
    *,
    runner: SystemRunner | None = None,
) -> PipelineOutput:
    """Вызвать одну систему; при любом исключении — success=False и продолжаем."""
    call = runner if runner is not None else _runner_for(system)
    try:
        return await call(item)
    except Exception as exc:  # noqa: BLE001 — раннер не должен падать целиком
        logger.exception(
            "Система %s упала на question_id=%s: %s",
            system,
            item.question_id,
            exc,
        )
        return _failed_output(item.question_id, system, str(exc))


async def run_benchmark(
    dataset_path: Path,
    system_choice: SystemChoice,
    output_path: Path,
    *,
    question_delay_seconds: float = QUESTION_DELAY_SECONDS,
    langgraph_runner: SystemRunner | None = None,
    dify_runner: SystemRunner | None = None,
) -> list[PipelineOutput]:
    """Прогнать датасет последовательно, писать JSONL сразу после каждого результата.

    Между вопросами — пауза ``question_delay_seconds`` (по умолчанию 4 с).
    ``langgraph_runner`` / ``dify_runner`` — для тестов (подмена без сети).
    """
    items = load_dataset(dataset_path)
    systems = _systems_for_choice(system_choice)
    results: list[PipelineOutput] = []

    # Плоский список (вопрос, система) для tqdm
    work: list[tuple[PipelineInput, SystemName]] = [
        (item, system) for item in items for system in systems
    ]

    progress = tqdm(work, desc="benchmark", unit="run")
    prev_question_id: str | None = None

    for item, system in progress:
        progress.set_postfix(qid=item.question_id, system=system)

        # Пауза между разными вопросами (не между системами одного вопроса)
        if prev_question_id is not None and item.question_id != prev_question_id:
            await asyncio.sleep(question_delay_seconds)

        runner: SystemRunner | None
        if system == "langgraph":
            runner = langgraph_runner
        else:
            runner = dify_runner

        output = await run_one_system(item, system, runner=runner)
        append_output(output_path, output, item)
        results.append(output)
        prev_question_id = item.question_id

    progress.close()
    return results


async def _async_main(argv: Sequence[str] | None = None) -> int:
    """Точка входа async CLI."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    await run_benchmark(
        dataset_path=args.dataset,
        system_choice=args.system,
        output_path=args.output,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    """Синхронная обёртка для ``python -m rag_compare.benchmark.runner``."""
    raise SystemExit(asyncio.run(_async_main(argv)))


if __name__ == "__main__":
    main(sys.argv[1:])
