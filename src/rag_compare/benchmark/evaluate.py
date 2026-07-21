"""Офлайн-оценщик: results JSONL → метрики LangGraph vs Dify."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from rag_compare.common.schemas import (
    LlmCallStats,
    SupportingFact,
    VerificationResult,
)

SystemName = Literal["langgraph", "dify"]

# Системы, которые должны быть успешны для парного среза
PAIRED_SYSTEMS: frozenset[SystemName] = frozenset({"langgraph", "dify"})

# Куда пишем сводную таблицу (относительно cwd при запуске CLI)
DEFAULT_REPORT_PATH = Path("reports") / "metrics_summary.md"
DEFAULT_PAIRED_REPORT_PATH = Path("reports") / "metrics_paired.md"


class EvaluationRecord(BaseModel):
    """Строка results JSONL: выход пайплайна + gold для quality-метрик."""

    question_id: str
    system: SystemName
    success: bool
    corrected: bool
    final_answer: str
    final_supporting_facts: list[SupportingFact]
    verification: VerificationResult | None = None
    calls: list[LlmCallStats] = []
    total_latency_ms: float
    total_llm_calls: int
    error: str | None = None
    gold_answer: str
    gold_supporting_facts: list[SupportingFact]


@dataclass(frozen=True)
class SystemMetrics:
    """Агрегированные метрики одной системы."""

    system: SystemName
    n: int
    success_rate: float  # 0..100 (%)
    latency_median_ms: float | None
    latency_p95_ms: float | None
    mean_tokens: float | None
    mean_llm_calls: float
    answer_em: float
    answer_f1: float
    support_f1: float
    joint_f1: float


def answer_em(pred: str, gold: str) -> float:
    """Exact Match: 1.0 если строки совпадают после lowercasing, иначе 0.0."""
    return 1.0 if pred.lower() == gold.lower() else 0.0


def answer_f1(pred: str, gold: str) -> float:
    """F1 по пересечению токенов (whitespace) после lowercasing."""
    pred_tokens = pred.lower().split()
    gold_tokens = gold.lower().split()

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def _fact_key(fact: SupportingFact) -> tuple[str, int]:
    """Ключ supporting fact как кортеж (title, sentence_idx)."""
    return (fact.title, fact.sentence_idx)


def support_f1(
    pred: Sequence[SupportingFact],
    gold: Sequence[SupportingFact],
) -> float:
    """F1 по множествам supporting facts (title, sentence_idx)."""
    pred_set = {_fact_key(f) for f in pred}
    gold_set = {_fact_key(f) for f in gold}

    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0

    tp = len(pred_set & gold_set)
    precision = tp / len(pred_set)
    recall = tp / len(gold_set)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def joint_f1(ans_f1: float, sup_f1: float) -> float:
    """Гармоническое среднее Answer F1 и Support F1."""
    if ans_f1 + sup_f1 == 0.0:
        return 0.0
    return 2.0 * ans_f1 * sup_f1 / (ans_f1 + sup_f1)


def sum_tokens(calls: Sequence[LlmCallStats]) -> int:
    """Сумма total_tokens по всем LLM-вызовам (None → 0)."""
    return sum(c.total_tokens or 0 for c in calls)


def _percentile(values: Sequence[float], p: float) -> float:
    """Линейная интерполяция перцентиля p ∈ [0, 100]."""
    if not values:
        raise ValueError("пустой список для перцентиля")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _mean(values: Sequence[float]) -> float:
    """Среднее арифметическое; для пустого списка — 0.0."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def load_results(path: Path) -> list[EvaluationRecord]:
    """Загрузить JSONL результатов (PipelineOutput + gold)."""
    items: list[EvaluationRecord] = []
    text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            items.append(EvaluationRecord.model_validate_json(line))
        except Exception as exc:
            raise ValueError(
                f"Строка {line_no} в {path}: невалидная запись результата: {exc}"
            ) from exc
    return items


def compute_metrics(records: Sequence[EvaluationRecord]) -> SystemMetrics:
    """Посчитать все метрики для набора записей одной системы."""
    if not records:
        raise ValueError("нет записей для агрегации метрик")

    system = records[0].system
    n = len(records)
    successes = [r for r in records if r.success]
    success_rate = 100.0 * len(successes) / n

    latencies = [r.total_latency_ms for r in successes]
    latency_median: float | None
    latency_p95: float | None
    if latencies:
        latency_median = _percentile(latencies, 50.0)
        latency_p95 = _percentile(latencies, 95.0)
    else:
        latency_median = None
        latency_p95 = None

    token_sums = [float(sum_tokens(r.calls)) for r in records]
    llm_calls = [float(r.total_llm_calls) for r in records]

    em_scores: list[float] = []
    ans_f1_scores: list[float] = []
    sup_f1_scores: list[float] = []
    joint_scores: list[float] = []
    for r in records:
        em = answer_em(r.final_answer, r.gold_answer)
        a_f1 = answer_f1(r.final_answer, r.gold_answer)
        s_f1 = support_f1(r.final_supporting_facts, r.gold_supporting_facts)
        em_scores.append(em)
        ans_f1_scores.append(a_f1)
        sup_f1_scores.append(s_f1)
        joint_scores.append(joint_f1(a_f1, s_f1))

    return SystemMetrics(
        system=system,
        n=n,
        success_rate=success_rate,
        latency_median_ms=latency_median,
        latency_p95_ms=latency_p95,
        mean_tokens=_mean(token_sums),
        mean_llm_calls=_mean(llm_calls),
        answer_em=_mean(em_scores),
        answer_f1=_mean(ans_f1_scores),
        support_f1=_mean(sup_f1_scores),
        joint_f1=_mean(joint_scores),
    )


def group_by_system(
    records: Sequence[EvaluationRecord],
) -> dict[SystemName, list[EvaluationRecord]]:
    """Сгруппировать записи по полю system."""
    grouped: dict[SystemName, list[EvaluationRecord]] = defaultdict(list)
    for record in records:
        grouped[record.system].append(record)
    return dict(grouped)


def filter_paired_successful(
    records: Sequence[EvaluationRecord],
) -> list[EvaluationRecord]:
    """Оставить только question_id, где langgraph и dify обе success=true.

    Для каждого такого id возвращаются обе записи (по одной на систему).
    """
    by_question: dict[str, dict[SystemName, EvaluationRecord]] = defaultdict(dict)
    for record in records:
        by_question[record.question_id][record.system] = record

    paired_ids: set[str] = set()
    for question_id, systems in by_question.items():
        if not PAIRED_SYSTEMS.issubset(systems):
            continue
        if all(systems[system].success for system in PAIRED_SYSTEMS):
            paired_ids.add(question_id)

    return [r for r in records if r.question_id in paired_ids]


def _fmt_pct(value: float) -> str:
    """Формат процента (уже 0..100)."""
    return f"{value:.1f}%"


def _fmt_float(value: float | None, digits: int = 2) -> str:
    """Формат числа или em-dash, если None."""
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _fmt_score(value: float) -> str:
    """Формат score 0..1."""
    return f"{value:.3f}"


def format_metrics_markdown(
    metrics: Sequence[SystemMetrics],
    *,
    paired_only: bool = False,
) -> str:
    """Собрать Markdown-таблицу сравнения систем."""
    # Стабильный порядок колонок: langgraph, затем dify, затем прочие
    order = {"langgraph": 0, "dify": 1}
    ordered = sorted(metrics, key=lambda m: order.get(m.system, 99))

    headers = ["Метрика", *[m.system for m in ordered]]
    rows: list[list[str]] = [
        ["N", *[str(m.n) for m in ordered]],
        ["Success Rate", *[_fmt_pct(m.success_rate) for m in ordered]],
        [
            "Latency median (ms)",
            *[_fmt_float(m.latency_median_ms, 1) for m in ordered],
        ],
        ["Latency P95 (ms)", *[_fmt_float(m.latency_p95_ms, 1) for m in ordered]],
        ["Tokens (mean)", *[_fmt_float(m.mean_tokens, 1) for m in ordered]],
        ["LLM calls (mean)", *[_fmt_float(m.mean_llm_calls, 2) for m in ordered]],
        ["Answer EM", *[_fmt_score(m.answer_em) for m in ordered]],
        ["Answer F1", *[_fmt_score(m.answer_f1) for m in ordered]],
        ["Support F1", *[_fmt_score(m.support_f1) for m in ordered]],
        ["Joint F1", *[_fmt_score(m.joint_f1) for m in ordered]],
    ]

    title = "# Сводка метрик: LangGraph vs Dify"
    if paired_only:
        title += " (парный срез)"

    lines = [title, ""]
    if paired_only:
        lines.append(
            "> Только вопросы, где **обе** системы завершились с `success=true` "
            "(честное сравнение без артефактов квоты/ошибок одной стороны)."
        )
        lines.append("")

    lines.extend(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
    )
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def evaluate_results(records: Sequence[EvaluationRecord]) -> list[SystemMetrics]:
    """Сгруппировать по системе и посчитать метрики."""
    grouped = group_by_system(records)
    return [compute_metrics(items) for _, items in sorted(grouped.items())]


def run_evaluation(
    results_path: Path,
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    paired_only: bool = False,
) -> str:
    """Загрузить results, посчитать метрики, сохранить и вернуть Markdown."""
    records = load_results(results_path)
    if not records:
        raise ValueError(f"файл результатов пуст: {results_path}")

    if paired_only:
        records = filter_paired_successful(records)
        if not records:
            raise ValueError(
                "парный срез пуст: нет question_id, где langgraph и dify обе success=true"
            )

    metrics = evaluate_results(records)
    markdown = format_metrics_markdown(metrics, paired_only=paired_only)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(markdown, encoding="utf-8")
    return markdown


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Разобрать аргументы CLI."""
    parser = argparse.ArgumentParser(
        description="Офлайн-оценка results JSONL: сравнение LangGraph и Dify.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Путь к JSONL результатов раннера (PipelineOutput + gold).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Путь к Markdown-отчёту "
            f"(по умолчанию: {DEFAULT_REPORT_PATH} или {DEFAULT_PAIRED_REPORT_PATH} "
            "при --paired-only)."
        ),
    )
    parser.add_argument(
        "--paired-only",
        action="store_true",
        help=(
            "Считать метрики только по question_id, где langgraph и dify "
            "обе завершились с success=true."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Точка входа ``python -m rag_compare.benchmark.evaluate``."""
    args = _parse_args(argv)
    report_path = args.report
    if report_path is None:
        report_path = (
            DEFAULT_PAIRED_REPORT_PATH if args.paired_only else DEFAULT_REPORT_PATH
        )
    markdown = run_evaluation(
        args.results,
        report_path=report_path,
        paired_only=args.paired_only,
    )
    print(markdown)
    print(f"Отчёт сохранён: {report_path}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
