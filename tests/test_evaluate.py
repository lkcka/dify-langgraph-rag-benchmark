"""Юнит-тесты F1-метрик офлайн-оценщика."""

from __future__ import annotations

from rag_compare.benchmark.evaluate import (
    EvaluationRecord,
    answer_em,
    answer_f1,
    compute_metrics,
    filter_paired_successful,
    joint_f1,
    support_f1,
)
from rag_compare.common.schemas import SupportingFact


def _record(
    question_id: str,
    system: str,
    *,
    success: bool = True,
) -> EvaluationRecord:
    """Минимальная запись results JSONL для тестов фильтрации."""
    return EvaluationRecord(
        question_id=question_id,
        system=system,  # type: ignore[arg-type]
        success=success,
        corrected=False,
        final_answer="answer",
        final_supporting_facts=[],
        total_latency_ms=100.0,
        total_llm_calls=2,
        gold_answer="gold",
        gold_supporting_facts=[],
    )


def test_answer_em_exact_after_lowercase() -> None:
    """EM = 1 при совпадении без учёта регистра."""
    assert answer_em("Scott Derrickson", "scott derrickson") == 1.0
    assert answer_em("Yes", "no") == 0.0


def test_answer_f1_identical() -> None:
    """Полное совпадение токенов → F1 = 1."""
    assert answer_f1("the quick brown fox", "the quick brown fox") == 1.0


def test_answer_f1_partial_overlap() -> None:
    """Частичное пересечение токенов → 0 < F1 < 1."""
    score = answer_f1("scott derrickson directed", "scott derrickson")
    # pred=3, gold=2, common=2 → P=2/3, R=1 → F1 = 2*(2/3)*1 / (2/3+1) = 0.8
    assert abs(score - 0.8) < 1e-9


def test_answer_f1_no_overlap() -> None:
    """Нет общих токенов → F1 = 0."""
    assert answer_f1("alpha beta", "gamma delta") == 0.0


def test_answer_f1_both_empty() -> None:
    """Оба ответа пустые → F1 = 1 (идеальное совпадение)."""
    assert answer_f1("", "") == 1.0
    assert answer_em("", "") == 1.0


def test_answer_f1_one_empty() -> None:
    """Один ответ пустой → F1 = 0."""
    assert answer_f1("", "something") == 0.0
    assert answer_f1("something", "") == 0.0


def test_support_f1_exact_match() -> None:
    """Одинаковые множества фактов → F1 = 1."""
    facts = [
        SupportingFact(title="A", sentence_idx=0),
        SupportingFact(title="B", sentence_idx=1),
    ]
    assert support_f1(facts, facts) == 1.0


def test_support_f1_partial_match() -> None:
    """Один общий факт из двух → P=0.5, R=0.5 → F1 = 0.5."""
    pred = [
        SupportingFact(title="A", sentence_idx=0),
        SupportingFact(title="X", sentence_idx=9),
    ]
    gold = [
        SupportingFact(title="A", sentence_idx=0),
        SupportingFact(title="B", sentence_idx=1),
    ]
    assert support_f1(pred, gold) == 0.5


def test_support_f1_both_empty() -> None:
    """Оба списка пустые → F1 = 1."""
    assert support_f1([], []) == 1.0


def test_support_f1_one_empty() -> None:
    """Один список пустой, другой нет → F1 = 0."""
    gold = [SupportingFact(title="A", sentence_idx=0)]
    assert support_f1([], gold) == 0.0
    assert support_f1(gold, []) == 0.0


def test_support_f1_duplicate_facts_as_set() -> None:
    """Дубликаты в pred не увеличивают множество."""
    pred = [
        SupportingFact(title="A", sentence_idx=0),
        SupportingFact(title="A", sentence_idx=0),
    ]
    gold = [SupportingFact(title="A", sentence_idx=0)]
    assert support_f1(pred, gold) == 1.0


def test_joint_f1_harmonic_mean() -> None:
    """Joint F1 — гармоническое среднее Answer F1 и Support F1."""
    assert abs(joint_f1(1.0, 1.0) - 1.0) < 1e-9
    assert abs(joint_f1(0.8, 0.5) - (2 * 0.8 * 0.5 / 1.3)) < 1e-9
    assert joint_f1(0.0, 0.0) == 0.0
    assert joint_f1(1.0, 0.0) == 0.0


def test_filter_paired_successful_keeps_both_systems() -> None:
    """Парный срез оставляет id, где обе системы success=true."""
    records = [
        _record("q1", "langgraph", success=True),
        _record("q1", "dify", success=True),
        _record("q2", "langgraph", success=False),
        _record("q2", "dify", success=True),
        _record("q3", "langgraph", success=True),
        _record("q3", "dify", success=False),
    ]
    paired = filter_paired_successful(records)
    assert {r.question_id for r in paired} == {"q1"}
    assert len(paired) == 2
    assert {r.system for r in paired} == {"langgraph", "dify"}


def test_filter_paired_successful_requires_both_systems() -> None:
    """Вопрос без записи одной из систем не попадает в парный срез."""
    records = [
        _record("q1", "langgraph", success=True),
        _record("q2", "langgraph", success=True),
        _record("q2", "dify", success=True),
    ]
    paired = filter_paired_successful(records)
    assert {r.question_id for r in paired} == {"q2"}


def test_filter_paired_successful_empty_when_no_pairs() -> None:
    """Если нет парных успехов — пустой список."""
    records = [
        _record("q1", "langgraph", success=False),
        _record("q1", "dify", success=True),
    ]
    assert filter_paired_successful(records) == []


def test_compute_metrics_paired_slice_success_rate_is_100() -> None:
    """На парном срезе success rate всегда 100% по построению."""
    records = filter_paired_successful(
        [
            _record("q1", "langgraph", success=True),
            _record("q1", "dify", success=True),
        ]
    )
    lg = compute_metrics([r for r in records if r.system == "langgraph"])
    dify = compute_metrics([r for r in records if r.system == "dify"])
    assert lg.n == 1
    assert dify.n == 1
    assert lg.success_rate == 100.0
    assert dify.success_rate == 100.0
