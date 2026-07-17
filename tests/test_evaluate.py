"""Юнит-тесты F1-метрик офлайн-оценщика."""

from __future__ import annotations

from rag_compare.benchmark.evaluate import answer_em, answer_f1, joint_f1, support_f1
from rag_compare.common.schemas import SupportingFact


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
