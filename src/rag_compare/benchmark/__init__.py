"""Раннер бенчмарка и офлайн-оценка: прогон датасета через LangGraph и/или Dify."""

from rag_compare.benchmark.evaluate import main as evaluate_main
from rag_compare.benchmark.runner import main, run_benchmark

__all__ = ["main", "run_benchmark", "evaluate_main"]
