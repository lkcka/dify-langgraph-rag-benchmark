# PROGRESS: журнал итераций проекта

Краткий лог работ над бенчмарком Dify vs LangGraph. Подробный дизайн — [`DESIGN.md`](DESIGN.md), результаты прогонов — [`../reports/`](../reports/), анализ — [`../README.md`](../README.md).

---

## 2026-07-21 — Парный режим оценки (`--paired-only`)

**Отчёт:**

> В модуль офлайн-оценки добавлен парный режим `--paired-only`: метрики считаются только по вопросам, где LangGraph и Dify обе завершились с `success=true`. Это устраняет искажение сравнения из‑за ошибок квоты OpenRouter (429) на стороне LangGraph в final-прогоне и даёт честный парный срез для выводов по качеству и latency.

### Детали

- `filter_paired_successful()` в `src/rag_compare/benchmark/evaluate.py`.
- Флаг CLI `--paired-only`; отчёт по умолчанию → `reports/metrics_paired.md`.
- Пояснение в заголовке Markdown-отчёта.
- 4 юнит-теста в `tests/test_evaluate.py`.
- Сгенерирован `reports/metrics_paired.md` (парный срез N=13).

```powershell
python -m rag_compare.benchmark.evaluate `
  --results reports/final_results.jsonl `
  --paired-only `
  --report reports/metrics_paired.md
```

---

## 2026-07-17 — Бенчмарк Dify vs LangGraph

**Отчёт:**

> Реализован полный бенчмарк Dify vs LangGraph на HotpotQA distractor: единый пайплайн Generate → Verify → Correct, без векторного шума для честного сравнения оркестраторов. Добавлены CLI-раннер с rate-limit, офлайн-evaluate (EM / F1 / Support / Joint), проведены юнит-тесты; в `reports/` — живые smoke/dev/final прогоны и сводная таблица метрик.

### Детали

- LangGraph-граф и клиент Dify Workflow API (без Knowledge Base); общие промпты и `llm_client` с throttle/retry.
- `python -m rag_compare.benchmark.runner` — прогон выборок; `python -m rag_compare.benchmark.evaluate` — сводка в `reports/metrics_summary.md`.
- Артефакты: `reports/smoke_results.jsonl`, `reports/dev_results.jsonl`, `reports/final_results.jsonl`.

---

## 2026-07-16 — Инициализация проекта

**Отчёт:**

> Настроены схемы данных (PipelineInput) и подготовлен датасет HotpotQA (distractor) с разбивкой на тестовые выборки (smoke, dev, benchmark) для бенчмарка Dify и LangGraph.

### Детали

- Pydantic-схемы в `src/rag_compare/common/schemas.py` (контракт §3 в DESIGN.md).
- Скрипт `src/rag_compare/data/prepare_hotpotqa.py`: validation distractor, shuffle seed=42.
- Выборки: `data/smoke.jsonl` (2), `data/dev.jsonl` (5), `data/benchmark.jsonl` (30), непересекающиеся id.
