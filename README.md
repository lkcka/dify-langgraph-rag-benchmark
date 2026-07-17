# Dify vs LangGraph: бенчмарк RAG QA на HotpotQA (distractor)

Студенческий research-проект: сравнение **low-code оркестратора** ([Dify](https://dify.ai/) Workflow) и **кодового** ([LangGraph](https://langchain-ai.github.io/langgraph/)) на одной и той же задаче multi-hop QA.

Цель — не «кто умнее модель», а **насколько сопоставимы два способа собрать один пайплайн** при фиксированной модели, промптах и контексте.

Подробный дизайн: [`docs/DESIGN.md`](docs/DESIGN.md). Сырые прогоны и сводка: [`reports/`](reports/).

---

## О проекте

Датасет — **HotpotQA distractor**: у каждого вопроса уже есть ровно **10 параграфов** (2 supporting + 8 distractors). Обе системы получают один и тот же вход и должны:

1. дать короткий ответ;
2. указать supporting facts в формате HotpotQA `(title, sentence_idx)`.

Сравниваем:

| | Dify | LangGraph |
|---|------|-----------|
| Стиль | визуальный Workflow (self-hosted) | граф на Python |
| Вызов | Workflow API | прямой OpenRouter SDK |
| Промпты / модель | общие | общие |

**Не сравниваем** векторные БЗ, embeddings и Knowledge Base — они намеренно вынесены за скоуп.

---

## Архитектура

Одинаковая семантика в обеих реализациях:

```text
Prepare → Generate → Verify ──valid──► Emit
                        │
                     invalid
                        ▼
                     Correct → Emit
```

| Шаг | LLM? | Что делает |
|-----|------|------------|
| **Prepare** | нет | Нормализация вопроса + 10 параграфов в стабильный `context_text` |
| **Generate** | 1× | JSON: `answer` + `supporting_facts` |
| **Verify** | 1× | Антигаллюцинация: `is_valid` + краткий `rationale` |
| **Correct** | 0–1× | Одна попытка исправления, если Verify вернул invalid |
| **Emit** | нет | Финальный `PipelineOutput` в JSONL |

### Почему без векторного поиска

В distractor-сплите retrieval уже «зашит» в данные. Если добавить embeddings / top-k / разные KB, в сравнение утечёт шум chunking и индексации. Поэтому **все 10 параграфов передаются в LLM целиком** — и в LangGraph, и в Dify (без Knowledge Base). Так изолируется эффект **оркестратора**.

---

## Методология

| Параметр | Значение |
|----------|----------|
| Модель | `google/gemma-4-26b-a4b-it:free` (OpenRouter) |
| Промпты | Общий модуль `src/rag_compare/common/prompts.py` |
| Контекст | Одинаковая сериализация 10 параграфов |
| Rate limit | Глобальный throttle ~3.5 с между LLM-вызовами + retry на 429 |
| Выборка final | 30 вопросов (`data/benchmark.jsonl`), seed зафиксирован при подготовке |
| Системы | обе на каждом вопросе → до 60 строк в results JSONL |
| Метрики | Success Rate, latency median/P95, tokens, LLM calls, Answer EM/F1, Support F1, Joint F1 |

Quality-метрики считаются **офлайн** по сохранённым ответам и gold; неверный ответ ≠ технический failure.

### Ограничение эксперимента (важно)

Final-прогон выполнялся в один день после smoke/dev. Бесплатная квота OpenRouter (~50 req/day) для **LangGraph** исчерпалась mid-run: **16/30** прогонов упали с `429`, ещё 1 — с ошибкой парсинга. **Dify** при этом завершил все 30 вызовов Workflow с HTTP 200.

Поэтому:

- таблица на полном N=30 **смешивает** качество оркестратора с артефактом квоты;
- для выводов по качеству опираемся на **честный парный срез**: вопросы, где **обе** системы `success=true` (**N = 13**).

---

## Результаты

Источник полного прогона: [`reports/final_results.jsonl`](reports/final_results.jsonl), сводка evaluate: [`reports/metrics_summary.md`](reports/metrics_summary.md).

### Полная выборка (N = 30 на систему)

> ⚠️ Success Rate и quality у LangGraph здесь **занижены** пустыми ответами после 429. Таблицу оставляем как артефакт прогона.

| Метрика | langgraph | dify |
| --- | --- | --- |
| N | 30 | 30 |
| Success Rate | 43.3% | 100.0% |
| Latency median (ms) | 14778.4 | 21280.2 |
| Latency P95 (ms) | 35627.3 | 35942.6 |
| Tokens (mean) | 1687.4 | 4283.4 |
| LLM calls (mean) | 1.47 | 1.00 |
| Answer EM | 0.200 | 0.200 |
| Answer F1 | 0.319 | 0.426 |
| Support F1 | 0.229 | 0.739 |
| Joint F1 | 0.201 | 0.437 |

Примечание по **LLM calls у Dify (= 1.00)**: клиент записывает один агрегированный usage Workflow, а не число LLM-нод (Generate/Verify/Correct). Сравнивать `1.47` vs `1.00` как «число шагов пайплайна» нельзя.

### Честный срез: обе системы успешны (N = 13)

Одинаковые `question_id`, технический успех у LangGraph и Dify. Это основная таблица для сравнения качества и latency/tokens.

| Метрика | LangGraph | Dify | Комментарий |
| --- | ---: | ---: | --- |
| N | 13 | 13 | Парный срез |
| Success Rate | 100% | 100% | По построению среза |
| Latency median (ms) | **14 778** | 24 525 | Dify медленнее (~+66%) |
| Latency P95 (ms) | **35 627** | 40 710 | Хвост тоже выше у Dify |
| Tokens (mean) | **3 788** | 4 412 | Dify расходнее (~+16%) |
| LLM calls (mean) | 2.00 | 1.00* | *учёт usage, см. выше; у LG — ровно Generate+Verify |
| Answer EM | **0.385** | 0.308 | Точное совпадение с gold |
| Answer F1 | **0.659** | 0.523 | Перекрытие токенов ответа |
| Support F1 | 0.497 | **0.733** | Множества supporting facts |
| Joint F1 | 0.420 | **0.521** | Гармоническое среднее Answer∩Support |

---

## Анализ

### Что видно на честном срезе (N = 13)

1. **LangGraph выигрывает по ответам.** Выше Exact Match (0.385 vs 0.308) и Answer F1 (0.659 vs 0.523) — при тех же промптах и модели кодовый путь чаще даёт формулировку ближе к gold.

2. **Dify выигрывает по supporting facts.** Support F1 0.733 vs 0.497 тянет вверх Joint F1 (0.521 vs 0.420). Low-code workflow в этом прогоне лучше попадал в эталонные `(title, sentence_idx)`.

3. **Dify проигрывает по оверхеду.** На парном срезе медианная latency выше примерно на **66%** (24.5 с vs 14.8 с), средний расход токенов — примерно на **16%** (4412 vs 3788). Это согласуется с ожиданием: self-hosted Workflow добавляет слой HTTP/оркестрации поверх тех же LLM-вызовов.

4. **Ветка Correct почти не проявилась.** На успешных LG-прогонах `corrected=false`, среднее число вызовов = 2 (Generate + Verify). Сравнение в основном идёт по пути «verify OK».

### Что видно на полной таблице (N = 30)

- **Success Rate 43% vs 100%** — не вывод «Dify надёжнее как оркестратор», а следствие **дневной/минутной квоты OpenRouter** на прямых вызовах LangGraph (плюс retry-шторм на 429). Dify ходил в тот же провайдер через свой runtime и в этом прогоне уложился в лимиты.
- Заниженные Tokens/LLM calls у LangGraph на N=30 — артефакт failed-строк с нулевым/частичным usage, а не «экономичность».

### Итог для research-вывода

При **честных** условиях (парный success, одна модель, одни промпты, полный контекст без retrieval):

- **LangGraph** — быстрее, экономнее по токенам, чуть точнее по тексту ответа;
- **Dify** — удобнее как low-code, лучше Support/Joint F1 в этом прогоне, но дороже по latency и tokens;
- **квота free-tier** — реальный фактор эксперимента: финальный N=30×2 в один день по DESIGN не помещается (~50 req/day), прогон нужно дробить по дням или догонять failed отдельно.

Для курсовой/отчёта рекомендуется цитировать **таблицу N=13** как основную, а N=30 — как полный лог с оговоркой про 429.

---

## Быстрый запуск (Windows PowerShell)

### 1. Клонирование и окружение

```powershell
cd C:\Users\dmitry\dify-langgraph-rag-benchmark

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -U pip
python -m pip install -e ".[dev]"
```

### 2. Конфигурация `.env`

Скопируйте пример и заполните ключи:

```powershell
Copy-Item .env.example .env
notepad .env
```

Минимум:

```env
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=google/gemma-4-26b-a4b-it:free

DIFY_API_URL=http://localhost/v1
DIFY_API_KEY=app-...
```

Нужны: аккаунт [OpenRouter](https://openrouter.ai/), self-hosted Dify с **опубликованным** Workflow (входы: `question`, `context_text`, опционально `question_id`; выходы: `final_answer`, `final_supporting_facts`).

### 3. Проверка без сети

```powershell
python -m pytest -q
```

### 4. Прогон бенчмарка

Запускайте из **корня** репозитория (не из `src/`), модуль — `rag_compare...` (не `src.rag_compare...`).

```powershell
# Smoke (2 вопроса) — проверка связности
python -m rag_compare.benchmark.runner `
  --dataset data/smoke.jsonl `
  --system both `
  --output reports/smoke_results.jsonl

# Dev (5 вопросов)
python -m rag_compare.benchmark.runner `
  --dataset data/dev.jsonl `
  --system both `
  --output reports/dev_results.jsonl

# Final (30 вопросов) — жрёт квоту; лучше по дням / по одной системе
python -m rag_compare.benchmark.runner `
  --dataset data/benchmark.jsonl `
  --system both `
  --output reports/final_results.jsonl
```

Между вопросами раннер делает паузу (~4 с). Живые вызовы OpenRouter — только осознанно.

### 5. Офлайн-оценка

```powershell
python -m rag_compare.benchmark.evaluate `
  --results reports/final_results.jsonl
```

Таблица печатается в консоль и сохраняется в `reports/metrics_summary.md`.

---

## Структура репозитория

```text
src/rag_compare/
  common/          # схемы, промпты, OpenRouter-клиент
  langgraph_app/   # граф Generate → Verify → Correct
  dify_app/        # клиент Workflow API
  benchmark/       # runner + evaluate
  data/            # подготовка HotpotQA → JSONL
data/              # smoke / dev / benchmark JSONL
reports/           # results JSONL + metrics_summary.md
docs/DESIGN.md     # полный дизайн эксперимента
tests/             # pytest без сети
```

---

## Лицензия и статус

Учебный research-проект. Результаты зависят от квоты free-модели OpenRouter и версии self-hosted Dify; при воспроизведении фиксируйте `OPENROUTER_MODEL` и дату прогона.
