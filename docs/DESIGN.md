# DESIGN: сравнение Dify vs LangGraph на HotpotQA (distractor)

Документ фиксирует архитектуру бенчмарка, контракты данных между шагами пайплайна,
JSON/pydantic-схемы промежуточных структур и план расхода квоты OpenRouter.

**Статус:** согласован по уточнениям (2026-07-17).  
**Цель сравнения:** оркестраторы (Dify Workflow vs LangGraph), а не векторные БЗ.

---

## 1. Принципы честности сравнения

1. **Одинаковая семантика пайплайна** в LangGraph и в Dify: одни и те же системные
   промпты, одна модель, одни пороги/условия ветвления.
2. **Нет векторного retrieval.** В distractor-сплите HotpotQA у каждого вопроса уже есть
   ровно 10 кандидатных параграфов (2 supporting + 8 distractors). Все 10 передаются
   в контекст LLM целиком. Это исключает шум от chunking / top-k / разных KB.
3. **Dify без Knowledge Base.** 10 параграфов подаются в Workflow как текстовый Input
   из Python-скрипта-раннера. Сравниваем движки оркестрации, не встроенные индексы.
4. **Одна LLM на все шаги:** `google/gemma-4-26b-a4b-it:free` через OpenRouter.
5. **Эмбеддинги / Ollama** в этом дизайне **не используются** (осознанный отказ от
   retrieval для честности и экономии сложности).

---

## 2. Пайплайн по шагам

### Обзор

```text
[HotpotQA item]
      │
      ▼
┌─────────────────┐
│ 0. Prepare      │  нормализация входа (вопрос + 10 параграфов)
└────────┬────────┘
         ▼
┌─────────────────┐
│ 1. Generate     │  1× LLM → ответ + supporting facts (JSON)
└────────┬────────┘
         ▼
┌─────────────────┐
│ 2. Verify       │  1× LLM → is_valid + rationale
└────────┬────────┘
         │
    is_valid?
    /        \
  yes         no
   │           ▼
   │    ┌─────────────────┐
   │    │ 3. Correct      │  1× LLM → исправленный ответ + facts
   │    └────────┬────────┘
   │             │
   └──────┬──────┘
          ▼
┌─────────────────┐
│ 4. Emit         │  финальный ответ (даже если после Correct всё ещё слабо)
└─────────────────┘
```

Максимум **одна** коррекция. Если после Correct верификация формально не
перезапускается: отдаём результат Correct как есть (экономия квоты; в метриках
фиксируем `corrected=true`).

### Шаг 0 — Prepare (без LLM)

| | |
|---|---|
| **Вход** | Сырой пример HotpotQA distractor (или уже нормализованный JSON). |
| **Выход** | `PipelineInput` |
| **Действие** | Извлечь `question_id`, `question`, `gold_answer`, `gold_supporting_facts`; собрать ровно 10 параграфов в стабильном порядке; сериализовать контекст в строку для промпта. |

**Контракт «параграф / чанк»:**  
в этом проекте *чанк = целый параграф* HotpotQA: пара `(title, sentences[])`, где
`sentences` — список предложений как в датасете. Нарезки на субчанки нет.
Векторный top-k **не применяется**: в LLM уходят все 10 параграфов.

**Сериализация контекста для промпта** (одинаковая в обеих реализациях):

```text
[1] Title: <title>
<sentence_0>
<sentence_1>
...

[2] Title: <title>
...
```

Индексация параграфов с 1. Supporting facts ссылаются на `(title, sentence_idx)`
как в HotpotQA (0-based индекс предложения внутри параграфа).

### Шаг 1 — Generate (1× LLM)

| | |
|---|---|
| **Вход** | `PipelineInput` (вопрос + сериализованный контекст из 10 параграфов) |
| **Выход** | `GeneratedAnswer` |
| **Модель** | `google/gemini-1.5-flash` |
| **Формат ответа модели** | строго JSON (см. схему ниже) |

LLM в **одном** вызове:
- даёт краткий ответ (`answer`);
- указывает supporting facts (`supporting_facts`) — список пар title + индекс предложения,
  которые реально использованы.

Отдельного шага «отбор supporting sentences» нет (экономия квоты).

### Шаг 2 — Verify (1× LLM)

| | |
|---|---|
| **Вход** | `PipelineInput` + `GeneratedAnswer` |
| **Выход** | `VerificationResult` |
| **Критерий** | только анти-галлюцинация: опирается ли `answer` на переданные факты/контекст; не выдуман ли ответ |

`is_valid=true` → переход к Emit.  
`is_valid=false` → переход к Correct.

### Шаг 3 — Correct (0 или 1× LLM)

| | |
|---|---|
| **Вход** | `PipelineInput` + исходный `GeneratedAnswer` + `VerificationResult` (rationale) |
| **Выход** | новый `GeneratedAnswer` |
| **Условие** | только если `is_valid=false` |
| **Контекст** | тот же набор из 10 параграфов; без повторного «retrieval» |

Повторной верификации нет. Результат Correct идёт в Emit.

### Шаг 4 — Emit (без LLM)

| | |
|---|---|
| **Вход** | финальный `GeneratedAnswer`, флаги, сырые метрики вызовов |
| **Выход** | `PipelineOutput` (для записи в results JSONL + последующей оценки) |

---

## 3. Контракты данных (pydantic / JSON)

Имена полей — канонические для обеих реализаций и для общего раннера/оценщика.
Типы ниже — спецификация; реализация — Pydantic v2 в `src/rag_compare/common/schemas.py`
(код появится позже; здесь только контракт).

### 3.1. Вход

```python
class ContextParagraph(BaseModel):
    """One HotpotQA paragraph (= chunk). No sub-chunking."""
    index: int                          # 1..10, position in the prompt
    title: str
    sentences: list[str]                # 0-based sentence indices for supporting facts


class PipelineInput(BaseModel):
    question_id: str
    question: str
    paragraphs: list[ContextParagraph]  # len == 10
    # gold — только для офлайн-метрик, в LLM-промпты не передаётся
    gold_answer: str
    gold_supporting_facts: list[SupportingFact]


class SupportingFact(BaseModel):
    title: str
    sentence_idx: int                   # 0-based within that title's paragraph
```

### 3.2. Ответ генерации / коррекции

```python
class GeneratedAnswer(BaseModel):
    answer: str
    supporting_facts: list[SupportingFact]
    raw_response: str | None = None     # полный текст ответа модели (для отладки)
```

Ожидаемый JSON от модели на шагах Generate и Correct:

```json
{
  "answer": "short answer string",
  "supporting_facts": [
    {"title": "Paragraph Title", "sentence_idx": 0},
    {"title": "Other Title", "sentence_idx": 2}
  ]
}
```

### 3.3. Верификация

```python
class VerificationResult(BaseModel):
    is_valid: bool
    rationale: str                      # кратко: почему valid/invalid
    raw_response: str | None = None
```

Ожидаемый JSON от модели:

```json
{
  "is_valid": false,
  "rationale": "Answer claims X, but context only supports Y."
}
```

### 3.4. Выход пайплайна + метрики прогона

```python
class LlmCallStats(BaseModel):
    step: Literal["generate", "verify", "correct"]
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    ok: bool                            # HTTP/парсинг без технической ошибки
    error: str | None = None


class PipelineOutput(BaseModel):
    question_id: str
    system: Literal["langgraph", "dify"]
    success: bool                       # технический успех пайплайна (см. §5)
    corrected: bool                     # был ли шаг Correct
    final_answer: str
    final_supporting_facts: list[SupportingFact]
    verification: VerificationResult | None
    calls: list[LlmCallStats]
    total_latency_ms: float
    total_llm_calls: int                # 2 или 3 при success; иначе сколько успели
    error: str | None = None            # заполняется при success=false
```

### 3.5. Поток данных между узлами (кратко)

| Переход | Что передаётся |
|--------|----------------|
| Prepare → Generate | `PipelineInput` (+ `context_text` как derived string) |
| Generate → Verify | `PipelineInput` + `GeneratedAnswer` |
| Verify → Emit | если `is_valid` | `GeneratedAnswer` + `VerificationResult` |
| Verify → Correct | если not `is_valid` | то же + `rationale` |
| Correct → Emit | новый `GeneratedAnswer`, `corrected=true` |

---

## 4. Реализации: что одинаково, что различно

### 4.1. Общее (обязательно идентично)

- Модель: `google/gemma-4-26b-a4b-it:free` (OpenRouter). В Dify (OpenRouter provider) модель отображается как `gemma-4-26b-a4b-it`, соответствует OpenRouter id `google/gemma-4-26b-a4b-it:free`.
- Системные/пользовательские промпты Generate / Verify / Correct (один источник правды,
  например `prompts/*.txt` или константы, копируемые в Dify).
- Сериализация 10 параграфов.
- JSON-схемы ответа.
- Правило: максимум одна коррекция, без повторного Verify.
- Rate limit клиента: не чаще 1 запроса к OpenRouter в 3–4 секунды
  (см. `.cursorrules` → `llm_client.py`).

### 4.2. LangGraph

- Граф узлов: `prepare → generate → verify → (correct | emit) → emit`.
- Все вызовы LLM только через `src/rag_compare/common/llm_client.py`
  (retry + exponential backoff + уважение rate limit).

### 4.3. Dify (self-hosted Docker)

- Workflow с LLM-нодами Generate / Verify и условной веткой Correct.
- **Knowledge Base не используется.**
- Вход Workflow: переменные минимум `question`, `context_text` (и при необходимости
  `question_id` для трейсинга).
- Python-раннер вызывает Dify Workflow API, передаёт те же 10 параграфов строкой,
  что и LangGraph; парсит выход в `PipelineOutput`.

**Замечание по квоте:** LLM-ноды Dify должны быть настроены на тот же OpenRouter
и ту же модель. Каждый вызов ноды расходует ту же дневную квоту аккаунта.

---

## 5. Метрики бенчмарка

| Метрика | Определение |
|--------|-------------|
| **Success Rate** | Доля вопросов, где пайплайн завершился без технических ошибок (HTTP успех, валидный JSON где требуется, нет таймаута). Неверная семантика ответа ≠ failure. |
| **Latency** | `total_latency_ms` end-to-end на вопрос; агрегируем median и p95 по системе. |
| **Token Usage** | Сумма `total_tokens` по всем LLM-вызовам вопроса (и среднее/сумма по прогону). |
| **LLM calls** | `total_llm_calls` (ожидаемо 2 или 3). |
| **Answer EM / F1** | Классика HotpotQA по `final_answer` vs `gold_answer` (постфактум). |
| **Support F1** | F1 по множеству supporting facts vs gold. |
| **Joint F1** | Совместная метрика answer+support (как в HotpotQA eval). |
| **Throughput** | Успешных вопросов в минуту (с учётом искусственного rate limit 3–4 с). |

Quality-метрики считаются офлайн по сохранённым `PipelineOutput` + gold; на Success Rate
не влияют.

---

## 6. Квота OpenRouter и размер выборки

### 6.1. Ограничения (рабочие цифры)

| Лимит | Значение |
|------|----------|
| Дневной | ~50 запросов/день на бесплатный аккаунт без баланса |
| Минутный | ~20 req/min (на практике упираемся раньше в наш throttle 1 req / 3–4 с ≈ 15–20/min) |
| Аккаунтов | 1 |

### 6.2. LLM-вызовы на один вопрос (одна система)

| Сценарий | Вызовы | Шаги |
|----------|--------|------|
| Verify OK | **2** | Generate + Verify |
| Verify fail → Correct | **3** | Generate + Verify + Correct |

Обозначим долю коррекций как \(p\) (unknown a priori; для планирования берём
консервативно \(p = 0.3\) → **E[calls] ≈ 2.3** на вопрос на систему).

### 6.3. Две системы

На один и тот же вопрос прогоняем **и** LangGraph, **и** Dify:

\[
\text{calls per question (both systems)} \approx 2 \times (2 + p) \in [4,\ 6]
\]

При \(p=0.3\): **≈ 4.6** вызовов на вопрос на обе системы.

### 6.4. Бюджет выборки

| Выборка | Вопросов | Системы | Ожидаемые LLM-вызовы (p=0.3) | Запас на ретраи/отладку |
|--------|----------|---------|------------------------------|-------------------------|
| Smoke | 2 | обе | ≈ 9 | +5 ≈ **15** |
| Development | 5 | обе | ≈ 23 | +7 ≈ **30** |
| Final benchmark | **30** | обе | ≈ 138 | +12 ≈ **150** |

**Итого порядка ~195 вызовов** на весь цикл (smoke + dev + final), без учёта
ручных экспериментов с промптами.

При ~50 req/day это **минимум 4 календарных дня** чистых прогонов; с отладкой
промптов реалистично заложить **5–7 дней**.

### 6.5. Рекомендуемое разбиение квоты

| Назначение | Вопросов | Зачем |
|------------|----------|-------|
| Smoke | 2 | Проверить API, парсинг JSON, ветку Correct (желательно 1 вопрос с forced-invalid в unit-тесте без сети + 1 живой). |
| Development | 5 | Подгонка промптов, сверка идентичности Dify↔LangGraph на одних id. |
| **Final** | **30** | Фиксация метрик в отчёт; seed зафиксирован; без изменения промптов mid-run. |
| Резерв дня | — | 5–10 вызовов/день не планировать «вплотную», оставить под 429/retry. |

Development и Final — **дизъюнктные** множества id (dev не входит в final), чтобы не
завышать метрики подгонкой.

Фиксировать `random_seed` (например `42`) и список `question_id` в
`data/splits.json`.

---

## 7. План по дням / сессиям

План рассчитан на **1 аккаунт**, ~50 req/day, final = 30 вопросов.
Сетевые прогоны — только осознанно (не в фоне без подтверждения).

### День 0 — инфраструктура (0 LLM или единицы)

- Поднять self-hosted Dify (Docker).
- Каркас репо: схемы, `llm_client`, загрузчик HotpotQA distractor, сплиты 2/5/30.
- Юнит-тесты парсинга JSON и метрик **без** сети.
- Экспорт/сборка Dify Workflow (ноды + переменные), без массового прогона.

### День 1 — smoke (≤15 вызовов)

- 2 вопроса × обе системы.
- Проверить: успех/ошибки, latency, число calls ∈ {2,3}, запись JSONL.
- Если парсинг JSON нестабилен — править промпты здесь, не на final.

### День 2 — development, часть A (≈30 вызовов)

- 5 dev-вопросов на **LangGraph** (или обе системы, если квота позволяет половину).
- Сверка формата `PipelineOutput`.
- Оценка черновых EM/F1 только как сигнал для промптов (не для отчёта).

### День 3 — development, часть B + freeze промптов (≈30 вызовов)

- Добить Dify на тех же 5 dev-id.
- Сравнить ответы LangGraph vs Dify качественно (ожидаем близкие, не обязательно
  байт-идентичные из-за стохастики модели).
- **Freeze:** промпты и параметры модели больше не меняем до конца final.

### Дни 4–6 — final benchmark (≈150 вызовов суммарно)

Разнести по дням, чтобы не выбить дневной лимит:

| Сессия | Объём | Ориентир вызовов |
|--------|-------|------------------|
| День 4 | 30 q × LangGraph | ≈ 70 |
| День 5 | 30 q × Dify | ≈ 70 |
| День 6 | догон failed/retries + сводная таблица | ≤ 50 |

Альтернатива: чередовать пачками по 10 вопросов на систему в день (10×2×2.3≈46),
тогда final растянется на ~3–4 дня, но проще уложиться в 50/day.

Throttle: пауза 3–4 с между запросами → 30 вопросов × ~2.3 calls ≈ 70 calls ≈
**4–5 минут чистого ожидания API** + время инференса; дневной лимит — главный
ограничитель, не минутный.

### День 7 — анализ (0 LLM)

- Success Rate, latency median/p95, tokens, calls, EM/F1, Support F1, Joint F1,
  throughput.
- Запись в `docs/PROGRESS.md` / отчёт; без дообучения промптов на final-выборке.

---

## 8. Риски и митигации

| Риск | Митигация |
|------|-----------|
| Модель возвращает не-JSON | В промпте: «только JSON»; в клиенте — retry парсинга ≤1 (считается в квоту); при провале → `success=false`. |
| Высокая доля Correct (p≫0.3) | Не раздувать final; при нехватке квоты сократить final до 20 и явно указать в отчёте. |
| Dify и LangGraph расходуют один OpenRouter-ключ | Единый учёт вызовов; не гонять обе системы параллельно в один день без бюджета. |
| Стохастика модели | temperature зафиксировать (рекомендация: `0` или `0.1`); один seed сплита; не перезапускать final «пока не понравится». |
| Google gemma-4-26b-a4b-it:free исчезнет/сменит id на OpenRouter | Зафиксировать фактический model id в `.env` (`OPENROUTER_MODEL`); при смене — одна строка в DESIGN/PROGRESS и одинаково в обеих системах. |

---

## 9. Что явно вне скоупа этого дизайна

- Векторный поиск, top-k, Ollama embeddings, Dify Knowledge Base.
- Повторный Verify после Correct.
- Отдельный LLM-шаг только для отбора supporting sentences.
- Платные модели и несколько OpenRouter-аккаунтов.
- Финальная выборка >30 вопросов.

---

## 10. Краткий чеклист перед кодом

- [ ] Схемы Pydantic = §3
- [ ] Промпты Generate/Verify/Correct — общий источник для LG и Dify
- [ ] Сплиты: smoke=2, dev=5, final=30, seed зафиксирован
- [ ] Dify Workflow: 3 LLM-ноды + if-else, без KB
- [ ] Раннер пишет `PipelineOutput` в JSONL на вопрос
- [ ] Оценщик считает Success отдельно от EM/F1/Support/Joint
- [ ] Живые прогоны — только по дням §7, с подтверждением
