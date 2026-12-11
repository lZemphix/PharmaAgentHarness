# Pharma Agent v2.1 — многоэтапный агентный харнес медицинской СППВР

Учебный исследовательский прототип на **Python 3.13 + uv** для анализа лекарственной терапии с использованием локальной LLM через OpenAI-compatible API `llama.cpp` (**MedGemma 2 E4B**, **Qwen3 / Qwen3.5** и др.), официальных инструкций **DailyMed** и публикаций **NCBI PubMed**.

> **Важно:** Прототип предназначен исключительно для исследовательских экспериментов. Он не является клинически валидированной СППВР и не заменяет врача или клинического фармаколога.

---

## Архитектура версии 2.1

Сохраняется 4-этапный управляемый конвейер с доработками по результатам реального тестирования **MedGemma 2 E4B** на `llama.cpp`:

1. **Этап 1 — Планирование исследования (`planning`)**: модель формирует структурированный `ResearchPlan` (без преждевременных медицинских выводов). В промпт встроено текстовое описание схемы и компактный JSON-пример.
2. **Этап 2 — Сбор доказательств (`evidence_collection`)**: управляемый цикл вызова инструментов (`search_drug`, `get_drug_label`, `get_label_section`, `search_research`, `get_research`) с `ContextManager`, дедупликацией, кэшированием, лимитами и **приоритизацией чтения найденных документов** (`get_drug_label` / `get_research`), чтобы повторные поиски не вытесняли загрузку инструкций и статей.
3. **Этап 3 — Компактный синтез и программная гидрация (`synthesis`)**: **новый чистый контекст**. Модель генерирует облегчённую схему `CompactConclusionDraft` (единый список `findings` со ссылками `evidence_id` вида `EV-xxx` и дословной цитатой `quote` — без ручного копирования URL, названий, SETID/PMID, `sources` и `disclaimer`). Далее харнес программно обогащает и валидирует строгую внутреннюю модель `ClinicalConclusion` из `EvidenceStore`.
4. **Этап 4 — Многоуровневая верификация и критическая проверка (`verification` & `critic`)**:
   - **Уровень 1**: структурная проверка строгой схемы `ClinicalConclusion`, обязательных полей и обоснований.
   - **Уровень 2**: проверка, что каждый источник (и `evidence_id`) фактически загружен (отделение `search-only` и несуществующих ID).
   - **Уровень 3**: проверка дословных и фрагментарных (`...`) цитат с выявлением привязки к чужому документу.
   - **Уровень 4**: критическая LLM-проверка медицинской релевантности (отдельный чистый контекст; не является независимой экспертизой).
   - **Уровень 5**: программная и LLM-проверка согласованности с данными пациента.

### Ключевые исправления в v2.1.0

- **`LLM_USE_JSON_SCHEMA=false` по умолчанию** (опционально включается флагом `--json-schema` или в `.env`): предотвращает зависание/обрыв на `4096` токенах (`finish_reason=length` и пустой `content`) при constrained generation.
- **Текстовое описание схемы и компактный JSON-пример прямо в промптах** (`ResearchPlan`, `CompactConclusionDraft`, `CriticReview`) и в запросах исправления.
- **Разделённая обработка сбоев без идентичных повторов**:
  - пустой ответ или `finish_reason=length` -> немедленный отказ от `json_schema` и thinking-режима, компактная перегенерация;
  - синтаксическая ошибка JSON или ошибка Pydantic -> передача полного невалидного ответа (в рамках бюджета `ContextManager`, без обрезки `[:3500]`) в `build_json_repair_prompt`;
  - детерминированная очистка `<think>`, markdown-ограждений, лишних корневых обёрток (`{"clinical_conclusion": {...}}`) без додумывания медицинских фактов.
- **Раздельные лимиты генерации по этапам**: `LLM_MAX_TOKENS_PLANNING=1024`, `LLM_MAX_TOKENS_EVIDENCE=1024`, `LLM_MAX_TOKENS_SYNTHESIS=4096`, `LLM_MAX_TOKENS_CRITIC=1536`.
- **Корректная трассировка OpenAI-compatible API**: сохранение `raw_api_response` (включая `usage`, `finish_reason`, `model_extra` / `timings`), `reasoning_content` и фактических параметров вызова `request_params`.

---

## Конфигурация (`.env`)

Ключевые параметры `.env.example`:

- `LLM_CONTEXT_SIZE=32768`, `CONTEXT_RESERVED_OUTPUT_TOKENS=4096`, `CONTEXT_SAFETY_MARGIN_TOKENS=1024`, `CONTEXT_SOFT_LIMIT_RATIO=0.75`
- `LLM_USE_JSON_SCHEMA=false` (рекомендуется для MedGemma 2 E4B; при необходимости включается `LLM_USE_JSON_SCHEMA=true`)
- `LLM_MAX_TOKENS_PLANNING=1024`, `LLM_MAX_TOKENS_EVIDENCE=1024`, `LLM_MAX_TOKENS_SYNTHESIS=4096`, `LLM_MAX_TOKENS_CRITIC=1536`
- `AGENT_MAX_ITERATIONS=8`, `MAX_TOOLS_PER_ITERATION=3`, `MAX_TOTAL_TOOL_CALLS=14`, `MAX_JSON_REPAIRS=2`, `MAX_CRITIC_REVISIONS=1`
- `REASONING_DEFAULT`, `REASONING_PLANNING`, `REASONING_EVIDENCE`, `REASONING_SYNTHESIS`, `REASONING_CRITIC` (`auto | on | off`; передаётся консервативно через `chat_template_kwargs` только для `on`/`off`)
- `MEDICAL_API_MODE=live` (`live | replay | record`) и `MEDICAL_CACHE_DIR=.cache/medical_api`

---

## Команды запуска и сравнительных экспериментов

```bash
# Установка зависимостей
uv sync

# Диагностика сервера модели, /v1/models, Function Calling и API
uv run python -m pharma_agent doctor

# Анализ одного сценария (режим по умолчанию: LLM_USE_JSON_SCHEMA=false)
uv run python -m pharma_agent analyze --input scenarios/interaction.json

# Сравнительный прогон: без JSON Schema vs с JSON Schema (или --reasoning off/auto)
uv run python -m pharma_agent analyze --input scenarios/interaction.json --no-json-schema
uv run python -m pharma_agent analyze --input scenarios/interaction.json --json-schema

# Бенчмарк по 10 сценариям с расчётом 3 групп метрик (технические, доказательность, Precision/Recall/F1)
uv run python -m pharma_agent benchmark --runs 1 --export-review results/expert_review.json

# Воспроизводимая серия экспериментов с записью и повтором кэша медицинских API:
uv run python scripts/run_live_experiments.py --api-mode record --no-json-schema
uv run python scripts/run_live_experiments.py --api-mode replay --runs 3 --no-json-schema

# Автоматические тесты харнеса (полностью на моках, без LLM-сервера и интернета)
uv run pytest -v
```
