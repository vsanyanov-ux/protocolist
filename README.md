# 🎙️ Meeting Protocol Creator («Протоколист»)

[![Google ADK Standard](https://img.shields.io/badge/Google%20ADK-Compliant-brightgreen.svg)](https://github.com/google/agents-cli)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135+-009688.svg)](https://fastapi.tiangolo.com)
[![Langfuse v4](https://img.shields.io/badge/Langfuse-v4.0.6-orange.svg)](https://langfuse.com)
[![Registry](https://img.shields.io/badge/Decision%20Registry-SQLite-blue.svg)](backend/core/decision_store.py)
[![Quality Gate](https://img.shields.io/badge/Quality%20Gate-Self--tested-brightgreen.svg)](backend/evals/run_regression_evals.py)

**Meeting Protocol Creator** — корпоративная агентная система для автоматической генерации, аудита и экспорта протоколов совещаний из аудио-, видео- и текстовых записей.

Архитектура построена по стандарту **Google Agent Development Kit (ADK)** и принципам **AEBOP™ (Agentic Engineering Body of Practices)**. Начиная с v6.1.0 система ведёт **реестр решений**: запоминает, что было решено и кто что должен, и переносит невыполненные поручения в следующие протоколы.

---

## 🌟 Ключевые возможности

### Генерация протоколов
- 🤖 **ADK Agent Runtime**: агентный исполнитель `ADKAgentRunner` с когнитивным циклом, адаптивным вызовом инструментов и защитой ресурсов GPU.
- 📐 **Standardized Tool Contracts**: строгая типизация операций через **Pydantic**, централизованный `TOOLS_REGISTRY`, единый диспетчер `execute_tool_call()`.
- 🛡️ **Runtime Governance & Approval Gates**: `before_tool_callback` (pre-flight проверки, санитизация промпт-инъекций) и интерактивный **Approval Gate** для внешних действий (`POST /approve/{file_id}`).
- 📊 **Enterprise Observability**: трассировка шагов и вызовов инструментов в **Langfuse v4** (OpenInference).
- 📄 **ГОСТ DOCX Экспорт**: типографика по ГОСТ Р 7.0.97-2016, колонтитулы «КОНФИДЕНЦИАЛЬНО», нумерация страниц, таблицы решений и подписи.
- ⚡ **Двойной провайдер AI**: локальный (Faster-Whisper + Ollama `qwen2.5`/`qwen3.5`) и облачный (Yandex SpeechKit + YandexGPT).

### Реестр решений (Decision Registry)
- 🧠 **Структурирование протокола**: решения и поручения извлекаются в типизированный вид (LLM + детерминированный парсер markdown-таблиц как гарантированный фолбэк).
- 🔍 **Проверка фактами (grounding)**: каждый пункт сверяется со стенограммой; LLM не может «протащить» неподтверждённое поручение — флаг `grounded` пересчитывается локально.
- 🗂️ **Persistent registry**: SQLite (`meetings`, `decisions`, `action_items`, `action_item_events`) с идемпотентным сохранением и аудитом статусов.
- ⏳ **Контроль исполнения**: вычисляемая просрочка, недельный дайджест, фильтры по ответственному/статусу/сроку.
- 🧵 **Преемственность совещаний**: retrieval связанных прошлых совещаний → контекст в промпт + детерминированный раздел **«ХОД ИСПОЛНЕНИЯ РАНЕЕ ПРИНЯТЫХ РЕШЕНИЙ»** в протоколе и DOCX.
- ✋ **Human-in-the-loop**: извлечённые поручения создаются в статусе `proposed` и попадают в контрольный дайджест только после подтверждения оператором.
- 📤 **Экспорт**: реестр выгружается в Excel (`openpyxl`) или CSV для секретариата.

---

## 🏗️ Архитектура

```
backend/
├── api_registry.py         # API реестра: /decisions, /action-items, /digest, экспорт
├── core/
│   ├── tools.py            # Pydantic-контракты, TOOLS_REGISTRY, execute_tool_call()
│   ├── adk_callbacks.py    # Guardrails, Approval Gates, before/after хуки
│   ├── adk_runtime.py      # SessionContext, MeetingState, ADKAgentRunner
│   ├── decisions.py        # Модели решений/поручений, парсер, сроки, grounding
│   ├── decision_store.py   # SQLite-реестр, дайджест, поиск, retrieval
│   └── memory.py           # Память совещаний и раздел «Ход исполнения»
├── providers/
│   ├── base.py             # BaseAIProvider (+ опциональный extract_structured)
│   ├── local.py            # Whisper + Ollama
│   └── yandex.py           # Yandex Cloud
├── evals/
│   ├── run_regression_evals.py  # Честный Quality Flywheel (precision/recall/grounding)
│   └── make_predictions.py      # Сборка predictions из реальных прогонов
├── tests/
│   ├── eval/datasets/golden_protocols.json  # golden-датасет v2 (6 кейсов)
│   └── test_*.py                            # unit + integration + ADK compliance
├── normalizer.py           # Аудио/видео конвертер (FFmpeg)
├── protocol_generator.py   # Генератор DOCX
├── email_client.py         # Почтовый клиент с Approval Gate
└── main.py                 # FastAPI приложение
```

### Жизненный цикл задачи

```
upload → normalize → transcribe → refine
       → retrieve_prior_context   (память прошлых совещаний)
       → generate_protocol        (промпт + контекст решений)
       → verify_protocol          (аудит галлюцинаций)
       → extract_decisions        (структурирование + grounding)
       → «Ход исполнения»         (детерминированно из реестра)
       → generate_docx            (ГОСТ Р 7.0.97-2016)
       → save_meeting_registry    (поручения в статусе proposed)
       → [Approval Gate] → send_email
```

---

## 🔌 API реестра

| Метод | Endpoint | Назначение |
|-------|----------|------------|
| `GET` | `/decisions` | Решения (фильтры `meeting_id`, `q`) |
| `GET` | `/action-items` | Поручения (`status`, `assignee`, `overdue`, `meeting_id`) |
| `GET` | `/action-items/{id}` | Поручение + аудит статусов |
| `POST` | `/action-items/confirm` | Подтвердить поручения (`proposed → open`) |
| `POST` | `/action-items/{id}/status` | Сменить статус (`open`/`done`/`cancelled`) |
| `POST` | `/action-items` | Ручное поручение |
| `DELETE` | `/action-items/{id}` | Удалить ошибочное поручение |
| `GET` | `/meetings`, `/meetings/{file_id}` | Совещания реестра и карточка |
| `GET` | `/digest` | Недельный контрольный дайджест |
| `GET` | `/memory/search` | Поиск по институциональной памяти |
| `GET` | `/memory/related` | Связанные прошлые совещания |
| `GET` | `/registry/stats` | Статистика реестра |
| `GET` | `/registry/export.xlsx` | Экспорт (`?format=csv`) |

Пример: подтвердить поручения и получить дайджест.

```bash
curl -X POST http://localhost:8000/action-items/confirm \
  -H "Content-Type: application/json" \
  -H "X-App-Password: $APP_PASSWORD" \
  -d '{"item_ids": ["a1b2c3d4e5f6a7b8"]}'

curl "http://localhost:8000/digest?due_soon_days=7" \
  -H "X-App-Password: $APP_PASSWORD"
```

---

## 🚀 Запуск приложения

### 1. Локальный запуск на Windows (Native)
1. Убедитесь, что запущен **Ollama** (`ollama serve`).
2. Запустите скрипт:
   ```cmd
   Запустить_СИСТЕМУ.bat
   ```
3. Скрипт запустит Backend (порт `8000`) и Frontend (порт `5177`).

### 2. Запуск в Docker
```bash
# С поддержкой GPU (NVIDIA Container Toolkit):
docker-compose up -d

# Только на CPU:
docker-compose -f docker-compose.cpu.yml up -d
```
Интерфейс: `http://localhost:90` или `http://localhost:5177`.

Реестр хранится в `backend/storage/decisions.db`; в Docker — в named volume `mpc-storage` (переживает рестарты). Переопределить путь можно переменной `DECISIONS_DB_PATH`.

---

## 🧪 Тестирование

### Unit / Integration / ADK compliance
```bash
cd backend
python -m pytest tests/ -v
```

Покрытие фичи реестра: `test_decisions.py`, `test_decision_store.py`, `test_memory.py`, `test_registry_pipeline.py`, `test_registry_api.py`, `test_eval_harness.py`.

### Quality Flywheel — честная оценка качества

Раннер оценивает **реальные выходы пайплайна**, а не сам датасет:

```bash
cd backend

# 1. Инварианты самого раннера (безопасно для CI, без вызовов модели)
python evals/run_regression_evals.py --self-test

# 2. Реальная оценка: прогнать совещания golden-датасета через /process-meeting,
#    собрать predictions и посчитать метрики
python evals/make_predictions.py --db storage/status.db \
    --case-map evals/case_map.json --out evals/predictions.json
python evals/run_regression_evals.py --predictions evals/predictions.json --threshold 85
```

Метрики: **precision/recall поручений**, recall решений, точность сроков, grounding rate (подтверждение стенограммой), hallucination-free. Если predictions не переданы, раннер завершается с кодом `2` и прямо сообщает, что оценки качества нет — «красивых» чисел без прогона модели он не выдаёт.

> ℹ️ Ранее в README/Badge указывался скор 99.6%. Он был получен мок-раннером, который оценивал сам датасет и не участвовал в оценке сгенерированных протоколов; в v6.1.0 такой подход удалён. Честный baseline появится после прогона golden-датасета на целевом провайдере.

---

## 📄 Лицензия
Proprietary Corporate Software. All rights reserved.
