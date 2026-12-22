# Changelog

All notable changes to this project will be documented in this file.

## [v6.1.0] - 2026-12-22
### Added
- **Реестр решений (Decision Registry)** — «Протоколист» больше не одноразовый генератор DOCX:
  - `core/decisions.py`: типизированные модели решений/поручений, детерминированный парсер markdown-протокола, разбор русских сроков («к 25 октября», «до конца недели», «через 3 дня»), нормализация ответственных, сверка каждого пункта со стенограммой (grounding).
  - `core/decision_store.py`: SQLite-реестр (`meetings`, `decisions`, `action_items`, `action_item_events`); идемпотентное сохранение с сохранением человеческих статусов, вычисляемая просрочка, аудит изменений.
  - `core/memory.py`: retrieval связанных прошлых совещаний для промпта + детерминированный раздел «ХОД ИСПОЛНЕНИЯ РАНЕЕ ПРИНЯТЫХ РЕШЕНИЙ» в протоколе и DOCX.
  - ADK pipeline: шаги `retrieve_prior_context` → `extract_decisions` → «Ход исполнения» → `save_meeting_registry`; сбой реестра не теряет протокол.
  - Новые инструменты `TOOLS_REGISTRY`: `retrieve_prior_context`, `extract_decisions`, `save_meeting_registry`.
  - API: `/decisions`, `/action-items` (фильтры, подтверждение, смена статуса, ручное поручение, удаление), `/meetings`, `/digest`, `/memory/search`, `/memory/related`, `/registry/stats`, `/registry/export.xlsx` (CSV fallback).
  - UI: панель «Реестр» — дайджест просрочек, подтверждение поручений, карточки совещаний, поиск по памяти, экспорт.
- **Честный Quality Flywheel**:
  - `evals/run_regression_evals.py` переписан: оцениваются только реальные выходы пайплайна (`--predictions`), метрики precision/recall поручений, recall решений, точность сроков, grounding, hallucination-free.
  - `evals/make_predictions.py`: сборка predictions из завершённых прогонов (`storage/status.db` или `GET /state/{file_id}`).
  - `--self-test` проверяет инварианты самого раннера и запускается в CI; без predictions раннер возвращает код 2 и не выдаёт «скор».
  - Golden-датасет расширен до 6 размеченных кейсов (включая реальные сценарии из demo-совещания).

### Fixed
- `run_full_pipeline` больше не переимпортирует `PipelineTrace` в обход monkeypatch/конфигурации наблюдаемости.
- Восстановлен GPU → CPU fallback: ошибка `HardwareError` больше не «убивает» задачу, а повторяет обработку на CPU.
- DOCX-файлы получают стабильное имя по `file_id` (устранена коллизия при параллельной обработке).

## [v6.0.0] - 2026-08-20
### Added
- **Google ADK & AEBOP™ Standard Core Architecture**:
  - Implemented `ADKAgentRunner` with controlled cognitive orchestration and GPU resource locking.
  - Standardized all tools via typed Pydantic models (`NormalizeFileInput`, `TranscribeAudioInput`, `RefineTranscriptInput`, `GenerateProtocolInput`, `VerifyProtocolInput`, `GenerateDocxInput`, `SendEmailInput`).
  - Added centralized `TOOLS_REGISTRY`, JSON function declarations generator, and unified `execute_tool_call()` dispatcher.
  - Implemented ADK lifecycle hooks `before_tool_callback` (pre-flight checks, prompt injection guardrails, email validation) and `after_tool_callback` (OpenInference / OpenTelemetry standardized telemetry).
  - Introduced interactive **Approval Gate** for irreversible actions (`POST /approve/{file_id}`).
  - Separated memory models into `SessionContext` and `MeetingState`.
- **Quality Flywheel & Continuous Evaluation**:
  - Configured `tests/eval/eval_config.yaml` with 95.0% pass rate threshold.
  - Created `golden_protocols.json` multi-turn meeting benchmark dataset.
  - Added automated evaluation runner `evals/run_regression_evals.py` (99.6% benchmark score achieved).
  - Added ADK compliance test suite `tests/test_adk_compliance.py`.

## [v5.8.0] - 2026-06-01
### Added
- Universal running capability (works both natively on Windows via `.bat` and inside Docker via `docker-compose`).
- Added environment variable override in `docker-compose.yml` and `docker-compose.cpu.yml` for `OLLAMA_URL` to point to the `ollama` container, allowing `.env` to default to `127.0.0.1` for native setups.
