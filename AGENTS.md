# 🎙️ AGENTS.md — Meeting Protocol Creator («Протоколист»)

Контекстный файл для AI-агентов при работе с проектом `Corporate/Protocolist`.

---

## 1. Назначение и стандарт
Корпоративная агентная система для генерации, аудита и экспорта протоколов совещаний по ГОСТ (DOCX) из аудио-, видео- и текстовых записей, а также для ведения **реестра решений** (кто что должен, сроки, просрочки, преемственность совещаний).
Спроектирована по стандарту **Google ADK** и **AEBOP™**.

---

## 2. Стек и архитектура
- **Backend (`backend/`):** Python, FastAPI, Pydantic, `python-docx`, SQLite, Langfuse v4 (OpenInference).
  - `backend/core/tools.py` — Pydantic-контракты инструментов, `TOOLS_REGISTRY`, `execute_tool_call()`.
  - `backend/core/adk_callbacks.py` — `before_tool_callback`, Approval Gates (`POST /approve/{file_id}`).
  - `backend/core/adk_runtime.py` — `SessionContext`, `MeetingState`, `ADKAgentRunner`.
  - `backend/core/decisions.py` — модели решений/поручений, разбор сроков, grounding по стенограмме.
  - `backend/core/decision_store.py` — SQLite-реестр, дайджест, поиск, retrieval связанных совещаний.
  - `backend/core/memory.py` — контекст прошлых совещаний + раздел «Ход исполнения» в протоколе.
  - `backend/api_registry.py` — API реестра (`/decisions`, `/action-items`, `/digest`, экспорт).
  - `backend/providers/` — `local.py` (Faster-Whisper + Ollama `qwen2.5`/`qwen3.5`) и `yandex.py` (Yandex SpeechKit + YandexGPT).
- **Frontend (`frontend/`):** React / Vite, панель «Реестр» (`RegistryPanel.jsx`).
- **Инфраструктура:** Docker Compose (`docker-compose.yml`, `docker-compose.cpu.yml`, `docker-compose.gpu.yml`).
- **Качество (`backend/evals/`, `backend/tests/eval/`):** честный Quality Flywheel — оцениваются реальные выходы пайплайна (precision/recall поручений, grounding, hallucination-free), а не сам датасет.

---

## 3. Команды и правила работы
- **Запуск тестов:** `pytest` в `backend/tests/` (включая интеграцию реестра).
- **Eval:** `python evals/run_regression_evals.py --self-test` (CI-safe) и `--predictions` для реальной оценки.
- **Скиллы:** перед изменениями в агентном слое или деплое сверяйся с `adk-agentic-standard`, `google-agents-cli-adk-code`, `google-agents-cli-eval`, `vps-deploy`.
- **Границы:**
  - Не коммить `.env`, реальные аудио/протоколы из `_Совещания/`, `uploads/`, `storage/` (включая `decisions.db`), `temp_protocols/`.
  - Не ломать контракты `TOOLS_REGISTRY`, Approval Gates и схему реестра (миграции — только аддитивно).
  - Любой новый пункт реестра, извлечённый моделью, обязан проходить локальную проверку `grounded` по стенограмме; неподтверждённые пункты не должны попадать в контрольный дайджест без подтверждения оператором.
