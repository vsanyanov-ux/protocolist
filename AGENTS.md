# 🎙️ AGENTS.md — Meeting Protocol Creator («Протоколист»)

Контекстный файл для AI-агентов при работе с проектом `Corporate/Protocolist`.

---

## 1. Назначение и стандарт
Корпоративная агентная система для генерации, аудита и экспорта протоколов совещаний по ГОСТ (DOCX) из аудио-, видео- и текстовых записей.  
Спроектирована по стандарту **Google ADK** и **AEBOP™**.

---

## 2. Стек и архитектура
- **Backend (`backend/`):** Python, FastAPI, Pydantic, `python-docx`, Langfuse v4 (OpenInference).
  - `backend/core/tools.py` — Pydantic-контракты инструментов, `TOOLS_REGISTRY`, `execute_tool_call()`.
  - `backend/core/adk_callbacks.py` — `before_tool_callback`, Approval Gates (`POST /approve/{file_id}`).
  - `backend/core/adk_runtime.py` — `SessionContext`, `MeetingState`, `ADKAgentRunner`.
  - `backend/providers/` — `local.py` (Faster-Whisper + Ollama `qwen2.5`/`qwen3.5`) и `yandex.py` (Yandex SpeechKit + YandexGPT).
- **Frontend (`frontend/`):** React / Vite.
- **Инфраструктура:** Docker Compose (`docker-compose.yml`, `docker-compose.cpu.yml`, `docker-compose.gpu.yml`).
- **Качество (`backend/tests/eval/`):** Quality Flywheel на `datasets/golden_protocols.json` (порог качества ≥ 95%).

---

## 3. Команды и правила работы
- **Запуск тестов:** `pytest` в `backend/tests/` (и eval-контур `backend/tests/eval/`).
- **Скиллы:** перед изменениями в агентном слое или деплое сверяйся с `adk-agentic-standard`, `google-agents-cli-adk-code`, `google-agents-cli-eval`, `vps-deploy`.
- **Границы:**
  - Не коммить `.env`, реальные аудио/протоколы из `_Совещания/`, `uploads/`, `storage/`, `temp_protocols/`.
  - Не ломать контракты `TOOLS_REGISTRY` и Approval Gates при правках рантайма.
