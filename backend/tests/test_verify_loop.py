"""Unit and integration tests for the verification self-correction loop in ADKAgentRunner."""

import asyncio
import os
import pytest

import core.tools as tools_module
from core.adk_runtime import (
    ADKAgentRunner,
    MeetingState,
    SessionContext,
    _build_revision_context,
    _needs_protocol_revision,
)
from core.decision_store import reset_decision_store


TRANSCRIPT = "Иванов: Нужно подготовить отчёт к 20 ноября."
GOOD_PROTOCOL = """## ОБЩАЯ ИНФОРМАЦИЯ
Тема: Тест
Дата: 05.03.2026

## ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ
| № | Поручение | Ответственный | Срок исполнения |
|---|-----------|---------------|------------------|
| 1 | Подготовить отчёт | Иванов | к 20.11 |
"""
BAD_PROTOCOL = """## ОБЩАЯ ИНФОРМАЦИЯ
Тема: Тест
Дата: 05.03.2026

## ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ
| № | Поручение | Ответственный | Срок исполнения |
|---|-----------|---------------|------------------|
| 1 | Купить ракету (галлюцинация) | Петров | завтра |
"""


class FakeStatusManager:
    def __init__(self):
        self.tasks = {}

    def update(self, file_id, data):
        self.tasks.setdefault(file_id, {}).update(data)


class ScriptedProvider:
    name = "scripted"
    model_name = "scripted-model"

    def __init__(self, responses):
        """responses: list of (protocol_text, verify_report, scores) per attempt."""
        self.responses = list(responses)
        self.create_calls = []
        self.verify_calls = []

    async def transcribe_audio(self, *args, **kwargs):
        return TRANSCRIPT

    async def refine_transcript(self, transcription, context=None, trace=None):
        return transcription

    async def create_protocol(self, transcription, status_updater=None, file_id=None,
                              trace=None, context=None):
        idx = min(len(self.create_calls), len(self.responses) - 1)
        self.create_calls.append({"context": context})
        text = self.responses[idx][0]
        return {"text": text, "latency_ms": 1, "input_tokens": 1, "output_tokens": 1, "messages": []}

    async def verify_protocol(self, transcription, protocol, trace=None, context=None):
        idx = min(len(self.verify_calls), len(self.responses) - 1)
        self.verify_calls.append({"protocol": protocol})
        _, report, scores = self.responses[idx]
        return {
            "verification_report": report,
            "scores": scores,
            "input_tokens": 1,
            "output_tokens": 1,
        }

    async def extract_structured(self, *args, **kwargs):
        return None


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VERIFY_MAX_RETRIES", "1")
    monkeypatch.setenv("VERIFY_MIN_SCORE", "4")
    os.makedirs("temp_protocols", exist_ok=True)
    reset_decision_store(str(tmp_path / "decisions.db"))
    monkeypatch.setattr(
        tools_module, "normalize_file",
        lambda file_path, file_id: {"type": "text", "path": file_path, "content": TRANSCRIPT},
    )
    return tmp_path


async def _run_pipeline(provider, file_id="loop-test", context=None):
    runner = ADKAgentRunner(
        ai_provider=provider,
        status_manager=FakeStatusManager(),
        gpu_lock=asyncio.Lock(),
        processing_semaphore=asyncio.Semaphore(1),
        global_pipeline_lock=asyncio.Lock(),
    )
    with open(f"{file_id}.txt", "w", encoding="utf-8") as f:
        f.write(TRANSCRIPT)
    state = MeetingState(
        file_id=file_id,
        filename=f"{file_id}.txt",
        local_path=f"{file_id}.txt",
        should_send_email=False,
    )
    return await runner.run(session=SessionContext(session_id=f"sess-{file_id}"), state=state, context=context)


def test_needs_protocol_revision_helpers():
    assert _needs_protocol_revision({}) is False
    assert _needs_protocol_revision({"flag": True}) is False
    assert _needs_protocol_revision({"completeness": 4, "accuracy": 5}) is False
    assert _needs_protocol_revision({"completeness": 5, "hallucinations": 3}, min_score=4.0) is True

    rev_ctx = _build_revision_context("Участники: Иванов", "Найдена галлюцинация", {"hallucinations": 2})
    assert "Участники: Иванов" in rev_ctx
    assert "Найдена галлюцинация" in rev_ctx
    assert "hallucinations: 2" in rev_ctx

    none_report_ctx = _build_revision_context(None, None, {"accuracy": 2})
    assert "Обнаружены неточности." in none_report_ctx


def test_no_retry_when_scores_are_good(isolated_env):
    provider = ScriptedProvider([
        (GOOD_PROTOCOL, "Всё точно", {"completeness": 5, "accuracy": 5, "hallucinations": 5}),
    ])
    state = asyncio.run(_run_pipeline(provider, "good"))

    assert len(provider.create_calls) == 1
    assert len(provider.verify_calls) == 1
    assert state.protocol_revisions == 0
    assert state.scores == {"completeness": 5, "accuracy": 5, "hallucinations": 5}


def test_retries_and_improves_on_low_score(isolated_env):
    provider = ScriptedProvider([
        (BAD_PROTOCOL, "Лишнее поручение про ракету", {"completeness": 4, "hallucinations": 2}),
        (GOOD_PROTOCOL, "Ошибки исправлены", {"completeness": 5, "hallucinations": 5}),
    ])
    state = asyncio.run(_run_pipeline(provider, "retry-ok", context="Проект Альфа"))

    assert len(provider.create_calls) == 2
    assert len(provider.verify_calls) == 2
    assert state.protocol_revisions == 1
    assert "Лишнее поручение про ракету" in provider.create_calls[1]["context"]
    assert "Проект Альфа" in provider.create_calls[1]["context"]
    assert "Подготовить отчёт" in state.protocol_markdown
    assert state.scores == {"completeness": 5, "hallucinations": 5}


def test_keeps_higher_scoring_attempt_if_retry_regresses(isolated_env):
    provider = ScriptedProvider([
        (GOOD_PROTOCOL, "Почти хорошо", {"completeness": 3, "hallucinations": 4}),
        (BAD_PROTOCOL, "Стало хуже", {"completeness": 1, "hallucinations": 1}),
    ])
    state = asyncio.run(_run_pipeline(provider, "no-regress"))

    assert len(provider.create_calls) == 2
    assert "Подготовить отчёт" in state.protocol_markdown
    assert state.scores == {"completeness": 3, "hallucinations": 4}


def test_respects_verify_max_retries_zero(isolated_env, monkeypatch):
    monkeypatch.setenv("VERIFY_MAX_RETRIES", "0")
    provider = ScriptedProvider([
        (BAD_PROTOCOL, "Плохо", {"hallucinations": 1}),
        (GOOD_PROTOCOL, "Хорошо", {"hallucinations": 5}),
    ])
    state = asyncio.run(_run_pipeline(provider, "disabled"))

    assert len(provider.create_calls) == 1
    assert state.protocol_revisions == 0


def test_retry_failure_keeps_retained_candidate(isolated_env):
    class FailingRetryProvider(ScriptedProvider):
        async def create_protocol(self, transcription, status_updater=None, file_id=None,
                                  trace=None, context=None):
            if len(self.create_calls) >= 1:
                raise RuntimeError("Transient LLM outage on retry")
            return await super().create_protocol(
                transcription, status_updater=status_updater, file_id=file_id,
                trace=trace, context=context,
            )

    provider = FailingRetryProvider([
        (GOOD_PROTOCOL, None, {"completeness": 3}),
    ])
    state = asyncio.run(_run_pipeline(provider, "retry-fails"))

    assert state.status == "completed"
    assert "Подготовить отчёт" in state.protocol_markdown
    assert state.scores == {"completeness": 3}
    assert state.protocol_revisions == 0
    assert state.docx_path and os.path.exists(state.docx_path)
