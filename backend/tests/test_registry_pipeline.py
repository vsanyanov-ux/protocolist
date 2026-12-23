"""Integration tests for the ADK pipeline with the decision registry.

Covers the full cognitive loop with a fake provider: transcription -> memory
retrieval -> protocol -> extraction -> execution section -> DOCX -> registry.
"""

import asyncio
import os

import pytest

import core.tools as tools_module
from core.adk_runtime import ADKAgentRunner, MeetingState, SessionContext
from core.decision_store import reset_decision_store
from core.tools import TOOLS_REGISTRY, execute_tool_call

TRANSCRIPT = (
    "Иванов: Коллеги, согласовываем бюджет на 4 квартал. Петров, вам на серверы "
    "выделяем 3.5 миллиона рублей. Срок закупки — до 15 ноября. "
    "Петров: Принято, я подготовлю спецификацию к 25 октября. "
    "Сидорова: Нам на обучение персонала нужно 800 тысяч. "
    "Иванов: Согласовано, Сидорова оформляет заявку до конца недели."
)

PROTOCOL = """## ОБЩАЯ ИНФОРМАЦИЯ
Организация: АО «ЦНИИТМАШ»
Тема: Согласование бюджета на Q4
Дата: 05.03.2026

## УЧАСТНИКИ
Иванов И.И. — генеральный директор
Петров П.П. — CTO
Сидорова А.А. — HR-директор

## ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ
| № | Поручение | Ответственный | Срок исполнения |
|---|-----------|---------------|------------------|
| 1 | Подготовить спецификацию на серверы | Петров | к 25.10 |
| 2 | Оформить заявку на обучение персонала | Сидорова | до конца недели |

## ХОД ОБСУЖДЕНИЯ
Обсудили бюджет на 4 квартал.

## НЕРЕШЕННЫЕ ВОПРОСЫ
Не выявлено
"""


class FakeProvider:
    name = "fake"
    model_name = "fake-model"

    def __init__(self, extract_payload=None, extract_error=False):
        self.extract_payload = extract_payload
        self.extract_error = extract_error
        self.calls = []

    async def transcribe_audio(self, audio_path, file_id, status_updater=None,
                               trace=None, initial_prompt=None):
        return TRANSCRIPT

    async def refine_transcript(self, transcription, context=None, trace=None):
        return transcription

    async def create_protocol(self, transcription, status_updater=None, file_id=None,
                              trace=None, context=None):
        self.calls.append(("create_protocol", context))
        return {"text": PROTOCOL, "latency_ms": 1, "input_tokens": 1,
                "output_tokens": 1, "messages": []}

    async def verify_protocol(self, transcription, protocol, trace=None, context=None):
        return {"verification_report": "ok", "scores": {"accuracy": 5},
                "input_tokens": 1, "output_tokens": 1}

    async def extract_structured(self, transcription, protocol, context=None, trace=None):
        if self.extract_error:
            raise RuntimeError("LLM extraction is offline")
        return self.extract_payload

    async def cleanup(self):
        return None


class FakeStatusManager:
    def __init__(self):
        self.tasks = {}

    def update(self, file_id, data):
        self.tasks.setdefault(file_id, {}).update(data)

    def get(self, file_id):
        return self.tasks.get(file_id, {})


@pytest.fixture
def registry(tmp_path):
    return reset_decision_store(str(tmp_path / "decisions.db"))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Isolate relative paths (temp_protocols/) inside the test directory."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("temp_protocols", exist_ok=True)
    monkeypatch.setattr(
        tools_module, "normalize_file",
        lambda file_path, file_id: {"type": "text", "path": file_path, "content": TRANSCRIPT},
    )
    return tmp_path


def make_runner(provider):
    return ADKAgentRunner(
        ai_provider=provider,
        status_manager=FakeStatusManager(),
        gpu_lock=asyncio.Lock(),
        processing_semaphore=asyncio.Semaphore(1),
        global_pipeline_lock=asyncio.Lock(),
    )


async def run_once(provider, file_id, transcript=TRANSCRIPT, context=None):
    runner = make_runner(provider)
    # before_tool_callback pre-flights the file on disk.
    with open(f"{file_id}.txt", "w", encoding="utf-8") as handle:
        handle.write(transcript)
    state = MeetingState(file_id=file_id, filename=f"{file_id}.txt",
                         local_path=f"{file_id}.txt", recipient_email=None,
                         should_send_email=False)
    session = SessionContext(session_id=f"session-{file_id}")
    return await runner.run(session=session, state=state, context=context)


class TestToolContracts:
    def test_registry_tools_registered(self):
        for tool in ("extract_decisions", "save_meeting_registry", "retrieve_prior_context"):
            assert tool in TOOLS_REGISTRY
            assert TOOLS_REGISTRY[tool]["schema"] is not None


class TestPipeline:
    def test_full_run_populates_registry(self, workspace, registry):
        provider = FakeProvider()
        state = asyncio.run(run_once(provider, "meeting-1"))

        assert state.status == "completed"
        assert state.registry_saved is True
        assert state.registry_error is None
        assert state.decisions, "decisions must be extracted"
        assert len(state.action_items) == 2
        assert state.action_items[0]["grounded"] is True
        assert state.action_items[0]["assignee_key"] == "петров"
        # Deadlines must be anchored to the meeting date (05.03.2026 -> 25.10.2026),
        # not to the processing date (which would roll them to the next year).
        assert state.meeting_date == "2026-03-05"
        assert state.action_items[0]["deadline_date"] == "2026-10-25"
        assert state.docx_path and os.path.exists(state.docx_path)
        # No history yet -> no execution-control section
        assert "ХОД ИСПОЛНЕНИЯ" not in state.protocol_markdown
        assert state.prior_context is None

        meeting = registry.get_meeting("meeting-1")
        assert meeting["title"] == "Согласование бюджета на Q4"
        assert meeting["organization"] == "АО «ЦНИИТМАШ»"
        assert "Петров" in (meeting["participants"] or "")
        assert len(meeting["action_items"]) == 2
        # Extraction is proposed until a human confirms it.
        assert {i["status"] for i in meeting["action_items"]} == {"proposed"}

    def test_second_meeting_uses_memory(self, workspace, registry):
        asyncio.run(run_once(FakeProvider(), "meeting-1"))
        ids = [item["id"] for item in registry.list_action_items(meeting_id="meeting-1")]
        registry.confirm_items(ids)

        state = asyncio.run(run_once(FakeProvider(), "meeting-2"))
        assert state.prior_context
        assert "ПАМЯТЬ ПРЕДЫДУЩИХ СОВЕЩАНИЙ" in state.prior_context
        assert state.prior_meetings
        assert "ХОД ИСПОЛНЕНИЯ РАНЕЕ ПРИНЯТЫХ РЕШЕНИЙ" in state.protocol_markdown
        assert "Подготовить спецификацию на серверы" in state.protocol_markdown
        assert registry.get_meeting("meeting-2") is not None
        assert registry.get_meeting("meeting-1") is not None

    def test_protocol_context_injected_into_prompt(self, workspace, registry):
        asyncio.run(run_once(FakeProvider(), "meeting-1"))
        provider = FakeProvider()
        asyncio.run(run_once(provider, "meeting-2", context="Участники: Петров"))
        create_call = next(call for call in provider.calls if call[0] == "create_protocol")
        assert "ПАМЯТЬ ПРЕДЫДУЩИХ СОВЕЩАНИЙ" in create_call[1]

    def test_llm_payload_is_merged(self, workspace, registry):
        payload = {
            "decisions": [{"text": "Выделить 3.5 млн рублей на закупку серверов"}],
            "action_items": [
                {"task": "Подготовить спецификацию на серверы", "assignee": "Петров",
                 "deadline": "25.10"},
                {"task": "Согласовать бюджет с финансовым блоком", "assignee": "Иванов",
                 "deadline": "Не указан"},
            ],
        }
        state = asyncio.run(run_once(FakeProvider(extract_payload=payload), "meeting-1"))
        tasks = [item["task"] for item in state.action_items]
        assert any("спецификацию" in t for t in tasks)
        assert any("финансовым блоком" in t for t in tasks)
        # The invented item is not grounded by the transcript.
        invented = next(i for i in state.action_items if "финансовым блоком" in i["task"])
        assert invented["grounded"] is False

    def test_llm_failure_falls_back_to_parser(self, workspace, registry):
        state = asyncio.run(run_once(FakeProvider(extract_error=True), "meeting-1"))
        assert state.status == "completed"
        assert state.registry_saved is True
        assert len(state.action_items) == 2

    def test_registry_failure_does_not_break_protocol(self, workspace, registry, monkeypatch):
        def broken_store():
            raise RuntimeError("database is locked")

        monkeypatch.setattr(tools_module, "get_decision_store", broken_store)
        state = asyncio.run(run_once(FakeProvider(), "meeting-1"))
        assert state.status == "completed"
        assert state.registry_saved is False
        assert state.registry_error
        assert state.docx_path and os.path.exists(state.docx_path)


class TestToolLayer:
    def test_extract_decisions_tool_deterministic(self, registry):
        result = asyncio.run(execute_tool_call(
            "extract_decisions",
            {"transcription": TRANSCRIPT, "protocol": PROTOCOL},
            session_id="s1",
        ))
        data = result["data"]
        assert len(data["action_items"]) == 2
        assert data["stats"]["action_items"] == 2
        assert data["method"] == "table"

    def test_save_and_retrieve_via_tools(self, registry):
        extracted = asyncio.run(execute_tool_call(
            "extract_decisions",
            {"transcription": TRANSCRIPT, "protocol": PROTOCOL, "meeting_date": "2026-03-05"},
            session_id="s1",
        ))["data"]

        saved = asyncio.run(execute_tool_call(
            "save_meeting_registry",
            {
                "file_id": "m1",
                "meeting_date": "2026-03-05",
                "title": "Бюджет Q4",
                "participants": "Иванов, Петров",
                "decisions": extracted["decisions"],
                "action_items": extracted["action_items"],
            },
            session_id="s1",
        ))["data"]
        assert saved["action_items"] == 2
        registry.confirm_items([item["id"] for item in registry.list_action_items(meeting_id="m1")])

        prior = asyncio.run(execute_tool_call(
            "retrieve_prior_context",
            {"transcription": TRANSCRIPT, "context": "Петров", "file_id": "m2"},
            session_id="s1",
        ))["data"]
        assert prior["has_context"] is True
        assert "ПАМЯТЬ ПРЕДЫДУЩИХ СОВЕЩАНИЙ" in prior["block"]
        assert prior["execution_section"]
