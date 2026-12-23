"""Unit tests for meeting memory (continuity context + execution section)."""

from datetime import date, timedelta

import pytest

from core.decision_store import DecisionStore
from core.decisions import ActionItemDraft, DecisionDraft, StructuredArtifact
from core.memory import EXECUTION_SECTION_TITLE, MeetingMemory


@pytest.fixture
def store(tmp_path):
    return DecisionStore(db_path=str(tmp_path / "decisions.db"))


@pytest.fixture
def memory(store):
    return MeetingMemory(store=store)


def seed(store, *, meeting_id="m1", title="Бюджет Q4", topic="Закупка серверов",
         participants="Иванов, Петров", meeting_date="2026-03-05",
         deadline="2026-10-25", status_proposed=True):
    artifact = StructuredArtifact(
        method="table",
        decisions=[DecisionDraft(text="Выделить 3.5 млн рублей на закупку серверов", grounded=True)],
        action_items=[
            ActionItemDraft(
                task="Подготовить спецификацию на серверы",
                assignee="Петров",
                assignee_key="петров",
                deadline_raw="к 25.10",
                deadline_date=deadline,
                grounded=True,
            ),
        ],
    )
    store.save_artifact(
        meeting_id, artifact, title=title, meeting_date=meeting_date,
        topic=topic, participants=participants,
    )
    if not status_proposed:
        for item in store.list_action_items(meeting_id=meeting_id):
            store.confirm_items([item["id"]])
    return store


class TestPriorContext:
    def test_no_history_gives_empty_context(self, memory):
        prior = memory.build_prior_context(transcription="Бюджет и серверы", context="Петров")
        assert prior.block == ""
        assert prior.has_items is False
        assert prior.to_dict()["related_meeting_ids"] == []

    def test_related_meeting_injected(self, store, memory):
        seed(store)
        prior = memory.build_prior_context(
            transcription="Обсуждаем бюджет и закупку серверов для ЦНИИТМАШ",
            context="Участники: Иванов, Петров",
            exclude_meeting_id="m2",
        )
        assert "ПАМЯТЬ ПРЕДЫДУЩИХ СОВЕЩАНИЙ" in prior.block
        assert "Закупка серверов" in prior.block or "Бюджет Q4" in prior.block
        assert "Подготовить спецификацию на серверы" in prior.block
        assert prior.has_items is True
        assert prior.items[0]["assignee_key"] == "петров"

    def test_current_meeting_excluded(self, store, memory):
        seed(store, meeting_id="m1")
        prior = memory.build_prior_context(
            transcription="бюджет закупка серверов", context="Петров",
            exclude_meeting_id="m1",
        )
        assert prior.related == []
        assert prior.block == ""

    def test_block_is_truncated(self, store, memory):
        for i in range(4):
            seed(store, meeting_id=f"m{i}", title=f"Бюджет Q4 #{i}", participants="Иванов, Петров")
        prior = memory.build_prior_context(
            transcription="бюджет закупка серверов", context="Иванов, Петров", max_chars=400,
        )
        assert len(prior.block) <= 430
        assert "сокращено" in prior.block

    def test_status_rendered(self, store, memory):
        future = (date.today() + timedelta(days=30)).isoformat()
        seed(store, deadline=future, status_proposed=False)
        prior = memory.build_prior_context(
            transcription="бюджет закупка серверов", context="Петров",
        )
        assert "в работе" in prior.block


class TestExecutionSection:
    def test_no_items_no_section(self, memory):
        from core.memory import PriorContext

        assert memory.build_execution_section(PriorContext()) == ""

    def test_section_structure(self, store, memory):
        seed(store, status_proposed=False)
        prior = memory.build_prior_context(transcription="бюджет закупка серверов", context="Петров")
        section = memory.build_execution_section(prior)

        assert section.startswith(f"## {EXECUTION_SECTION_TITLE}")
        assert "| № | Поручение | Ответственный | Срок / статус |" in section
        assert "Подготовить спецификацию на серверы" in section
        assert "Петров" in section
        # 4 columns, as required by the ГОСТ DOCX table renderer
        for line in section.splitlines():
            if line.startswith("|"):
                assert len(line.split("|")[1:-1]) == 4

    def test_overdue_status_prioritized(self, store, memory):
        yesterday = (date.today() - timedelta(days=3)).isoformat()
        seed(store, deadline=yesterday, status_proposed=False)
        prior = memory.build_prior_context(transcription="бюджет закупка серверов", context="Петров")
        section = memory.build_execution_section(prior)
        assert "просрочено на 3 дн." in section

    def test_done_item_rendered_last(self, store, memory):
        seed(store, status_proposed=False)
        item_id = store.list_action_items(meeting_id="m1")[0]["id"]
        store.update_item_status(item_id, "done")
        prior = memory.build_prior_context(transcription="бюджет закупка серверов", context="Петров")
        section = memory.build_execution_section(prior)
        assert "выполнено" in section

    def test_row_limit(self, store, memory):
        artifact = StructuredArtifact(
            action_items=[
                ActionItemDraft(task=f"Задача номер {i}", assignee="Петров", assignee_key="петров",
                                deadline_date="2026-12-31")
                for i in range(20)
            ]
        )
        store.save_artifact("m1", artifact, title="Бюджет Q4", meeting_date="2026-03-05",
                            topic="серверы", participants="Петров")
        store.confirm_items([item["id"] for item in store.list_action_items(meeting_id="m1")])
        prior = memory.build_prior_context(transcription="бюджет серверы", context="Петров")
        section = memory.build_execution_section(prior, max_rows=5)
        data_rows = [line for line in section.splitlines() if line.startswith("|")][2:]
        assert len(data_rows) == 5

    def test_cell_sanitization(self, store, memory):
        artifact = StructuredArtifact(
            action_items=[ActionItemDraft(task="Согласовать | бюджет\nна квартал", assignee="Петров",
                                          assignee_key="петров")]
        )
        store.save_artifact("m1", artifact, title="Бюджет Q4", meeting_date="2026-03-05",
                            participants="Петров")
        store.confirm_items([item["id"] for item in store.list_action_items(meeting_id="m1")])
        prior = memory.build_prior_context(transcription="бюджет", context="Петров")
        section = memory.build_execution_section(prior)
        assert "Согласовать / бюджет на квартал" in section
        for line in section.splitlines():
            if line.startswith("|"):
                assert len(line.split("|")[1:-1]) == 4


class TestMemorySummary:
    def test_summary_list(self, store, memory):
        seed(store)
        prior = memory.build_prior_context(transcription="бюджет серверы", context="Петров")
        summary = memory.build_meeting_memory_summary(prior)
        assert summary[0]["meeting_id"] == "m1"
        assert summary[0]["score"] > 0
