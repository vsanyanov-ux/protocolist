"""Unit tests for the SQLite decision registry."""

from datetime import date, timedelta

import pytest

from core.decision_store import DecisionStore
from core.decisions import ActionItemDraft, DecisionDraft, StructuredArtifact

MEETING_DATE = "2026-03-05"


@pytest.fixture
def store(tmp_path):
    return DecisionStore(db_path=str(tmp_path / "decisions.db"))


def make_artifact(deadline="25.10") -> StructuredArtifact:
    return StructuredArtifact(
        method="table",
        decisions=[DecisionDraft(text="Выделить 3.5 млн рублей на серверы", grounded=True)],
        action_items=[
            ActionItemDraft(
                task="Подготовить спецификацию на серверы",
                assignee="Петров П.П.",
                assignee_key="петров",
                deadline_raw=deadline,
                deadline_date="2026-10-25",
                grounded=True,
            ),
            ActionItemDraft(
                task="Оформить заявку на обучение",
                assignee="Сидорова",
                assignee_key="сидорова",
                deadline_raw="Не указан",
                deadline_date=None,
                grounded=False,
            ),
        ],
    )


class TestSaveAndRead:
    def test_save_artifact(self, store):
        result = store.save_artifact(
            meeting_id="m1", artifact=make_artifact(), title="Бюджет Q4",
            meeting_date=MEETING_DATE, organization="АО ЦНИИТМАШ",
        )
        assert result == {"meetings": 1, "decisions": 1, "action_items": 2}

        meeting = store.get_meeting("m1")
        assert meeting["title"] == "Бюджет Q4"
        assert len(meeting["decisions"]) == 1
        assert len(meeting["action_items"]) == 2
        assert meeting["action_items"][0]["status"] == "proposed"

    def test_list_and_filters(self, store):
        store.save_artifact("m1", make_artifact(), title="Бюджет", meeting_date=MEETING_DATE)
        store.save_artifact("m2", make_artifact("до 15 ноября"), title="Закупки", meeting_date=MEETING_DATE)

        assert len(store.list_decisions()) == 2
        assert len(store.list_action_items()) == 4
        assert len(store.list_action_items(meeting_id="m1")) == 2
        assert len(store.list_action_items(assignee="Петров")) == 2
        assert len(store.list_action_items(status="proposed")) == 4
        assert store.list_action_items(status="done") == []

    def test_invalid_status_filter(self, store):
        with pytest.raises(ValueError):
            store.list_action_items(status="whatever")

    def test_unknown_meeting(self, store):
        assert store.get_meeting("nope") is None


class TestStatusLifecycle:
    def test_confirm_then_done(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        items = store.list_action_items(meeting_id="m1")
        item_id = items[0]["id"]

        assert store.confirm_items([item_id])["confirmed"] == 1
        assert store.get_item(item_id)["status"] == "open"
        # repeated confirmation is a no-op
        assert store.confirm_items([item_id])["confirmed"] == 0

        updated = store.update_item_status(item_id, "done", note="Спецификация согласована")
        assert updated["status"] == "done"
        assert updated["close_note"] == "Спецификация согласована"

        events = store.get_events(item_id)
        event_names = [e["event"] for e in events]
        assert "confirmed" in event_names
        assert "status:open->done" in event_names

    def test_invalid_transition_status(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        item_id = store.list_action_items(meeting_id="m1")[0]["id"]
        with pytest.raises(ValueError):
            store.update_item_status(item_id, "archived")

    def test_unknown_item(self, store):
        assert store.update_item_status("missing", "done") is None
        assert store.get_item("missing") is None
        assert store.delete_item("missing") is False

    def test_manual_item(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        item = store.add_manual_item("m1", "Согласовать смету", "Иванов", "через 5 дней")
        assert item["source"] == "manual"
        assert item["status"] == "open"
        expected = (date.today() + timedelta(days=5)).isoformat()
        assert item["deadline_date"] == expected
        assert len(store.list_action_items(meeting_id="m1")) == 3


class TestOverdue:
    def test_overdue_is_computed(self, store):
        yesterday = (date.today() - timedelta(days=2)).isoformat()
        artifact = StructuredArtifact(
            method="table",
            action_items=[ActionItemDraft(
                task="Просроченная задача", assignee="Петров", assignee_key="петров",
                deadline_raw="вчера", deadline_date=yesterday, grounded=True,
            )],
        )
        store.save_artifact("m1", artifact, meeting_date=MEETING_DATE)
        item_id = store.list_action_items(meeting_id="m1")[0]["id"]
        store.confirm_items([item_id])

        overdue = store.list_action_items(overdue=True)
        assert len(overdue) == 1
        assert overdue[0]["overdue"] is True
        assert overdue[0]["days_overdue"] == 2
        assert store.list_action_items(overdue=False) == []

        # Closed items never count as overdue.
        store.update_item_status(item_id, "done")
        assert store.list_action_items(overdue=True) == []

    def test_proposed_items_stay_out_of_control_digest(self, store):
        """Unconfirmed model suggestions must not reach the actionable digest."""
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        artifact = StructuredArtifact(
            action_items=[ActionItemDraft(task="Задача", deadline_date=yesterday, deadline_raw="вчера")],
        )
        store.save_artifact("m1", artifact, meeting_date=MEETING_DATE)
        # List-level filter still reports the raw property of the item...
        assert len(store.list_action_items(overdue=True)) == 1
        # ...but the control loop only acts on confirmed items.
        digest = store.digest()
        assert digest["counts"]["overdue"] == 0
        assert digest["counts"]["due_soon"] == 0
        assert digest["counts"]["unconfirmed"] == 1
        assert store.stats()["overdue"] == 0

        item_id = store.list_action_items(meeting_id="m1")[0]["id"]
        store.confirm_items([item_id])
        assert store.digest()["counts"]["overdue"] == 1
        assert store.stats()["overdue"] == 1


class TestIdempotency:
    def test_resave_keeps_human_status(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        item_id = store.list_action_items(meeting_id="m1")[0]["id"]
        store.confirm_items([item_id])
        store.update_item_status(item_id, "done", note="готово")

        # Re-running the same meeting must not resurrect the item as proposed.
        store.save_artifact("m1", make_artifact("до 20.10"), meeting_date=MEETING_DATE)
        refreshed = store.get_item(item_id)
        assert refreshed["status"] == "done"
        assert refreshed["deadline_raw"] == "до 20.10"
        assert len(store.list_action_items(meeting_id="m1")) == 2

    def test_removed_proposed_item_is_deleted(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        reduced = StructuredArtifact(action_items=[make_artifact().action_items[0]])
        store.save_artifact("m1", reduced, meeting_date=MEETING_DATE)
        assert len(store.list_action_items(meeting_id="m1")) == 1

    def test_confirmed_item_survives_removal(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        items = store.list_action_items(meeting_id="m1")
        keep, confirmed = items[0], items[1]
        store.confirm_items([confirmed["id"]])
        reduced = StructuredArtifact(action_items=[make_artifact().action_items[0]])
        store.save_artifact("m1", reduced, meeting_date=MEETING_DATE)
        ids = {item["id"] for item in store.list_action_items(meeting_id="m1")}
        assert confirmed["id"] in ids

    def test_stale_decisions_are_removed_on_resave(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        assert len(store.list_decisions(meeting_id="m1")) == 1

        revised = StructuredArtifact(
            decisions=[DecisionDraft(text="Согласовать бюджет на серверы до конца квартала", grounded=True)],
            action_items=make_artifact().action_items,
        )
        store.save_artifact("m1", revised, meeting_date=MEETING_DATE)

        decisions = store.list_decisions(meeting_id="m1")
        assert len(decisions) == 1
        assert "Согласовать бюджет" in decisions[0]["text"]
        # The superseded decision must not leak into future meeting memory.
        assert all("3.5 млн" not in d["text"] for d in decisions)


class TestDigestAndStats:
    def test_digest_structure(self, store):
        store.save_artifact("m1", make_artifact(), title="Бюджет", meeting_date=MEETING_DATE)
        # Proposed items are not part of the actionable control loop yet.
        digest = store.digest(today="2026-10-01")
        assert digest["today"] == "2026-10-01"
        assert digest["counts"] == {"overdue": 0, "due_soon": 0, "open": 0, "unconfirmed": 2}
        assert digest["recent_meetings"][0]["id"] == "m1"

        for item in store.list_action_items(meeting_id="m1"):
            store.confirm_items([item["id"]])

        # 2026-10-21 -> 2026-10-25 falls into the 7-day horizon.
        near = store.digest(today="2026-10-21")
        assert near["counts"]["due_soon"] == 1
        assert near["due_soon"][0]["deadline_date"] == "2026-10-25"

    def test_digest_overdue(self, store):
        store.save_artifact("m1", make_artifact(), title="Бюджет", meeting_date=MEETING_DATE)
        for item in store.list_action_items(meeting_id="m1"):
            store.confirm_items([item["id"]])
        digest = store.digest(today="2026-11-10")
        assert digest["counts"]["overdue"] == 1
        assert digest["overdue"][0]["assignee_key"] == "петров"
        assert digest["counts"]["open"] == 2
        assert digest["by_assignee"][0]["overdue"] == 1

    def test_digest_assignee_load_after_confirmation(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        for item in store.list_action_items(meeting_id="m1"):
            store.confirm_items([item["id"]])
        digest = store.digest(today="2026-11-10")
        assert digest["counts"]["open"] == 2
        petrov = next(b for b in digest["by_assignee"] if b["assignee_key"] == "петров")
        assert petrov["open"] == 1
        assert petrov["overdue"] == 1

    def test_stats(self, store):
        store.save_artifact("m1", make_artifact(), meeting_date=MEETING_DATE)
        stats = store.stats()
        assert stats["meetings"] == 1
        assert stats["decisions"] == 1
        assert stats["action_items"] == 2
        assert stats["by_status"]["proposed"] == 2
        assert stats["grounded_items"] == 1
        assert stats["grounding_rate"] == 50.0


class TestSearchAndRetrieval:
    def test_search(self, store):
        store.save_artifact("m1", make_artifact(), title="Бюджет Q4", meeting_date=MEETING_DATE)
        found = store.search("серверы")
        assert len(found["decisions"]) == 1
        assert len(found["action_items"]) == 1
        assert store.search("")["decisions"] == []

    def test_find_related_meetings(self, store):
        store.save_artifact(
            "m1", make_artifact(), title="Бюджет Q4", topic="Закупка серверов",
            participants="Иванов, Петров", meeting_date="2026-03-05",
        )
        store.save_artifact(
            "m2", make_artifact(), title="Обучение персонала", topic="HR бюджет",
            participants="Сидорова", meeting_date="2026-02-01",
        )
        related = store.find_related_meetings(
            text="бюджет закупка серверов", participants="Петров", limit=3
        )
        assert related
        assert related[0]["meeting"]["id"] == "m1"
        assert related[0]["score"] > 0
        assert related[0]["action_items"]

    def test_find_related_excludes_current(self, store):
        store.save_artifact("m1", make_artifact(), title="Бюджет Q4", participants="Петров")
        related = store.find_related_meetings(text="бюджет", participants="Петров", exclude_meeting_id="m1")
        assert related == []

    def test_find_related_empty_query(self, store):
        assert store.find_related_meetings(text="", participants="") == []
