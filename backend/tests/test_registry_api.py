"""Integration tests: registry API endpoints."""

import pytest
from fastapi.testclient import TestClient

from core.decision_store import reset_decision_store
from core.decisions import ActionItemDraft, DecisionDraft, StructuredArtifact
from main import app

MEETING_DATE = "2026-03-05"


@pytest.fixture
def store(tmp_path):
    """Each test gets an isolated registry database."""
    return reset_decision_store(str(tmp_path / "decisions.db"))


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def seed(store, meeting_id="m1", title="Бюджет Q4"):
    artifact = StructuredArtifact(
        method="table",
        decisions=[DecisionDraft(text="Выделить 3.5 млн рублей на серверы", grounded=True)],
        action_items=[
            ActionItemDraft(
                task="Подготовить спецификацию", assignee="Петров", assignee_key="петров",
                deadline_raw="к 25.10", deadline_date="2026-10-25", grounded=True,
            ),
            ActionItemDraft(
                task="Оформить заявку на обучение", assignee="Сидорова", assignee_key="сидорова",
                deadline_raw="Не указан", grounded=False,
            ),
        ],
    )
    store.save_artifact(
        meeting_id, artifact, title=title, meeting_date=MEETING_DATE,
        organization="АО ЦНИИТМАШ", topic=title, participants="Иванов, Петров",
    )
    return store


class TestReadEndpoints:
    def test_empty_registry(self, store, client):
        assert client.get("/registry/stats").json()["meetings"] == 0
        assert client.get("/action-items").json() == {"action_items": [], "count": 0}
        assert client.get("/meetings").json()["count"] == 0

    def test_meetings(self, store, client):
        seed(store)
        payload = client.get("/meetings").json()
        assert payload["count"] == 1
        assert payload["meetings"][0]["title"] == "Бюджет Q4"

        detail = client.get("/meetings/m1").json()
        assert len(detail["decisions"]) == 1
        assert len(detail["action_items"]) == 2

        assert client.get("/meetings/unknown").status_code == 404

    def test_decisions(self, store, client):
        seed(store)
        assert client.get("/decisions").json()["count"] == 1
        assert client.get("/decisions", params={"q": "серверы"}).json()["count"] == 1
        assert client.get("/decisions", params={"q": "отпуск"}).json()["count"] == 0

    def test_action_items_filters(self, store, client):
        seed(store)
        assert client.get("/action-items").json()["count"] == 2
        assert client.get("/action-items", params={"assignee": "Петров"}).json()["count"] == 1
        assert client.get("/action-items", params={"status": "proposed"}).json()["count"] == 2
        # 2026-10-25 deadline is already in the past -> overdue, the other has no deadline.
        assert client.get("/action-items", params={"overdue": "true"}).json()["count"] == 1
        assert client.get("/action-items", params={"overdue": "false"}).json()["count"] == 1
        assert client.get("/action-items", params={"status": "bogus"}).status_code == 422

    def test_action_item_detail_events(self, store, client):
        seed(store)
        item_id = client.get("/action-items").json()["action_items"][0]["id"]
        payload = client.get(f"/action-items/{item_id}").json()
        assert payload["action_item"]["id"] == item_id
        assert [e["event"] for e in payload["events"]] == ["created"]
        assert client.get("/action-items/unknown").status_code == 404


class TestWriteEndpoints:
    def test_confirm_then_complete(self, store, client):
        seed(store)
        item_id = client.get("/action-items").json()["action_items"][0]["id"]

        response = client.post("/action-items/confirm", json={"item_ids": [item_id]})
        assert response.json()["confirmed"] == 1

        response = client.post(
            f"/action-items/{item_id}/status",
            json={"status": "done", "note": "Согласовано"},
        )
        item = response.json()["action_item"]
        assert item["status"] == "done"
        assert item["close_note"] == "Согласовано"

        assert client.post("/action-items/confirm", json={"item_ids": []}).status_code == 400
        assert client.post("/action-items/confirm", json={"item_ids": ["nope"]}).json()["confirmed"] == 0
        assert client.post(
            "/action-items/unknown/status", json={"status": "done"}
        ).status_code == 404
        assert client.post(
            f"/action-items/{item_id}/status", json={"status": "unknown"}
        ).status_code == 422

    def test_manual_item_and_delete(self, store, client):
        seed(store)
        response = client.post("/action-items", json={
            "meeting_id": "m1", "task": "Согласовать смету", "assignee": "Иванов",
            "deadline": "через 3 дня",
        })
        item = response.json()["action_item"]
        assert item["source"] == "manual"
        assert item["status"] == "open"

        assert client.delete(f"/action-items/{item['id']}").status_code == 200
        assert client.delete("/action-items/unknown").status_code == 404

    def test_manual_item_creates_missing_meeting(self, store, client):
        response = client.post("/action-items", json={
            "meeting_id": "adhoc", "task": "Позвонить клиенту",
        })
        assert response.status_code == 200
        assert client.get("/meetings/adhoc").status_code == 200


class TestControlLoop:
    def test_digest(self, store, client):
        seed(store)
        digest = client.get("/digest", params={"due_soon_days": 7}).json()
        assert set(digest["counts"]) == {"overdue", "due_soon", "open", "unconfirmed"}
        assert digest["counts"]["unconfirmed"] == 2

    def test_memory_search(self, store, client):
        seed(store)
        found = client.get("/memory/search", params={"q": "серверы"}).json()
        assert len(found["decisions"]) == 1
        assert client.get("/memory/search", params={"q": "x"}).status_code == 422

    def test_related_meetings(self, store, client):
        seed(store, "m1", "Бюджет Q4")
        seed(store, "m2", "Закупка серверов")
        payload = client.get("/memory/related", params={"file_id": "m2"}).json()
        assert isinstance(payload["related_meetings"], list)
        assert "execution_section" in payload
        assert client.get("/memory/related", params={"file_id": "nope"}).status_code == 404

    def test_export_csv(self, store, client):
        seed(store)
        response = client.get("/registry/export.xlsx", params={"format": "csv"})
        assert response.status_code == 200
        assert "text/csv" in response.headers["content-type"]
        body = response.content.decode("utf-8-sig")
        assert "Подготовить спецификацию" in body
        assert "Совещание;Дата;Поручение" in body

    def test_export_xlsx_or_csv_fallback(self, store, client):
        seed(store)
        response = client.get("/registry/export.xlsx")
        assert response.status_code == 200
        assert response.headers["content-disposition"].startswith("attachment;")
        assert response.content
        assert client.get("/registry/export.xlsx", params={"format": "pdf"}).status_code == 422

    def test_export_neutralizes_formula_prefixes(self, store, client):
        artifact = StructuredArtifact(
            action_items=[ActionItemDraft(
                task='=HYPERLINK("http://evil.example","клик")',
                assignee="+Петров",
                assignee_key="петров",
                deadline_raw="к 25.10",
                grounded=True,
            )],
        )
        store.save_artifact("m1", artifact, title="Бюджет Q4", meeting_date=MEETING_DATE)

        response = client.get("/registry/export.xlsx", params={"format": "csv"})
        body = response.content.decode("utf-8-sig")
        assert "'=HYPERLINK" in body
        assert "'+Петров" in body
        # No cell may start with a raw formula character.
        assert "\n=HYPERLINK" not in body
        assert "\n+Петров" not in body

    def test_stats_after_updates(self, store, client):
        seed(store)
        stats = client.get("/registry/stats").json()
        assert stats["meetings"] == 1
        assert stats["action_items"] == 2
        assert stats["grounded_items"] == 1
        assert stats["grounding_rate"] == 50.0
