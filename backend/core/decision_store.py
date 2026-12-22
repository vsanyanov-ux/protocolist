"""
Persistent decision registry ("реестр решений") for Protocolist.

Stores meetings, decisions and action items in SQLite so that the product
remembers *what was decided* between meetings instead of returning a one-off
DOCX. Everything is stdlib + sqlite3: the registry works fully offline, which
matches the project's local-first deployment mode.

Design notes
------------
* ``meetings.id`` equals the pipeline ``file_id`` — the natural join key that
  already exists in ``storage/status.db``.
* Action items get **deterministic ids** (hash of meeting + task + assignee) so
  that re-running the same meeting updates text/deadline without losing the
  operator's status ("done"/"cancelled") and its audit trail.
* Overdue is *computed* (``deadline_date < today`` and still open), never
  stored, so it cannot go stale.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence

from loguru import logger

from core.decisions import ACTION_STATUSES, ActionItemDraft, StructuredArtifact, normalize_assignee


DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "storage", "decisions.db"
)


def _now_iso() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _today_iso() -> str:
    return date.today().isoformat()


def _item_id(meeting_id: str, task: str, assignee_key: str) -> str:
    fingerprint = f"{meeting_id}|{task.strip().lower()}|{assignee_key}"
    return hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:16]


def _decision_id(meeting_id: str, text: str) -> str:
    fingerprint = f"{meeting_id}|{text.strip().lower()}"
    return hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()[:16]


class DecisionStore:
    """SQLite-backed registry of meetings, decisions and action items."""
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------
    # Infrastructure
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    meeting_date TEXT,
                    organization TEXT,
                    topic TEXT,
                    participants TEXT,
                    protocol_path TEXT,
                    docx_path TEXT,
                    provider TEXT,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id TEXT PRIMARY KEY,
                    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
                    text TEXT NOT NULL,
                    evidence_quote TEXT DEFAULT '',
                    grounded INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'table',
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS action_items (
                    id TEXT PRIMARY KEY,
                    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
                    decision_id TEXT,
                    task TEXT NOT NULL,
                    assignee TEXT DEFAULT '',
                    assignee_key TEXT DEFAULT '',
                    deadline_raw TEXT DEFAULT '',
                    deadline_date TEXT,
                    status TEXT NOT NULL DEFAULT 'proposed',
                    evidence_quote TEXT DEFAULT '',
                    grounded INTEGER DEFAULT 0,
                    source TEXT DEFAULT 'table',
                    created_at TEXT,
                    updated_at TEXT,
                    close_note TEXT
                );

                CREATE TABLE IF NOT EXISTS action_item_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    payload TEXT,
                    actor TEXT,
                    at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_decisions_meeting ON decisions(meeting_id);
                CREATE INDEX IF NOT EXISTS idx_items_meeting ON action_items(meeting_id);
                CREATE INDEX IF NOT EXISTS idx_items_status ON action_items(status);
                CREATE INDEX IF NOT EXISTS idx_items_deadline ON action_items(deadline_date);
                CREATE INDEX IF NOT EXISTS idx_items_assignee ON action_items(assignee_key);
                CREATE INDEX IF NOT EXISTS idx_events_item ON action_item_events(item_id);
                """
            )

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def upsert_meeting(
        self,
        meeting_id: str,
        title: str = "",
        meeting_date: Optional[str] = None,
        organization: str = "",
        topic: str = "",
        participants: str = "",
        protocol_path: Optional[str] = None,
        docx_path: Optional[str] = None,
        provider: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meetings (id, title, meeting_date, organization, topic,
                                      participants, protocol_path, docx_path, provider, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    meeting_date = COALESCE(excluded.meeting_date, meetings.meeting_date),
                    organization = COALESCE(NULLIF(excluded.organization, ''), meetings.organization),
                    topic = COALESCE(NULLIF(excluded.topic, ''), meetings.topic),
                    participants = COALESCE(NULLIF(excluded.participants, ''), meetings.participants),
                    protocol_path = COALESCE(excluded.protocol_path, meetings.protocol_path),
                    docx_path = COALESCE(excluded.docx_path, meetings.docx_path),
                    provider = COALESCE(NULLIF(excluded.provider, ''), meetings.provider)
                """,
                (
                    meeting_id, title, meeting_date or _today_iso(), organization, topic,
                    participants, protocol_path, docx_path, provider, _now_iso(),
                ),
            )

    def save_artifact(
        self,
        meeting_id: str,
        artifact: StructuredArtifact,
        title: str = "",
        meeting_date: Optional[str] = None,
        organization: str = "",
        topic: str = "",
        participants: str = "",
        protocol_path: Optional[str] = None,
        docx_path: Optional[str] = None,
        provider: str = "",
    ) -> Dict[str, int]:
        """
        Persists a structured artifact for one meeting.

        Idempotent: item ids are deterministic, so a repeated run refreshes the
        wording/deadline but keeps the human status. Items that disappeared from
        the new revision are deleted only while still ``proposed``; confirmed or
        closed history is never silently dropped.
        """
        meeting_date = meeting_date or _today_iso()
        self.upsert_meeting(
            meeting_id=meeting_id,
            title=title,
            meeting_date=meeting_date,
            organization=organization,
            topic=topic,
            participants=participants,
            protocol_path=protocol_path,
            docx_path=docx_path,
            provider=provider,
        )

        saved_decisions = 0
        saved_items = 0
        now = _now_iso()

        with self._connect() as conn:
            for decision in artifact.decisions:
                decision_id = _decision_id(meeting_id, decision.text)
                conn.execute(
                    """
                    INSERT INTO decisions (id, meeting_id, text, evidence_quote, grounded, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        text = excluded.text,
                        evidence_quote = excluded.evidence_quote,
                        grounded = excluded.grounded,
                        source = excluded.source
                    """,
                    (decision_id, meeting_id, decision.text, decision.evidence_quote,
                     int(decision.grounded), decision.source, now),
                )
                saved_decisions += 1

            for item in artifact.action_items:
                item_id = _item_id(meeting_id, item.task, item.assignee_key)
                existing = conn.execute(
                    "SELECT status FROM action_items WHERE id = ?", (item_id,)
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE action_items SET
                            task = ?, assignee = ?, deadline_raw = ?, deadline_date = ?,
                            evidence_quote = ?, grounded = ?, source = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (item.task, item.assignee, item.deadline_raw, item.deadline_date,
                         item.evidence_quote, int(item.grounded), item.source, now, item_id),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO action_items (id, meeting_id, task, assignee, assignee_key,
                                                  deadline_raw, deadline_date, status, evidence_quote,
                                                  grounded, source, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'proposed', ?, ?, ?, ?, ?)
                        """,
                        (item_id, meeting_id, item.task, item.assignee, item.assignee_key,
                         item.deadline_raw, item.deadline_date, item.evidence_quote,
                         int(item.grounded), item.source, now, now),
                    )
                    self._log_event(conn, item_id, "created", {"meeting_id": meeting_id}, "pipeline")
                saved_items += 1

            keep_ids = [_item_id(meeting_id, i.task, i.assignee_key) for i in artifact.action_items]
            if keep_ids:
                placeholders = ",".join("?" * len(keep_ids))
                conn.execute(
                    f"DELETE FROM action_items WHERE meeting_id = ? AND status = 'proposed' "
                    f"AND id NOT IN ({placeholders})",
                    (meeting_id, *keep_ids),
                )
            else:
                conn.execute(
                    "DELETE FROM action_items WHERE meeting_id = ? AND status = 'proposed'",
                    (meeting_id,),
                )

            # Decisions have no human lifecycle, so any decision that disappeared
            # from the revised artifact must be removed: otherwise superseded
            # decisions stay searchable and leak into future meeting memory.
            keep_decision_ids = [
                _decision_id(meeting_id, d.text) for d in artifact.decisions
            ]
            if keep_decision_ids:
                placeholders = ",".join("?" * len(keep_decision_ids))
                conn.execute(
                    f"DELETE FROM decisions WHERE meeting_id = ? AND id NOT IN ({placeholders})",
                    (meeting_id, *keep_decision_ids),
                )
            else:
                conn.execute("DELETE FROM decisions WHERE meeting_id = ?", (meeting_id,))

        logger.info(
            f"[registry] Saved meeting {meeting_id}: {saved_decisions} decisions, "
            f"{saved_items} action items (method={artifact.method})"
        )
        return {"meetings": 1, "decisions": saved_decisions, "action_items": saved_items}

    def _log_event(self, conn: sqlite3.Connection, item_id: str, event: str,
                   payload: Optional[Dict[str, Any]] = None, actor: str = "pipeline") -> None:
        conn.execute(
            "INSERT INTO action_item_events (item_id, event, payload, actor, at) VALUES (?, ?, ?, ?, ?)",
            (item_id, event, json.dumps(payload or {}, ensure_ascii=False), actor, _now_iso()),
        )

    def confirm_items(self, item_ids: Iterable[str], actor: str = "operator") -> Dict[str, int]:
        """Moves ``proposed`` items to ``open`` (human-in-the-loop confirmation)."""
        confirmed = 0
        with self._connect() as conn:
            for item_id in item_ids:
                row = conn.execute("SELECT status FROM action_items WHERE id = ?", (item_id,)).fetchone()
                if not row or row["status"] != "proposed":
                    continue
                conn.execute(
                    "UPDATE action_items SET status = 'open', updated_at = ? WHERE id = ?",
                    (_now_iso(), item_id),
                )
                self._log_event(conn, item_id, "confirmed", {}, actor)
                confirmed += 1
        return {"confirmed": confirmed}

    def update_item_status(
        self,
        item_id: str,
        status: str,
        note: str = "",
        actor: str = "operator",
        deadline_date: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Updates an action-item status and writes an audit event."""
        if status not in ACTION_STATUSES:
            raise ValueError(f"Unknown action item status: {status}")
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM action_items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            previous = row["status"]
            conn.execute(
                """
                UPDATE action_items SET
                    status = ?,
                    close_note = COALESCE(NULLIF(?, ''), close_note),
                    deadline_date = COALESCE(?, deadline_date),
                    updated_at = ?
                WHERE id = ?
                """,
                (status, note, deadline_date, _now_iso(), item_id),
            )
            self._log_event(conn, item_id, f"status:{previous}->{status}", {"note": note}, actor)
            updated = conn.execute("SELECT * FROM action_items WHERE id = ?", (item_id,)).fetchone()
        return self._row_to_item(updated)

    def add_manual_item(
        self,
        meeting_id: str,
        task: str,
        assignee: str = "",
        deadline_raw: str = "",
        status: str = "open",
        actor: str = "operator",
    ) -> Optional[Dict[str, Any]]:
        """Adds an action item manually (e.g. decided on a call but missed by STT)."""
        from core.decisions import parse_deadline

        task = (task or "").strip()
        if not task:
            raise ValueError("Task text is required")
        assignee_key = normalize_assignee(assignee)
        item_id = _item_id(meeting_id, task, assignee_key)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO action_items (id, meeting_id, task, assignee, assignee_key,
                                          deadline_raw, deadline_date, status, source,
                                          created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'manual', ?, ?)
                ON CONFLICT(id) DO UPDATE SET task = excluded.task, updated_at = excluded.updated_at
                """,
                (item_id, meeting_id, task, assignee, assignee_key, deadline_raw,
                 parse_deadline(deadline_raw), status, _now_iso(), _now_iso()),
            )
            self._log_event(conn, item_id, "created:manual", {}, actor)
            row = conn.execute("SELECT * FROM action_items WHERE id = ?", (item_id,)).fetchone()
        return self._row_to_item(row)

    def delete_item(self, item_id: str, actor: str = "operator") -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM action_items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            conn.execute("DELETE FROM action_items WHERE id = ?", (item_id,))
            self._log_event(conn, item_id, "deleted", {}, actor)
            conn.execute("DELETE FROM action_item_events WHERE item_id = ?", (item_id,))
        return True

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def _row_to_item(self, row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        item["grounded"] = bool(item.get("grounded"))
        item["overdue"] = (
            item.get("status") in ("open", "proposed")
            and bool(item.get("deadline_date"))
            and item["deadline_date"] < _today_iso()
        )
        if item["overdue"]:
            try:
                delta = (date.today() - date.fromisoformat(item["deadline_date"])).days
            except (ValueError, TypeError):
                delta = 0
            item["days_overdue"] = max(delta, 0)
        else:
            item["days_overdue"] = 0
        return item

    def list_meetings(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*,
                       (SELECT COUNT(*) FROM decisions d WHERE d.meeting_id = m.id) AS decisions_count,
                       (SELECT COUNT(*) FROM action_items a WHERE a.meeting_id = m.id) AS items_count
                FROM meetings m
                ORDER BY COALESCE(m.meeting_date, m.created_at) DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_meeting(self, meeting_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
            if not row:
                return None
            meeting = dict(row)
            meeting["decisions"] = [
                dict(r) for r in conn.execute(
                    "SELECT * FROM decisions WHERE meeting_id = ? ORDER BY created_at", (meeting_id,)
                ).fetchall()
            ]
            meeting["action_items"] = [
                self._row_to_item(r) for r in conn.execute(
                    "SELECT * FROM action_items WHERE meeting_id = ? ORDER BY created_at", (meeting_id,)
                ).fetchall()
            ]
        return meeting

    def list_decisions(
        self,
        meeting_id: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        sql = (
            "SELECT d.*, m.title AS meeting_title, m.meeting_date AS meeting_date "
            "FROM decisions d LEFT JOIN meetings m ON m.id = d.meeting_id WHERE 1=1"
        )
        params: List[Any] = []
        if meeting_id:
            sql += " AND d.meeting_id = ?"
            params.append(meeting_id)
        if query:
            sql += " AND (d.text LIKE ? OR d.evidence_quote LIKE ?)"
            like = f"%{query}%"
            params.extend([like, like])
        sql += " ORDER BY COALESCE(m.meeting_date, d.created_at) DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        result = [dict(r) for r in rows]
        for item in result:
            item["grounded"] = bool(item.get("grounded"))
        return result

    def list_action_items(
        self,
        status: Optional[str] = None,
        assignee: Optional[str] = None,
        overdue: Optional[bool] = None,
        meeting_id: Optional[str] = None,
        include_proposed: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        sql = (
            "SELECT a.*, m.title AS meeting_title, m.meeting_date AS meeting_date "
            "FROM action_items a LEFT JOIN meetings m ON m.id = a.meeting_id WHERE 1=1"
        )
        params: List[Any] = []
        if status:
            if status not in ACTION_STATUSES:
                raise ValueError(f"Unknown action item status: {status}")
            sql += " AND a.status = ?"
            params.append(status)
        elif not include_proposed:
            sql += " AND a.status != 'proposed'"
        if assignee:
            sql += " AND a.assignee_key = ?"
            params.append(normalize_assignee(assignee) or assignee.lower())
        if meeting_id:
            sql += " AND a.meeting_id = ?"
            params.append(meeting_id)
        if overdue is True:
            sql += " AND a.deadline_date IS NOT NULL AND a.deadline_date < ? AND a.status IN ('open','proposed')"
            params.append(_today_iso())
        elif overdue is False:
            sql += " AND NOT (a.deadline_date IS NOT NULL AND a.deadline_date < ? AND a.status IN ('open','proposed'))"
            params.append(_today_iso())
        sql += " ORDER BY (a.deadline_date IS NULL), a.deadline_date, a.created_at LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_item(r) for r in rows]

    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT a.*, m.title AS meeting_title, m.meeting_date AS meeting_date "
                "FROM action_items a LEFT JOIN meetings m ON m.id = a.meeting_id WHERE a.id = ?",
                (item_id,),
            ).fetchone()
        return self._row_to_item(row) if row else None

    def get_events(self, item_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM action_item_events WHERE item_id = ? ORDER BY at DESC LIMIT ?",
                (item_id, limit),
            ).fetchall()
        events = []
        for row in rows:
            event = dict(row)
            try:
                event["payload"] = json.loads(event.get("payload") or "{}")
            except (json.JSONDecodeError, TypeError):
                event["payload"] = {}
            events.append(event)
        return events

    # ------------------------------------------------------------------
    # Control loop: digest, stats, search
    # ------------------------------------------------------------------

    def digest(self, due_soon_days: int = 7, today: Optional[str] = None) -> Dict[str, Any]:
        """
        Weekly control digest: overdue items, items due soon, unconfirmed items
        and per-assignee load.

        The control loop only acts on **confirmed** items: model-extracted
        suggestions stay in ``proposed`` and appear in the ``unconfirmed``
        section until an operator accepts them (human-in-the-loop).
        """
        today_date = date.fromisoformat(today) if today else date.today()
        today_iso = today_date.isoformat()
        horizon = (today_date + timedelta(days=due_soon_days)).isoformat()

        with self._connect() as conn:
            def fetch(sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
                return [self._row_to_item(r) for r in conn.execute(sql, params).fetchall()]

            base_select = (
                "SELECT a.*, m.title AS meeting_title, m.meeting_date AS meeting_date "
                "FROM action_items a LEFT JOIN meetings m ON m.id = a.meeting_id "
            )
            overdue = fetch(
                base_select + "WHERE a.status = 'open' AND a.deadline_date IS NOT NULL "
                "AND a.deadline_date < ? ORDER BY a.deadline_date",
                (today_iso,),
            )
            due_soon = fetch(
                base_select + "WHERE a.status = 'open' AND a.deadline_date IS NOT NULL "
                "AND a.deadline_date >= ? AND a.deadline_date <= ? ORDER BY a.deadline_date",
                (today_iso, horizon),
            )
            unconfirmed = fetch(
                base_select + "WHERE a.status = 'proposed' ORDER BY a.created_at DESC LIMIT 50"
            )
            open_items = fetch(
                base_select + "WHERE a.status = 'open' ORDER BY a.deadline_date"
            )
            recent_meetings = [
                dict(r) for r in conn.execute(
                    "SELECT id, title, meeting_date, created_at FROM meetings "
                    "ORDER BY COALESCE(meeting_date, created_at) DESC LIMIT 5"
                ).fetchall()
            ]

        by_assignee: Dict[str, Dict[str, Any]] = {}
        for item in open_items:
            key = item.get("assignee_key") or "не назначено"
            bucket = by_assignee.setdefault(
                key, {"assignee_key": key, "assignee": item.get("assignee") or "", "open": 0, "overdue": 0}
            )
            bucket["open"] += 1
            if item.get("overdue"):
                bucket["overdue"] += 1

        return {
            "generated_at": _now_iso(),
            "today": today_iso,
            "due_soon_horizon": horizon,
            "counts": {
                "overdue": len(overdue),
                "due_soon": len(due_soon),
                "open": len(open_items),
                "unconfirmed": len(unconfirmed),
            },
            "overdue": overdue,
            "due_soon": due_soon,
            "unconfirmed": unconfirmed,
            "by_assignee": sorted(by_assignee.values(), key=lambda x: (-x["overdue"], -x["open"])),
            "recent_meetings": recent_meetings,
        }

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            meetings = conn.execute("SELECT COUNT(*) FROM meetings").fetchone()[0]
            decisions = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
            items = conn.execute("SELECT COUNT(*) FROM action_items").fetchone()[0]
            by_status = {
                row["status"]: row["count"]
                for row in conn.execute(
                    "SELECT status, COUNT(*) AS count FROM action_items GROUP BY status"
                ).fetchall()
            }
            overdue = conn.execute(
                "SELECT COUNT(*) FROM action_items WHERE status = 'open' "
                "AND deadline_date IS NOT NULL AND deadline_date < ?",
                (_today_iso(),),
            ).fetchone()[0]
            grounded = conn.execute(
                "SELECT COUNT(*) FROM action_items WHERE grounded = 1"
            ).fetchone()[0]
        return {
            "meetings": meetings,
            "decisions": decisions,
            "action_items": items,
            "by_status": by_status,
            "overdue": overdue,
            "grounded_items": grounded,
            "grounding_rate": round(grounded / items * 100.0, 1) if items else 0.0,
        }

    def search(self, query: str, limit: int = 20) -> Dict[str, List[Dict[str, Any]]]:
        """Simple registry search over decisions and action items."""
        query = (query or "").strip()
        if not query:
            return {"decisions": [], "action_items": [], "meetings": []}
        return {
            "decisions": self.list_decisions(query=query, limit=limit),
            "action_items": [
                item for item in self.list_action_items(limit=500)
                if query.lower() in f"{item['task']} {item['assignee']}".lower()
            ][:limit],
            "meetings": [
                meeting for meeting in self.list_meetings(limit=500)
                if query.lower() in f"{meeting.get('title') or ''} {meeting.get('topic') or ''}".lower()
            ][:limit],
        }

    def find_related_meetings(
        self,
        text: str = "",
        participants: str = "",
        exclude_meeting_id: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Candidate retrieval for meeting memory: ranks past meetings by lexical
        overlap of topic/title/participants with the current meeting context.
        Embeddings are intentionally not required (offline-first deployment);
        the ranking is deterministic and unit-testable.
        """
        from core.decisions import normalize_assignee, stems

        query_text = f"{text} {participants}".strip()
        participants_keys = {
            normalize_assignee(p) for p in __import__("re").split(r"[,;\n]", participants or "") if p.strip()
        }
        if not query_text:
            return []

        query_stems = stems(query_text)
        if not query_stems:
            return []

        candidates = self.list_meetings(limit=200)
        scored: List[tuple] = []
        for meeting in candidates:
            if exclude_meeting_id and meeting["id"] == exclude_meeting_id:
                continue
            haystack = f"{meeting.get('title') or ''} {meeting.get('topic') or ''} {meeting.get('participants') or ''}"
            haystack_stems = stems(haystack)
            if not haystack_stems:
                continue
            common = len(query_stems & haystack_stems)
            # Coverage of the *meeting profile* by the query is the primary
            # signal: a long transcript must still match a short meeting title.
            coverage = common / len(haystack_stems)
            jaccard = common / len(query_stems | haystack_stems)
            score = 0.7 * coverage + 0.3 * jaccard
            if participants_keys:
                meeting_participants = {
                    normalize_assignee(p)
                    for p in __import__("re").split(r"[,;\n]", meeting.get("participants") or "")
                    if p.strip()
                }
                if participants_keys & meeting_participants:
                    score += 0.35
            if score > 0.08:
                scored.append((score, meeting))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        related: List[Dict[str, Any]] = []
        for score, meeting in scored[:limit]:
            meeting_detail = self.get_meeting(meeting["id"]) or {}
            related.append({
                "score": round(min(score, 1.0), 3),
                "meeting": meeting,
                "decisions": meeting_detail.get("decisions", []),
                "action_items": meeting_detail.get("action_items", []),
            })
        return related


# ============================================================================
# Module-level singleton (FastAPI tools share one registry instance)
# ============================================================================

_STORE: Optional[DecisionStore] = None


def get_decision_store() -> DecisionStore:
    """Returns the process-wide registry, honouring ``DECISIONS_DB_PATH``."""
    global _STORE
    if _STORE is None:
        _STORE = DecisionStore(db_path=os.getenv("DECISIONS_DB_PATH") or None)
    return _STORE


def reset_decision_store(db_path: Optional[str] = None) -> DecisionStore:
    """Re-creates the singleton (used by tests and by the eval harness)."""
    global _STORE
    _STORE = DecisionStore(db_path=db_path)
    return _STORE
