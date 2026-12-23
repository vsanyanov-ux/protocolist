"""
Meeting memory: continuity between meetings.

Two artifacts are produced here:

1. **Prior-context block** — injected into the protocol-generation prompt so the
   LLM knows what was already decided earlier ("as agreed on 12.11...") and
   stops re-deciding the same things.
2. **Execution section** — a *deterministic* markdown table appended to the
   protocol (and therefore to the ГОСТ DOCX) that reports the status of related
   previous action items. It is built from the registry, not from an LLM, so it
   cannot hallucinate a status.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from core.decision_store import DecisionStore


EXECUTION_SECTION_TITLE = "ХОД ИСПОЛНЕНИЯ РАНЕЕ ПРИНЯТЫХ РЕШЕНИЙ"

_STATUS_LABELS = {
    "proposed": "не подтверждено",
    "open": "в работе",
    "done": "выполнено",
    "cancelled": "отменено",
}


@dataclass
class PriorContext:
    """Result of a memory lookup for one meeting."""

    block: str = ""
    related: List[Dict[str, Any]] = field(default_factory=list)
    items: List[Dict[str, Any]] = field(default_factory=list)
    decisions: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def has_items(self) -> bool:
        return bool(self.items or self.decisions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "block": self.block,
            "related_meeting_ids": [r["meeting"]["id"] for r in self.related],
            "items": len(self.items),
            "decisions": len(self.decisions),
        }


class MeetingMemory:
    """Builds continuity context and the execution-control section."""

    def __init__(self, store: Optional[DecisionStore] = None):
        self.store = store or DecisionStore()

    # ------------------------------------------------------------------
    # 1. Retrieval for the generation prompt
    # ------------------------------------------------------------------

    def build_prior_context(
        self,
        transcription: str = "",
        context: str = "",
        exclude_meeting_id: Optional[str] = None,
        limit: int = 5,
        max_chars: int = 2500,
    ) -> PriorContext:
        """
        Retrieves related past meetings and renders a compact prompt block.

        Query is the first ~1500 chars of the transcript (typically the agenda)
        plus the user-provided context (participants/topic), which is exactly
        what retrieval can match on without embeddings.
        """
        query_text = (transcription or "")[:1500]
        related = self.store.find_related_meetings(
            text=query_text,
            participants=context or "",
            exclude_meeting_id=exclude_meeting_id,
            limit=limit,
        )
        if not related:
            return PriorContext()

        items: List[Dict[str, Any]] = []
        decisions: List[Dict[str, Any]] = []
        lines: List[str] = [
            "=== ПАМЯТЬ ПРЕДЫДУЩИХ СОВЕЩАНИЙ ===",
            "Факты ниже взяты из реестра решений компании. Используй их для",
            "преемственности (отметь, что ранее уже решили / что просрочено),",
            "но НЕ придумывай новые факты, которых нет в стенограмме.",
            "",
        ]

        for entry in related:
            meeting = entry["meeting"]
            meeting_items = entry.get("action_items") or []
            meeting_decisions = entry.get("decisions") or []
            items.extend(meeting_items)
            decisions.extend(meeting_decisions)

            lines.append(
                f"[{meeting.get('meeting_date') or 'без даты'}] "
                f"{meeting.get('title') or meeting.get('topic') or 'Совещание'}"
                + (f" (участники: {meeting.get('participants')})" if meeting.get("participants") else "")
            )
            for decision in meeting_decisions[:4]:
                lines.append(f"  • Решение: {decision['text']}")
            for item in meeting_items[:6]:
                status = self._status_text(item)
                lines.append(f"  • Поручение: {item['task']} — {item.get('assignee') or 'без ответственного'} — {status}")
            lines.append("")

        block = "\n".join(lines).strip()
        if len(block) > max_chars:
            block = block[:max_chars].rsplit("\n", 1)[0] + "\n… (сокращено)"
        return PriorContext(block=block, related=related, items=items, decisions=decisions)

    # ------------------------------------------------------------------
    # 2. Deterministic execution-control section
    # ------------------------------------------------------------------

    def build_execution_section(self, prior: PriorContext, max_rows: int = 12) -> str:
        """
        Renders the "ХОД ИСПОЛНЕНИЯ..." table for the protocol.

        Only rows that are relevant to control are included: overdue and
        in-progress items first, closed ones last. Returns "" when there is
        nothing to report, so a first-ever meeting stays clean.
        """
        if not prior or not prior.items:
            return ""

        actionable = [item for item in prior.items if (item.get("status") or "proposed") != "proposed"]
        if not actionable:
            return ""

        def sort_key(item: Dict[str, Any]) -> tuple:
            status = item.get("status") or "proposed"
            if status == "done":
                rank = 2
            elif status == "open" and item.get("overdue"):
                rank = 0
            else:
                rank = 1
            return (rank, item.get("deadline_date") or "9999-12-31")

        rows = sorted(actionable, key=sort_key)[:max_rows]
        lines = [
            f"## {EXECUTION_SECTION_TITLE}",
            "| № | Поручение | Ответственный | Срок / статус |",
            "|---|-----------|---------------|----------------|",
        ]
        for index, item in enumerate(rows, start=1):
            deadline = item.get("deadline_date") or "Не указан"
            status = self._status_text(item)
            lines.append(
                f"| {index} | {self._cell(item.get('task') or '')} | "
                f"{self._cell(item.get('assignee') or '—')} | {deadline} / {status} |"
            )
        return "\n".join(lines)

    def build_meeting_memory_summary(self, prior: PriorContext) -> List[Dict[str, Any]]:
        """Compact list for status API / UI."""
        return [
            {
                "meeting_id": entry["meeting"]["id"],
                "title": entry["meeting"].get("title") or "",
                "meeting_date": entry["meeting"].get("meeting_date"),
                "score": entry.get("score", 0),
            }
            for entry in (prior.related if prior else [])
        ]

    # ------------------------------------------------------------------

    @staticmethod
    def _cell(value: str) -> str:
        return str(value).replace("|", "/").replace("\n", " ").strip()

    @staticmethod
    def _status_text(item: Dict[str, Any]) -> str:
        status = item.get("status") or "proposed"
        label = _STATUS_LABELS.get(status, status)
        if status == "open" and item.get("overdue"):
            label = f"просрочено на {item.get('days_overdue', 0)} дн."
        return label
