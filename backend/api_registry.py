"""
Decision registry API (реестр решений).

Sprint 3 endpoints that turn the stored decisions/action items into a working
control loop: the registry itself, human-in-the-loop confirmation, the weekly
digest, registry search and an Excel export for the secretariat.

All database calls run in the threadpool: sqlite3 is synchronous and must not
block the event loop that also serves /status and /download.
"""

from __future__ import annotations

import csv
import io
import os
from datetime import datetime
from typing import List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from loguru import logger
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from core.decision_store import DecisionStore, get_decision_store
from core.memory import MeetingMemory


router = APIRouter(tags=["registry"])


# ============================================================================
# Request models
# ============================================================================

ActionStatus = Literal["proposed", "open", "done", "cancelled"]


class ItemStatusUpdate(BaseModel):
    status: ActionStatus = Field(..., description="Новый статус поручения")
    note: str = Field("", description="Комментарий оператора (сохраняется в аудите)")
    deadline_date: Optional[str] = Field(None, description="Уточнить срок, ISO-дата")


class ConfirmRequest(BaseModel):
    item_ids: List[str] = Field(..., description="Идентификаторы поручений для подтверждения")


class ManualItemCreate(BaseModel):
    meeting_id: str = Field(..., description="Совещание, к которому относится поручение")
    task: str = Field(..., min_length=3, description="Формулировка поручения")
    assignee: str = Field("", description="Ответственный")
    deadline: str = Field("", description="Срок в свободной форме")
    status: Literal["open", "done"] = Field("open", description="Начальный статус")


def _store() -> DecisionStore:
    return get_decision_store()


# ============================================================================
# Registry reads
# ============================================================================

@router.get("/registry/stats")
async def registry_stats():
    """Сводная статистика реестра для дашборда."""
    return await run_in_threadpool(_store().stats)


@router.get("/meetings")
async def list_meetings(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    """Список совещаний, попавших в реестр."""
    meetings = await run_in_threadpool(_store().list_meetings, limit, offset)
    return {"meetings": meetings, "count": len(meetings)}


@router.get("/meetings/{file_id}")
async def get_meeting(file_id: str):
    """Карточка совещания: решения, поручения и их статусы."""
    meeting = await run_in_threadpool(_store().get_meeting, os.path.basename(file_id))
    if not meeting:
        raise HTTPException(status_code=404, detail="Совещание не найдено в реестре")
    return meeting


@router.get("/decisions")
async def list_decisions(
    meeting_id: Optional[str] = None,
    q: Optional[str] = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Решения с фильтром по совещанию и текстовым поиском."""
    decisions = await run_in_threadpool(_store().list_decisions, meeting_id, q, limit, offset)
    return {"decisions": decisions, "count": len(decisions)}


@router.get("/action-items")
async def list_action_items(
    status: Optional[ActionStatus] = None,
    assignee: Optional[str] = None,
    overdue: Optional[bool] = None,
    meeting_id: Optional[str] = None,
    include_proposed: bool = True,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Поручения с фильтрами: статус, ответственный, просрочка."""
    items = await run_in_threadpool(
        _store().list_action_items,
        status, assignee, overdue, meeting_id, include_proposed, limit, offset,
    )
    return {"action_items": items, "count": len(items)}


@router.get("/action-items/{item_id}")
async def get_action_item(item_id: str):
    """Поручение и полный аудит его статусов."""
    item = await run_in_threadpool(_store().get_item, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Поручение не найдено")
    events = await run_in_threadpool(_store().get_events, item_id)
    return {"action_item": item, "events": events}


# ============================================================================
# Registry writes
# ============================================================================

@router.post("/action-items/confirm")
async def confirm_action_items(payload: ConfirmRequest):
    """
    Human-in-the-loop: подтверждение поручений, извлечённых агентом.

    Только после подтверждения поручение попадает в контрольный дайджест.
    """
    if not payload.item_ids:
        raise HTTPException(status_code=400, detail="Список item_ids пуст")
    result = await run_in_threadpool(_store().confirm_items, payload.item_ids)
    if result["confirmed"] == 0:
        return {**result, "message": "Нет поручений в статусе proposed"}
    return {**result, "message": "Поручения подтверждены"}


@router.post("/action-items/{item_id}/status")
async def update_action_item_status(item_id: str, payload: ItemStatusUpdate):
    """Меняет статус поручения (в работе / выполнено / отменено)."""
    try:
        item = await run_in_threadpool(
            _store().update_item_status, item_id, payload.status, payload.note, "operator",
            payload.deadline_date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not item:
        raise HTTPException(status_code=404, detail="Поручение не найдено")
    return {"action_item": item}


@router.post("/action-items")
async def create_manual_action_item(payload: ManualItemCreate):
    """Ручное поручение (совещание прошло, но пункт не распознан)."""
    store = _store()
    meeting = await run_in_threadpool(store.get_meeting, payload.meeting_id)
    if not meeting:
        # Allow manual items for meetings not yet in the registry.
        await run_in_threadpool(store.upsert_meeting, payload.meeting_id,
                                "", datetime.now().date().isoformat())
    item = await run_in_threadpool(
        store.add_manual_item, payload.meeting_id, payload.task,
        payload.assignee, payload.deadline, payload.status, "operator",
    )
    return {"action_item": item}


@router.delete("/action-items/{item_id}")
async def delete_action_item(item_id: str):
    """Удаляет ошибочно созданное поручение."""
    deleted = await run_in_threadpool(_store().delete_item, item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Поручение не найдено")
    return {"status": "deleted", "item_id": item_id}


# ============================================================================
# Control loop: digest, search, export
# ============================================================================

@router.get("/digest")
async def control_digest(due_soon_days: int = Query(7, ge=1, le=60)):
    """
    Недельный контрольный дайджест: просроченные и «горящие» поручения,
    неподтверждённые пункты, нагрузка по ответственным.
    """
    return await run_in_threadpool(_store().digest, due_soon_days)


@router.get("/memory/search")
async def memory_search(q: str = Query(..., min_length=2), limit: int = Query(20, ge=1, le=100)):
    """Поиск по институциональной памяти: решения, поручения, совещания."""
    return await run_in_threadpool(_store().search, q, limit)


def _registry_rows(store: DecisionStore) -> tuple:
    items = store.list_action_items(limit=5000)
    decisions = store.list_decisions(limit=5000)
    meetings = {m["id"]: m for m in store.list_meetings(limit=500)}
    return items, decisions, meetings


# Spreadsheet formula injection: a task/decision taken from a transcript may
# start with "=", "+", "-" or "@". Written verbatim, Excel/openpyxl treats it as
# a formula, so exported registry content could execute in the recipient's
# spreadsheet. Prefixing with an apostrophe forces the cell to plain text.
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_cell(value: object) -> str:
    """Neutralizes spreadsheet formula prefixes in exported text values."""
    if value is None:
        return ""
    text = str(value)
    if text.startswith(_FORMULA_PREFIXES):
        return "'" + text
    return text


def _export_csv(items: list) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";")
    writer.writerow(["Совещание", "Дата", "Поручение", "Ответственный", "Срок",
                     "Статус", "Просрочено, дн.", "Подтверждено стенограммой"])
    for item in items:
        writer.writerow([
            _safe_cell(item.get("meeting_title") or item.get("meeting_id")),
            _safe_cell(item.get("meeting_date")),
            _safe_cell(item.get("task")),
            _safe_cell(item.get("assignee")),
            _safe_cell(item.get("deadline_date") or item.get("deadline_raw")),
            _safe_cell(item.get("status")),
            item.get("days_overdue") or 0,
            "да" if item.get("grounded") else "нет",
        ])
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def _export_xlsx(items: list, decisions: list) -> bytes:
    from openpyxl import Workbook  # imported lazily: optional dependency

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Поручения"
    headers = ["Совещание", "Дата", "Поручение", "Ответственный", "Срок",
               "Статус", "Просрочено, дн.", "Подтверждено"]
    sheet.append(headers)
    for item in items:
        sheet.append([
            _safe_cell(item.get("meeting_title") or item.get("meeting_id")),
            _safe_cell(item.get("meeting_date")),
            _safe_cell(item.get("task")),
            _safe_cell(item.get("assignee")),
            _safe_cell(item.get("deadline_date") or item.get("deadline_raw")),
            _safe_cell(item.get("status")),
            item.get("days_overdue") or 0,
            "да" if item.get("grounded") else "нет",
        ])
    for column, width in zip("ABCDEFGH", (28, 12, 60, 22, 14, 12, 14, 14)):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "A2"

    decisions_sheet = workbook.create_sheet("Решения")
    decisions_sheet.append(["Совещание", "Дата", "Решение", "Подтверждено"])
    for decision in decisions:
        decisions_sheet.append([
            _safe_cell(decision.get("meeting_title") or decision.get("meeting_id")),
            _safe_cell(decision.get("meeting_date")),
            _safe_cell(decision.get("text")),
            "да" if decision.get("grounded") else "нет",
        ])
    for column, width in zip("ABCD", (28, 12, 80, 14)):
        decisions_sheet.column_dimensions[column].width = width
    decisions_sheet.freeze_panes = "A2"

    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


@router.get("/registry/export.xlsx")
async def export_registry(format: str = Query("xlsx", pattern="^(xlsx|csv)$")):
    """Экспорт реестра поручений и решений для секретариата (Excel или CSV)."""
    store = _store()
    items, decisions, _ = await run_in_threadpool(_registry_rows, store)
    stamp = datetime.now().strftime("%Y%m%d")

    if format == "csv":
        payload = await run_in_threadpool(_export_csv, items)
        return Response(
            content=payload,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="protocolist_registry_{stamp}.csv"'},
        )

    try:
        payload = await run_in_threadpool(_export_xlsx, items, decisions)
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        filename = f"protocolist_registry_{stamp}.xlsx"
    except ImportError:
        logger.warning("openpyxl is not installed; falling back to CSV export")
        payload = await run_in_threadpool(_export_csv, items)
        media_type = "text/csv; charset=utf-8"
        filename = f"protocolist_registry_{stamp}.csv"

    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/memory/related")
async def related_meetings(
    file_id: str = Query(..., description="Идентификатор текущего совещания"),
    limit: int = Query(5, ge=1, le=20),
):
    """Какие прошлые совещания агент считает связанными с текущим."""
    store = _store()
    meeting = await run_in_threadpool(store.get_meeting, file_id)
    if not meeting:
        raise HTTPException(status_code=404, detail="Совещание не найдено в реестре")
    memory = MeetingMemory(store)
    query = f"{meeting.get('title') or ''} {meeting.get('topic') or ''}"
    prior = await run_in_threadpool(
        memory.build_prior_context, query, meeting.get("participants") or "", file_id, limit,
    )
    return {
        "related_meetings": memory.build_meeting_memory_summary(prior),
        "execution_section": memory.build_execution_section(prior),
    }
