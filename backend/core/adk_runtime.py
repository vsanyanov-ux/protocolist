"""
ADK Agent Runtime & Cognitive Loop Engine.
Separates Session Context from Business State and orchestrates tools via ADK contracts.
"""

import os
import asyncio
from datetime import datetime, timezone
from typing import Dict, Any, Optional, Callable, List
from pydantic import BaseModel, Field
from loguru import logger

from core.tools import execute_tool_call
from core.decisions import extract_participants, parse_deadline
from protocol_generator import extract_protocol_metadata


# ============================================================================
# 1. State & Memory Separation Models
# ============================================================================

def _iso_date(raw: Optional[str]) -> Optional[str]:
    """Converts a ГОСТ date requisite (dd.mm.yyyy or '5 марта 2026 г.') to ISO, or returns None."""
    if not raw:
        return None
    text = str(raw).strip()
    for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d.%m.%y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except (ValueError, TypeError):
            continue
    # Support Russian month names with optional 'г.' / 'года' when a 4-digit year is present.
    import re
    if re.search(r"\b(19|20)\d{2}\b", text):
        cleaned = re.sub(r"\s*\b(?:года|г\.?)\s*$", "", text, flags=re.IGNORECASE).strip()
        return parse_deadline(cleaned)
    return None

def _numeric_scores(scores: Dict[str, Any]) -> List[float]:
    """Extracts numeric (non-bool) score values from an audit scores dict."""
    if not isinstance(scores, dict):
        return []
    return [
        float(v)
        for v in scores.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]


def _needs_protocol_revision(scores: Dict[str, Any], min_score: float = 4.0) -> bool:
    """Returns True if any numeric audit score is strictly below min_score."""
    values = _numeric_scores(scores)
    return bool(values) and any(v < min_score for v in values)


def _build_revision_context(
    base_context: Optional[str],
    verification_report: Optional[str],
    scores: Dict[str, Any],
) -> str:
    """Builds a targeted revision prompt block from the auditor's feedback."""
    scores_str = ", ".join(f"{k}: {v}" for k, v in scores.items()) if scores else "не указаны"
    report_text = (verification_report or "").strip() or "Обнаружены неточности."
    feedback_block = (
        "ЗАМЕЧАНИЯ АУДИТОРА К ПРЕДЫДУЩЕЙ ВЕРСИИ ПРОТОКОЛА (необходимо исправить):\n"
        f"Оценки аудита: {scores_str}\n"
        f"Отчёт аудита:\n{report_text}\n\n"
        "Требование: сформируй исправленный протокол строго по стенограмме, "
        "устрани все отмеченные галлюцинации, пропущенные факты и неточности в сроках/ответственных."
    )
    return f"{base_context}\n\n{feedback_block}" if base_context else feedback_block


class SessionContext(BaseModel):
    """Сессионная память: контекст диалога и метаданные обращения."""
    session_id: str = Field(..., description="Идентификатор сессии пользователя")
    user_id: Optional[str] = Field(None, description="Идентификатор пользователя или сервисного аккаунта")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MeetingState(BaseModel):
    """
    Бизнес-состояние задачи (State):
    Структурированные артефакты совещания, статус, аудит и решения.
    """
    file_id: str
    filename: str
    status: str = "starting"
    progress_message: str = "Инициализация агента..."
    
    # Файлы и медиа
    local_path: Optional[str] = None
    normalized_path: Optional[str] = None
    media_type: Optional[str] = None
    
    # Текстовые артефакты
    raw_transcription: Optional[str] = None
    refined_transcription: Optional[str] = None
    protocol_markdown: Optional[str] = None
    docx_path: Optional[str] = None
    
    # Результаты аудита качества
    verification_report: Optional[str] = None
    scores: Dict[str, Any] = Field(default_factory=dict)
    protocol_revisions: int = 0
    
    # Approval Gate & Dispatch
    recipient_email: Optional[str] = None
    should_send_email: bool = True
    email_approved: bool = False
    email_sent: bool = False

    # Decision registry (реестр решений)
    meeting_date: Optional[str] = None
    title: Optional[str] = None
    organization: Optional[str] = None
    participants: Optional[str] = None
    prior_context: Optional[str] = None
    prior_meetings: List[Dict[str, Any]] = Field(default_factory=list)
    execution_section: Optional[str] = None
    decisions: List[Dict[str, Any]] = Field(default_factory=list)
    action_items: List[Dict[str, Any]] = Field(default_factory=list)
    registry_saved: bool = False
    registry_error: Optional[str] = None

    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_persistence_dict(self) -> Dict[str, Any]:
        """Конвертация в словарь для сохранения в SQLite."""
        return {
            "status": self.status,
            "message": self.progress_message,
            "filename": self.filename,
            "transcription": self.refined_transcription or self.raw_transcription,
            "protocol": self.protocol_markdown,
            "verification_report": self.verification_report,
            "scores": self.scores,
            "docx_path": self.docx_path,
            "recipient_email": self.recipient_email,
            "email_approved": self.email_approved,
            "email_sent": self.email_sent,
            # Decision registry
            "meeting_date": self.meeting_date,
            "title": self.title,
            "organization": self.organization,
            "participants": self.participants,
            "decisions": self.decisions,
            "action_items": self.action_items,
            "prior_meetings": self.prior_meetings,
            "registry_saved": self.registry_saved,
            "registry_error": self.registry_error,
        }


# ============================================================================
# 2. ADK Agent Runner (Cognitive Loop)
# ============================================================================

class ADKAgentRunner:
    """
    Автономный агентный исполнитель (ADK Runner) для генерации и аудита протоколов.
    Оркестрирует инструменты через строгие контракты и хуки безопасности.
    """

    def __init__(
        self, 
        ai_provider: Any, 
        status_manager: Any, 
        gpu_lock: Any, 
        processing_semaphore: Any,
        global_pipeline_lock: Any
    ):
        self.ai_provider = ai_provider
        self.status_manager = status_manager
        self.gpu_lock = gpu_lock
        self.processing_semaphore = processing_semaphore
        self.global_pipeline_lock = global_pipeline_lock

    async def run(
        self, 
        session: SessionContext, 
        state: MeetingState, 
        context: Optional[str] = None,
        trace: Any = None
    ) -> MeetingState:
        """Основной цикл рассуждений и выполнения инструментов агента."""
        file_id = state.file_id

        def update_state(status: str, msg: str):
            state.status = status
            state.progress_message = msg
            state.updated_at = datetime.now(timezone.utc).isoformat()
            self.status_manager.update(file_id, state.to_persistence_dict())

        async with self.global_pipeline_lock:
            try:
                # ----------------------------------------------------
                # Шаг 1: Нормализация входного файла (Tool: normalize_file)
                # ----------------------------------------------------
                update_state("starting", "Нормализация входного файла...")
                norm_res = await execute_tool_call(
                    "normalize_file",
                    {"file_path": state.local_path, "file_id": file_id},
                    session_id=session.session_id,
                    state=state,
                    trace=trace
                )
                norm_data = norm_res["data"]
                state.media_type = norm_data.get("type")
                state.normalized_path = norm_data.get("path")

                # ----------------------------------------------------
                # Шаг 2: Транскрибация речи (Tool: transcribe_audio)
                # ----------------------------------------------------
                async with self.gpu_lock:
                    async with self.processing_semaphore:
                        if state.media_type == "text":
                            state.raw_transcription = norm_data.get("content")
                        else:
                            update_state("transcribing", "Распознавание речи (STT)...")
                            stt_res = await execute_tool_call(
                                "transcribe_audio",
                                {
                                    "audio_path": state.normalized_path, 
                                    "file_id": file_id,
                                    "initial_prompt": context
                                },
                                session_id=session.session_id,
                                state=state,
                                ai_provider=self.ai_provider,
                                status_updater=lambda s, m: update_state(s, m),
                                trace=trace
                            )
                            state.raw_transcription = stt_res["data"]["transcription"]

                        # ----------------------------------------------------
                        # Шаг 3: Улучшение расшифровки (Tool: refine_transcript)
                        # ----------------------------------------------------
                        current_transcript = state.raw_transcription
                        if context:
                            update_state("transcribing", "Интеллектуальная коррекция терминов (AI)...")
                            refine_res = await execute_tool_call(
                                "refine_transcript",
                                {"transcription": current_transcript, "context": context},
                                session_id=session.session_id,
                                state=state,
                                ai_provider=self.ai_provider,
                                trace=trace
                            )
                            state.refined_transcription = refine_res["data"]["refined_transcription"]
                            current_transcript = state.refined_transcription

                        # ----------------------------------------------------
                        # Шаг 3.5: Память прошлых совещаний (Tool: retrieve_prior_context)
                        # ----------------------------------------------------
                        generation_context = context
                        try:
                            update_state("retrieving", "Поиск related решений в реестре...")
                            prior_res = await execute_tool_call(
                                "retrieve_prior_context",
                                {
                                    "transcription": current_transcript,
                                    "context": context,
                                    "file_id": file_id,
                                },
                                session_id=session.session_id,
                                state=state,
                                trace=trace,
                            )
                            prior_data = prior_res["data"]
                            if prior_data.get("has_context"):
                                state.prior_context = prior_data.get("block") or None
                                state.prior_meetings = prior_data.get("related_meetings") or []
                                state.execution_section = prior_data.get("execution_section") or None
                                generation_context = (
                                    f"{context}\n\n{state.prior_context}" if context else state.prior_context
                                )
                                logger.info(
                                    f"[memory] Injected {len(state.prior_meetings)} related meetings "
                                    f"({prior_data.get('items', 0)} action items) into the prompt"
                                )
                            else:
                                logger.info("[memory] no related meetings found for this discussion")
                        except Exception as mem_exc:
                            logger.warning(f"[memory] Retrieval failed, continuing without prior context: {mem_exc}")

                        # ----------------------------------------------------
                        # Шаг 4–5: Генерация и аудит протокола с циклом самокоррекции
                        # ----------------------------------------------------
                        max_retries = max(0, int(os.getenv("VERIFY_MAX_RETRIES", "1")))
                        min_score = float(os.getenv("VERIFY_MIN_SCORE", "4"))

                        best_protocol = ""
                        best_report = ""
                        best_scores: Dict[str, Any] = {}
                        best_min = float("-inf")
                        current_gen_context = generation_context

                        for attempt in range(max_retries + 1):
                            if attempt == 0:
                                update_state("generating", "Формирование протокола совещания...")
                            else:
                                update_state(
                                    "generating",
                                    f"Доработка протокола по результатам аудита (попытка {attempt}/{max_retries})...",
                                )

                            try:
                                proto_res = await execute_tool_call(
                                    "generate_protocol",
                                    {
                                        "transcription": current_transcript,
                                        "context": current_gen_context,
                                        "file_id": file_id,
                                    },
                                    session_id=session.session_id,
                                    state=state,
                                    ai_provider=self.ai_provider,
                                    status_updater=lambda s, m: update_state(s, m),
                                    trace=trace,
                                )
                                candidate_protocol = proto_res["data"].get("text", "")

                                update_state("verifying", "Аудит протокола и проверка галлюцинаций...")
                                audit_res = await execute_tool_call(
                                    "verify_protocol",
                                    {
                                        "transcription": current_transcript,
                                        "protocol": candidate_protocol,
                                        "context": context,
                                    },
                                    session_id=session.session_id,
                                    state=state,
                                    ai_provider=self.ai_provider,
                                    trace=trace,
                                )
                            except Exception as attempt_exc:
                                if attempt == 0:
                                    raise
                                logger.warning(
                                    f"[verify-loop] Retry attempt {attempt}/{max_retries} failed, "
                                    f"keeping retained candidate: {attempt_exc}"
                                )
                                break

                            audit_data = audit_res["data"]
                            candidate_report = audit_data.get("verification_report") or ""
                            candidate_scores = audit_data.get("scores", {}) or {}

                            numeric = _numeric_scores(candidate_scores)
                            candidate_min = min(numeric) if numeric else float("-inf")
                            if attempt == 0 or candidate_min >= best_min:
                                best_protocol = candidate_protocol
                                best_report = candidate_report
                                best_scores = candidate_scores
                                best_min = candidate_min

                            state.protocol_revisions = attempt

                            if not _needs_protocol_revision(candidate_scores, min_score=min_score):
                                break

                            if attempt < max_retries:
                                logger.info(
                                    f"[verify-loop] Scores {candidate_scores} below {min_score}, "
                                    f"retrying generation ({attempt + 1}/{max_retries})"
                                )
                                current_gen_context = _build_revision_context(
                                    generation_context,
                                    candidate_report,
                                    candidate_scores,
                                )

                        state.protocol_markdown = best_protocol
                        state.verification_report = best_report
                        state.scores = best_scores

                        # ----------------------------------------------------
                        # Шаг 5.4: Метаданные совещания (дата/тема/участники)
                        # ----------------------------------------------------
                        # Must run BEFORE extraction: yearless and relative
                        # deadlines are anchored to the meeting date, not to today.
                        self._refresh_meeting_metadata(state)

                        # ----------------------------------------------------
                        # Шаг 5.5: Структурирование решений (Tool: extract_decisions)
                        # ----------------------------------------------------
                        update_state("extracting", "Извлечение решений и поручений...")
                        extraction_succeeded = False
                        try:
                            extract_res = await execute_tool_call(
                                "extract_decisions",
                                {
                                    "transcription": current_transcript,
                                    "protocol": state.protocol_markdown or "",
                                    "meeting_date": state.meeting_date,
                                },
                                session_id=session.session_id,
                                state=state,
                                ai_provider=self.ai_provider,
                                trace=trace
                            )
                            extract_data = extract_res["data"]
                            state.decisions = extract_data.get("decisions") or []
                            state.action_items = extract_data.get("action_items") or []
                            extraction_succeeded = True
                            logger.info(
                                f"[registry] Extracted {len(state.decisions)} decisions and "
                                f"{len(state.action_items)} action items "
                                f"(method={extract_data.get('method')})"
                            )
                        except Exception as extract_exc:
                            # The protocol itself is the primary artifact: never lose
                            # it because structured extraction failed.
                            state.registry_error = f"extraction failed: {extract_exc}"
                            logger.exception(f"[registry] Structured extraction failed: {extract_exc}")

                        # ----------------------------------------------------
                        # Шаг 5.6: Раздел «Ход исполнения» (детерминированно, из реестра)
                        # ----------------------------------------------------
                        if state.execution_section:
                            base_protocol = (state.protocol_markdown or "").rstrip()
                            state.protocol_markdown = f"{base_protocol}\n\n{state.execution_section.strip()}\n"
                            logger.info("[memory] Appended execution-control section to the protocol")

                # Освобождение GPU

                # ----------------------------------------------------
                # Шаг 6: DOCX (Tool: generate_docx)
                # ----------------------------------------------------
                update_state("generating", "Создание официального DOCX документа...")
                docx_res = await execute_tool_call(
                    "generate_docx",
                    {
                        "protocol_text": state.protocol_markdown or "",
                        "metadata": {"file_id": file_id},
                    },
                    session_id=session.session_id,
                    state=state,
                    trace=trace
                )
                state.docx_path = docx_res["data"]["docx_path"]

                # ----------------------------------------------------
                # Шаг 6.5: Сохранение в реестр решений (Tool: save_meeting_registry)
                # ----------------------------------------------------
                if extraction_succeeded:
                    update_state("saving_registry", "Сохранение решений и поручений в реестр...")
                    try:
                        save_res = await execute_tool_call(
                            "save_meeting_registry",
                            {
                                "file_id": file_id,
                                "meeting_date": state.meeting_date,
                                "title": state.title or state.filename,
                                "organization": state.organization or "",
                                "topic": state.title or "",
                                "participants": state.participants or "",
                                "decisions": state.decisions,
                                "action_items": state.action_items,
                                "docx_path": state.docx_path,
                                "provider": getattr(self.ai_provider, "name", "") or "",
                            },
                            session_id=session.session_id,
                            state=state,
                            trace=trace
                        )
                        state.registry_saved = True
                        logger.info(f"[registry] {save_res['data']}")
                    except Exception as save_exc:
                        state.registry_error = f"registry save failed: {save_exc}"
                        logger.exception(f"[registry] Failed to persist meeting {file_id}: {save_exc}")
                else:
                    logger.info("[registry] No decisions extracted; registry untouched")

                # ----------------------------------------------------
                # Шаг 7: Отправка Email (Tool: send_email + Approval Gate)
                # ----------------------------------------------------
                if state.should_send_email and state.recipient_email:
                    # Попытка вызова инструмента через Approval Gate
                    email_call_res = await execute_tool_call(
                        "send_email",
                        {
                            "recipient": state.recipient_email,
                            "subject": f"Протокол: {state.filename}",
                            "body": "Ваш протокол готов.",
                            "attachment_path": state.docx_path,
                            "confirmed": state.email_approved
                        },
                        session_id=session.session_id,
                        state=state,
                        trace=trace
                    )

                    if email_call_res.get("status") == "blocked" and email_call_res.get("approval_required"):
                        # Переход в состояние ожидания подтверждения оператором
                        update_state(
                            "waiting_for_approval", 
                            "Протокол сформирован. Ожидается подтверждение отправки на почту."
                        )
                        return state
                    else:
                        state.email_sent = True

                update_state("completed", "Обработка успешно завершена.")
                
                # Cleanup temporary media files
                for p in [state.local_path, state.normalized_path]:
                    try:
                        if p and os.path.exists(p):
                            os.remove(p)
                    except Exception:
                        pass

                return state

            except Exception as e:
                logger.exception(f"Critical error in ADKAgentRunner for {file_id}: {e}")
                update_state("error", str(e))
                raise e

    @staticmethod
    def _refresh_meeting_metadata(state: MeetingState) -> None:
        """
        Fills meeting metadata (date/title/organization/participants) from the
        generated protocol so the registry row matches the DOCX requisites.
        """
        try:
            protocol = state.protocol_markdown or ""
            meta = extract_protocol_metadata(protocol)
            if not state.title:
                state.title = (meta.get("title") or "").strip() or None
            if not state.organization:
                state.organization = (meta.get("organization") or "").strip() or None
            if not state.participants:
                state.participants = extract_participants(protocol) or None
            if not state.meeting_date:
                state.meeting_date = _iso_date(meta.get("date")) or datetime.now().date().isoformat()
        except Exception as meta_exc:
            logger.warning(f"[registry] Could not derive meeting metadata: {meta_exc}")
            if not state.meeting_date:
                state.meeting_date = datetime.now().date().isoformat()

    async def approve_and_dispatch_email(
        self, 
        session: SessionContext, 
        state: MeetingState, 
        trace: Any = None
    ) -> Dict[str, Any]:
        """Возобновление выполнения после получения одобрения оператора."""
        state.email_approved = True
        self.status_manager.update(state.file_id, state.to_persistence_dict())

        email_call_res = await execute_tool_call(
            "send_email",
            {
                "recipient": state.recipient_email,
                "subject": f"Протокол: {state.filename}",
                "body": "Ваш протокол готов.",
                "attachment_path": state.docx_path,
                "confirmed": True
            },
            session_id=session.session_id,
            state=state,
            trace=trace
        )
        
        state.email_sent = True
        state.status = "completed"
        state.progress_message = "Протокол успешно отправлен на почту."
        self.status_manager.update(state.file_id, state.to_persistence_dict())
        return email_call_res
