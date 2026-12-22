"""
Standardized ADK Tool Contracts & Tool Registry.
Conforms to Google ADK and AEBOP™ (Agentic Engineering Body of Practices).
"""

from typing import Dict, Any, Optional, List, Callable, Type
from pydantic import BaseModel, Field
import inspect
import asyncio
from loguru import logger

from normalizer import normalize_file
from protocol_generator import generate_docx
from email_client import send_email
from core.decisions import (
    ActionItemDraft,
    DecisionDraft,
    StructuredArtifact,
    artifact_from_llm_payload,
    artifact_stats,
    extract_from_protocol,
    merge_artifacts,
)
from core.decision_store import get_decision_store
from core.memory import MeetingMemory


# ============================================================================
# 1. Pydantic Tool Input Schemas
# ============================================================================

class NormalizeFileInput(BaseModel):
    file_path: str = Field(..., description="Абсолютный или относительный путь к входному файлу (аудио, видео, текст)")
    file_id: str = Field(..., description="Уникальный идентификатор задачи")


class TranscribeAudioInput(BaseModel):
    audio_path: str = Field(..., description="Путь к нормализованному аудиофайлу для транскрибации")
    file_id: str = Field(..., description="Уникальный идентификатор задачи")
    initial_prompt: Optional[str] = Field(None, description="Дополнительный контекст/словарь для STT модели")


class RefineTranscriptInput(BaseModel):
    transcription: str = Field(..., description="Сырая текстовая расшифровка аудиозаписи")
    context: Optional[str] = Field(None, description="Контекст совещания (участники, тема, термины) для коррекции ошибок STT")


class GenerateProtocolInput(BaseModel):
    transcription: str = Field(..., description="Текст стенограммы (полный или предварительно очищенный)")
    context: Optional[str] = Field(None, description="Контекст совещания (участники, повестка, термины)")
    file_id: Optional[str] = Field(None, description="Идентификатор задачи для сохранения промежуточных саммари")


class VerifyProtocolInput(BaseModel):
    transcription: str = Field(..., description="Оригинальный текст стенограммы для сверки")
    protocol: Optional[str] = Field("", description="Сгенерированный проект протокола")
    context: Optional[str] = Field(None, description="Дополнительный контекст встречи")


class GenerateDocxInput(BaseModel):
    protocol_text: Optional[str] = Field("", description="Markdown-текст протокола для конвертации в официальный DOCX документ")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Реквизиты ГОСТ Р 7.0.97-2016 (organization, date, reg_number, location, title, chairperson, secretary)")


class SendEmailInput(BaseModel):
    recipient: str = Field(..., description="Email адрес получателя протокола")
    subject: str = Field(..., description="Тема электронного письма")
    body: str = Field(..., description="Текст сопроводительного сообщения")
    attachment_path: str = Field(..., description="Путь к прикрепляемому DOCX-файлу")
    confirmed: bool = Field(False, description="Флаг явного подтверждения отправки оператором (Approval Gate)")


class ExtractDecisionsInput(BaseModel):
    transcription: str = Field(..., description="Стенограмма совещания для подтверждения пунктов")
    protocol: Optional[str] = Field("", description="Markdown-протокол, из которого извлекаются решения")
    meeting_date: Optional[str] = Field(None, description="Дата совещания (ISO) для привязки сроков")


class SaveRegistryInput(BaseModel):
    file_id: str = Field(..., description="Идентификатор совещания (file_id) — первичный ключ реестра")
    meeting_date: Optional[str] = Field(None, description="Дата совещания (ISO)")
    title: str = Field("", description="Тема совещания")
    organization: str = Field("", description="Организация")
    topic: str = Field("", description="Краткая тема для поиска по реестру")
    participants: str = Field("", description="Участники через запятую")
    decisions: List[Dict[str, Any]] = Field(default_factory=list, description="Решения из extract_decisions")
    action_items: List[Dict[str, Any]] = Field(default_factory=list, description="Поручения из extract_decisions")
    protocol_path: Optional[str] = Field(None, description="Путь к markdown-протоколу на диске")
    docx_path: Optional[str] = Field(None, description="Путь к сформированному DOCX")
    provider: str = Field("", description="AI-провайдер, которым обработано совещание")


class RetrievePriorContextInput(BaseModel):
    transcription: str = Field(..., description="Стенограмма текущего совещания (или её начало)")
    context: Optional[str] = Field(None, description="Контекст: участники, тема, термины")
    file_id: Optional[str] = Field(None, description="Идентификатор текущего совещания (исключается из выборки)")


# ============================================================================
# 2. Tool Wrappers and Implementations
# ============================================================================

async def tool_normalize_file(params: NormalizeFileInput, **kwargs) -> Dict[str, Any]:
    """Нормализует входной медиа-файл или извлекает текст."""
    res = await asyncio.to_thread(normalize_file, params.file_path, params.file_id)
    if res.get("type") == "error":
        raise ValueError(res.get("error", "Ошибка нормализации файла"))
    return res


async def tool_transcribe_audio(params: TranscribeAudioInput, ai_provider: Any = None, status_updater: Optional[Callable] = None, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """Выполняет транскрибацию аудиозаписи в текст через активный AI-провайдер."""
    if not ai_provider:
        raise ValueError("AI Provider is required for transcription")
    
    transcription = await ai_provider.transcribe_audio(
        audio_path=params.audio_path,
        file_id=params.file_id,
        status_updater=status_updater or (lambda s, m: None),
        trace=trace,
        initial_prompt=params.initial_prompt
    )
    if not transcription:
        raise RuntimeError("STT transcription produced empty result")
    return {"transcription": transcription, "length": len(transcription)}


async def tool_refine_transcript(params: RefineTranscriptInput, ai_provider: Any = None, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """Улучшает качество расшифровки и терминологию с учетом контекста."""
    if not ai_provider:
        raise ValueError("AI Provider is required for transcript refinement")
    
    refined = await ai_provider.refine_transcript(
        transcription=params.transcription,
        context=params.context,
        trace=trace
    )
    return {"refined_transcription": refined}


async def tool_generate_protocol(params: GenerateProtocolInput, ai_provider: Any = None, status_updater: Optional[Callable] = None, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """Генерирует структурированный протокол совещания."""
    if not ai_provider:
        raise ValueError("AI Provider is required for protocol generation")
    
    gen_result = await ai_provider.create_protocol(
        transcription=params.transcription,
        status_updater=status_updater or (lambda s, m: None),
        file_id=params.file_id,
        trace=trace,
        context=params.context
    )
    return gen_result


async def tool_verify_protocol(params: VerifyProtocolInput, ai_provider: Any = None, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """Проводит независимый аудит протокола на предмет галлюцинаций и упущенных фактов."""
    if not ai_provider:
        raise ValueError("AI Provider is required for protocol verification")
    
    audit_res = await ai_provider.verify_protocol(
        transcription=params.transcription,
        protocol=params.protocol,
        trace=trace,
        context=params.context
    )
    return audit_res


async def tool_generate_docx(params: GenerateDocxInput, **kwargs) -> Dict[str, Any]:
    """Создает корпоративный DOCX документ по стандартам ГОСТ Р 7.0.97-2016."""
    docx_path = await asyncio.to_thread(generate_docx, params.protocol_text, params.metadata)
    return {"docx_path": docx_path}


async def tool_send_email(params: SendEmailInput, **kwargs) -> Dict[str, Any]:
    """Отправляет готовый протокол по электронной почте (требует подтверждения Approval Gate)."""
    if not params.confirmed:
        raise PermissionError("Approval required: cannot send email without operator confirmation (confirmed=True)")
    
    success = await asyncio.to_thread(
        send_email,
        params.recipient,
        params.subject,
        params.body,
        params.attachment_path
    )
    return {"sent": bool(success), "recipient": params.recipient}


async def tool_extract_decisions(params: ExtractDecisionsInput, ai_provider: Any = None, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """
    Извлекает структурированные решения и поручения из протокола.

    Использует LLM-путь провайдера (``extract_structured``), если он доступен,
    и всегда дополняет его детерминированным парсером markdown-таблиц. Каждый
    пункт повторно проверяется на подтверждение стенограммой локально, поэтому
    LLM не может протащить в реестр неподтверждённое поручение.
    """
    meeting_date = params.meeting_date
    fallback = extract_from_protocol(params.protocol or "", params.transcription or "", meeting_date)

    llm_artifact: Optional[StructuredArtifact] = None
    llm_error = None
    if ai_provider is not None and hasattr(ai_provider, "extract_structured"):
        try:
            payload = await ai_provider.extract_structured(
                transcription=params.transcription or "",
                protocol=params.protocol or "",
                trace=trace,
            )
            llm_artifact = artifact_from_llm_payload(payload, params.transcription or "", meeting_date)
        except Exception as exc:  # LLM extraction is best-effort, parser is guaranteed
            llm_error = str(exc)
            logger.warning(f"LLM structured extraction failed, using deterministic parser: {exc}")

    if llm_artifact and not llm_artifact.is_empty():
        artifact = merge_artifacts(llm_artifact, fallback)
    elif llm_artifact:
        artifact = llm_artifact
    else:
        artifact = fallback

    if llm_error:
        artifact.warnings.append(f"LLM extraction error: {llm_error}")

    return {
        "decisions": [d.model_dump() for d in artifact.decisions],
        "action_items": [i.model_dump() for i in artifact.action_items],
        "method": artifact.method,
        "warnings": artifact.warnings,
        "stats": artifact_stats(artifact),
    }


async def tool_save_registry(params: SaveRegistryInput, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """
    Сохраняет решения и поручения совещания в реестр (SQLite).

    Новые поручения попадают в реестр со статусом ``proposed`` — оператор
    подтверждает их через ``POST /action-items/confirm``, только после этого они
    учитываются в контрольном дайджесте (human-in-the-loop).
    """
    artifact = StructuredArtifact(
        method="registry",
        decisions=[DecisionDraft(**d) for d in params.decisions if d.get("text")],
        action_items=[ActionItemDraft(**i) for i in params.action_items if i.get("task")],
    )
    store = get_decision_store()
    counts = await asyncio.to_thread(
        store.save_artifact,
        params.file_id,
        artifact,
        params.title,
        params.meeting_date,
        params.organization,
        params.topic,
        params.participants,
        params.protocol_path,
        params.docx_path,
        params.provider,
    )
    return {
        **counts,
        "stats": store.stats(),
        "confirm_endpoint": "/action-items/confirm",
    }


async def tool_retrieve_prior_context(params: RetrievePriorContextInput, trace: Any = None, **kwargs) -> Dict[str, Any]:
    """Достаёт из реестра контекст прошлых совещаний для преемственности протокола."""
    memory = MeetingMemory(get_decision_store())
    prior = await asyncio.to_thread(
        memory.build_prior_context,
        params.transcription or "",
        params.context or "",
        params.file_id,
    )
    return {
        "block": prior.block,
        "related_meetings": memory.build_meeting_memory_summary(prior),
        "execution_section": memory.build_execution_section(prior),
        "items": len(prior.items),
        "decisions": len(prior.decisions),
        "has_context": prior.has_items,
    }


# ============================================================================
# 3. Centralized Tools Registry
# ============================================================================

TOOLS_REGISTRY: Dict[str, Dict[str, Any]] = {
    "normalize_file": {
        "name": "normalize_file",
        "description": "Извлечение аудиопотока или текста из входного медиафайла",
        "schema": NormalizeFileInput,
        "handler": tool_normalize_file,
        "is_irreversible": False,
    },
    "transcribe_audio": {
        "name": "transcribe_audio",
        "description": "Распознавание речи из аудиофайла (Whisper / SpeechKit)",
        "schema": TranscribeAudioInput,
        "handler": tool_transcribe_audio,
        "is_irreversible": False,
    },
    "refine_transcript": {
        "name": "refine_transcript",
        "description": "Интеллектуальная коррекция терминов и ошибок расшифровки по контексту",
        "schema": RefineTranscriptInput,
        "handler": tool_refine_transcript,
        "is_irreversible": False,
    },
    "generate_protocol": {
        "name": "generate_protocol",
        "description": "Генерация протокола совещания (тезисы, решения, поручения, дедлайны)",
        "schema": GenerateProtocolInput,
        "handler": tool_generate_protocol,
        "is_irreversible": False,
    },
    "verify_protocol": {
        "name": "verify_protocol",
        "description": "Аудит протокола на соответствие стенограмме и выявление галлюцинаций",
        "schema": VerifyProtocolInput,
        "handler": tool_verify_protocol,
        "is_irreversible": False,
    },
    "generate_docx": {
        "name": "generate_docx",
        "description": "Формирование официального DOCX файла со стилизацией ГОСТ",
        "schema": GenerateDocxInput,
        "handler": tool_generate_docx,
        "is_irreversible": False,
    },
    "send_email": {
        "name": "send_email",
        "description": "Отправка DOCX-протокола на email получателя (Approval Gate)",
        "schema": SendEmailInput,
        "handler": tool_send_email,
        "is_irreversible": True,
    },
    "retrieve_prior_context": {
        "name": "retrieve_prior_context",
        "description": "Поиск решений и поручений прошлых совещаний в реестре (память компании)",
        "schema": RetrievePriorContextInput,
        "handler": tool_retrieve_prior_context,
        "is_irreversible": False,
    },
    "extract_decisions": {
        "name": "extract_decisions",
        "description": "Извлечение структурированных решений и поручений из протокола со сверкой по стенограмме",
        "schema": ExtractDecisionsInput,
        "handler": tool_extract_decisions,
        "is_irreversible": False,
    },
    "save_meeting_registry": {
        "name": "save_meeting_registry",
        "description": "Сохранение решений и поручений совещания в реестр (статус proposed до подтверждения оператором)",
        "schema": SaveRegistryInput,
        "handler": tool_save_registry,
        "is_irreversible": False,
    },
}


def get_agent_tool_declarations() -> List[Dict[str, Any]]:
    """
    Генерирует стандартизированные JSON-схемы (Google Gemini / OpenAI / ADK)
    для всех зарегистрированных инструментов.
    """
    declarations = []
    for tool_name, tool_info in TOOLS_REGISTRY.items():
        model_cls: Type[BaseModel] = tool_info["schema"]
        schema = model_cls.model_json_schema()
        declarations.append({
            "name": tool_name,
            "description": tool_info["description"],
            "parameters": {
                "type": "object",
                "properties": schema.get("properties", {}),
                "required": schema.get("required", [])
            }
        })
    return declarations


async def execute_tool_call(
    tool_name: str, 
    args: Dict[str, Any], 
    session_id: str, 
    state: Any = None,
    ai_provider: Any = None,
    status_updater: Optional[Callable] = None,
    trace: Any = None
) -> Dict[str, Any]:
    """
    Единый диспетчер выполнения инструментов ADK.
    Выполняет валидацию Pydantic, вызывает before_tool_callback и after_tool_callback.
    """
    if tool_name not in TOOLS_REGISTRY:
        raise KeyError(f"Tool '{tool_name}' is not registered in TOOLS_REGISTRY")
    
    tool_info = TOOLS_REGISTRY[tool_name]
    model_cls: Type[BaseModel] = tool_info["schema"]
    handler = tool_info["handler"]

    # Import callbacks lazily to prevent circular dependencies
    from core.adk_callbacks import before_tool_callback, after_tool_callback

    # 1. Pre-execution Hook (Sanitization, Validation, Approval Gate)
    pre_result = await before_tool_callback(
        tool_name=tool_name, 
        args=args, 
        session_id=session_id, 
        state=state
    )
    
    if pre_result.get("status") == "blocked":
        return {
            "status": "blocked",
            "reason": pre_result.get("reason"),
            "approval_required": pre_result.get("approval_required", False)
        }

    # 2. Pydantic Parsing & Validation
    validated_input = model_cls(**args)

    # 3. Execution
    try:
        raw_result = await handler(
            validated_input,
            ai_provider=ai_provider,
            status_updater=status_updater,
            trace=trace,
            session_id=session_id,
            state=state
        )
        
        # 4. Post-execution Hook (OpenInference tracing, status formatting)
        final_result = await after_tool_callback(
            tool_name=tool_name,
            args=args,
            result=raw_result,
            session_id=session_id,
            state=state,
            trace=trace
        )
        return final_result

    except Exception as exc:
        logger.error(f"Error during tool '{tool_name}' execution: {exc}")
        error_result = await after_tool_callback(
            tool_name=tool_name,
            args=args,
            result={"error": str(exc)},
            session_id=session_id,
            state=state,
            trace=trace,
            is_error=True
        )
        raise exc
