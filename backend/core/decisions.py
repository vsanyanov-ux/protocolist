"""
Structured Decision & Action-Item extraction for the meeting registry.

Sprint 1 of the "decision registry" feature: turns a free-form protocol
(markdown produced by an LLM) into a typed artifact that can be persisted,
queried and audited. The deterministic parser is the *guaranteed* path: it must
work with zero LLM calls, which keeps the registry offline-capable and testable
in CI. When the active provider supports structured extraction
(``extract_structured``), its JSON output is preferred and validated through the
same models.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from loguru import logger


# ============================================================================
# 1. Models
# ============================================================================

ACTION_STATUSES = ("proposed", "open", "done", "cancelled")


class DecisionDraft(BaseModel):
    """Решение, принятое на совещании (без поручения)."""

    text: str = Field(..., description="Формулировка решения")
    evidence_quote: str = Field("", description="Дословная цитата из стенограммы, подтверждающая решение")
    grounded: bool = Field(False, description="Подтверждено ли решение текстом стенограммы")
    source: str = Field("table", description="Источник извлечения: table | list | llm")


class ActionItemDraft(BaseModel):
    """Поручение с ответственным и сроком."""

    task: str = Field(..., description="Что нужно сделать")
    assignee: str = Field("", description="Ответственный в исходном виде")
    assignee_key: str = Field("", description="Нормализованный ключ ответственного (фамилия)")
    deadline_raw: str = Field("", description="Срок в исходном виде, например 'до 25.10'")
    deadline_date: Optional[str] = Field(None, description="ISO-дата срока, если её удалось разобрать")
    evidence_quote: str = Field("", description="Цитата из стенограммы, где прозвучало поручение")
    grounded: bool = Field(False, description="Найдено ли подтверждение в стенограмме")
    source: str = Field("table", description="Источник: table | llm | list")


class StructuredArtifact(BaseModel):
    """Результат структурирования одного протокола."""

    decisions: List[DecisionDraft] = Field(default_factory=list)
    action_items: List[ActionItemDraft] = Field(default_factory=list)
    method: str = Field("table", description="table | llm | hybrid")
    warnings: List[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.decisions and not self.action_items


# ============================================================================
# 2. Text helpers
# ============================================================================

_RU_MONTHS = {
    "январ": 1, "феврал": 2, "март": 3, "апрел": 4, "ма": 5, "июн": 6,
    "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11, "декабр": 12,
}

_WEEKDAY_STEMS = (
    ("понед", 0), ("вторн", 1), ("сред", 2), ("четвер", 3),
    ("пятниц", 4), ("суббот", 5), ("воскрес", 6),
)

_STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "по", "для", "к", "ко", "из", "от", "до",
    "не", "что", "это", "как", "так", "же", "ли", "бы", "или", "а", "но", "у",
    "о", "об", "при", "за", "над", "под", "без", "через", "после", "перед",
    "the", "a", "an", "of", "to", "for", "and", "or", "is", "are", "be", "in",
}

_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+|\n+")

# A compact Russian suffix stripper. Full Snowball is overkill here: consistent
# stems are enough for evidence search and duplicate detection.
_RU_ENDINGS = (
    "иями", "ями", "ами", "ией", "ов", "ев", "ий", "ей", "ой", "ый", "ая",
    "ое", "ые", "ых", "их", "ому", "ему", "ого", "его", "ию", "ия", "ие",
    "ам", "ям", "ах", "ях", "ом", "ем", "ью", "ья", "ать", "ять", "ить",
    "еть", "у", "ю", "а", "я", "ы", "и", "е", "о", "ь", "л",
)

_EMPTY_CONTENT = {
    "не выявлено", "не выявлены", "нет", "отсутствуют", "отсутствует",
    "не требуется", "не обсуждалось", "не обсуждались", "—", "-", "н/д",
}


def stem_token(token: str) -> str:
    """Lightweight Russian stemmer: strips common endings (max two rounds)."""
    token = token.lower().replace("ё", "е")
    for _ in range(2):
        for ending in _RU_ENDINGS:
            # Single-letter endings are only stripped from long words so that
            # "стол" stays "стол" instead of collapsing to "сто".
            min_rest = 5 if len(ending) == 1 else 4
            if token.endswith(ending) and len(token) - len(ending) >= min_rest:
                token = token[: -len(ending)]
                break
        else:
            break
    return token


def tokenize(text: str) -> List[str]:
    """Lowercased word tokens without stopwords (Cyrillic + Latin + digits)."""
    if not text:
        return []
    words = re.findall(r"[а-яёa-z0-9]{3,}", text.lower().replace("ё", "е"))
    return [w for w in words if w not in _STOPWORDS]


def stems(text: str) -> set:
    """Stemmed token set used for all similarity computations."""
    return {stem_token(t) for t in tokenize(text)} or set()


def _is_duplicate(a: str, b: str, threshold: float = 0.8) -> bool:
    """
    Duplicate detection for decisions/tasks.

    A short item contained in a longer one is a duplicate ("Подготовить
    спецификацию" vs "Подготовить спецификацию на серверы"), which plain
    Jaccard would miss.
    """
    ta, tb = stems(a), stems(b)
    if not ta or not tb:
        return False
    common = len(ta & tb)
    if common < 2:
        return False
    containment = common / min(len(ta), len(tb))
    return containment >= threshold


def _sentences(text: str, max_len: int = 400) -> List[str]:
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p and p.strip()]
    return [p for p in parts if len(p) >= 15][: max(0, 2000)]


_NEGATION_RE = re.compile(
    r"\b(?:не|нет|ни|нельзя|отказа\w*|отказ\w*|отклон\w*|отмен\w*)\b",
    re.IGNORECASE,
)


def _has_negation_mismatch(query_text: str, sentence: str) -> bool:
    """Returns True when one text is negated and the other is affirmative."""
    q_neg = bool(_NEGATION_RE.search(query_text or ""))
    s_neg = bool(_NEGATION_RE.search(sentence or ""))
    return q_neg != s_neg


def find_evidence(transcription: str, *queries: str) -> Tuple[str, bool]:
    """
    Finds the sentence of the transcript that best supports the given queries.

    Score blends coverage of the query (does this sentence contain the claimed
    actor/action?) with Jaccard similarity, so a long sentence cannot be
    "grounded" by a single accidental word. Returns ``(quote, grounded)``.
    """
    if not transcription:
        return "", False

    query_text = " ".join(q for q in queries if q)
    query_tokens = stems(query_text)
    if not query_tokens:
        return "", False

    best_quote, best_score = "", 0.0
    for sentence in _sentences(transcription):
        if _has_negation_mismatch(query_text, sentence):
            continue
        sentence_tokens = stems(sentence)
        if not sentence_tokens:
            continue
        common = len(query_tokens & sentence_tokens)
        coverage = common / len(query_tokens)
        jaccard = common / len(query_tokens | sentence_tokens)
        score = 0.6 * coverage + 0.4 * jaccard
        if score > best_score:
            best_quote, best_score = sentence, score

    if best_score >= 0.4:
        return best_quote[:600], True
    return best_quote[:600] if best_quote else "", False


# ============================================================================
# 3. Assignee normalization
# ============================================================================

_POSITION_HINTS = (
    "директор", "начальник", "руководитель", "менеджер", "инженер", "лид",
    "архитектор", "секретарь", "председатель", "заместитель", "главный",
    "специалист", "аналитик", "разработчик", "бухгалтер", "юрист", "cto",
    "cfo", "ceo", "hr", "hrd", "coo",
)


def normalize_assignee(raw: str) -> str:
    """
    Extracts a stable key for the assignee: usually a surname.

    Handles "Петров Пётр Петрович", "Петров (CTO)", "т. Петров", "Петров /
    Команда", "Иванов и Сидоров". Falls back to the cleaned raw value.
    """
    if not raw:
        return ""

    value = raw.strip()
    value = re.sub(r"[«»\"']", "", value)
    value = re.sub(r"\s*/\s*.*$", "", value)  # "Петров / Команда" -> "Петров"
    value = re.sub(r"\s+и\s+.*$", "", value)  # "Иванов и Сидоров" -> "Иванов"
    value = re.sub(r"\([^)]*\)", " ", value)

    # Drop titles: "т.", "г-н", "д.т.н."
    value = re.sub(r"\b(?:т\.|тов\.|г-н|г-жа|д\.т\.н\.|к\.т\.н\.)\b", " ", value, flags=re.IGNORECASE)

    tokens = [t for t in re.split(r"[\s,;]+", value) if t]
    tokens = [t for t in tokens if t.lower() not in _POSITION_HINTS]
    if not tokens:
        tokens = [t for t in re.split(r"[\s,;]+", raw) if t]

    if not tokens:
        return ""

    first = tokens[0]
    # "ПЕТРОВ" / "Петров" / "petrov"
    key = re.sub(r"[^а-яёa-z\-]", "", first.lower().replace("ё", "е"))
    if len(key) < 3:
        key = re.sub(r"[^а-яёa-z\-]", "", " ".join(tokens).lower().replace("ё", "е"))
    return key[:40]


# ============================================================================
# 4. Deadline parsing
# ============================================================================

_EMPTY_DEADLINES = {
    "", "-", "—", "–", "не указан", "не указана", "не указано", "не определён",
    "не определен", "нет", "отсутствует", "n/a", "н/д", "требуется уточнение",
}


def _month_from_word(word: str) -> Optional[int]:
    w = word.lower().replace("ё", "е")
    for stem, month in _RU_MONTHS.items():
        if w.startswith(stem):
            return month
    return None


def _safe_date(year: int, month: int, day: int) -> Optional[date]:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_deadline(raw: str, meeting_date: Optional[str] = None) -> Optional[str]:
    """
    Parses a free-form Russian deadline into an ISO date.

    Supported: "25.10", "25.10.2026", "25 октября", "к 15 ноября 2026",
    "до конца недели", "до конца месяца", "в пятницу", "к среде",
    "в течение недели", "через 3 дня", "не указан" (-> None).

    Dates without a year are anchored to the meeting date: a deadline that is
    more than half a year in the past is assumed to belong to the next year.
    """
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip().lower().replace("ё", "е")
    if text in _EMPTY_DEADLINES:
        return None
    if len(text) > 120:
        return None

    anchor = _parse_iso_date(meeting_date) or date.today()

    # 1. Numeric dates: 25.10, 25.10.2026, 25/10/26
    m = re.search(r"\b(\d{1,2})[.\-/](\d{1,2})(?:[.\-/](\d{2,4}))?\b", text)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
        year = _expand_year(m.group(3)) if m.group(3) else anchor.year
        resolved = _safe_date(year, month, day)
        if resolved and not m.group(3) and resolved < anchor:
            # Deadline without a year cannot be in the past: roll to next year.
            resolved = _safe_date(year + 1, month, day) or resolved
        return resolved.isoformat() if resolved else None

    # 2. "25 октября", "к 15 ноября 2026"
    m = re.search(r"\b(\d{1,2})\s+([а-я]+)(?:\s+(\d{4}))?", text)
    if m:
        month = _month_from_word(m.group(2))
        if month:
            year = int(m.group(3)) if m.group(3) else anchor.year
            resolved = _safe_date(year, month, int(m.group(1)))
            if resolved and not m.group(3) and resolved < anchor:
                resolved = _safe_date(year + 1, month, int(m.group(1))) or resolved
            return resolved.isoformat() if resolved else None

    # 3. Relative phrases
    if re.search(r"конц[ае]\s+недел", text):
        return (anchor + timedelta(days=(4 - anchor.weekday()))).isoformat()
    if re.search(r"конц[ае]\s+месяц", text):
        next_month = (anchor.replace(day=28) + timedelta(days=4)).replace(day=1)
        return (next_month - timedelta(days=1)).isoformat()
    if re.search(r"конц[ае]\s+(года|квартал)", text):
        return date(anchor.year, 12, 31).isoformat()

    m = re.search(r"через\s+(\d+)\s+(день|дня|дней|недел|месяц)", text)
    if m:
        amount = int(m.group(1))
        unit = m.group(2)
        if unit.startswith("недел"):
            return (anchor + timedelta(weeks=amount)).isoformat()
        if unit.startswith("месяц"):
            return _add_months(anchor, amount).isoformat()
        return (anchor + timedelta(days=amount)).isoformat()

    m = re.search(r"в\s+течени[еи]\s+(\d+)\s+(день|дня|дней|недел|месяц)", text)
    if m:
        return parse_deadline(f"через {m.group(1)} {m.group(2)}", anchor.isoformat())

    if re.search(r"сегодня|к\s+концу\s+дня", text):
        return anchor.isoformat()

    for weekday_stem, weekday in _WEEKDAY_STEMS:
        if re.search(rf"\b(?:в|во|к|до)\s+{weekday_stem}", text) or text.startswith(weekday_stem):
            delta = (weekday - anchor.weekday()) % 7
            if delta == 0 and re.search(r"\b(?:к|до)\b", text):
                delta = 7
            return (anchor + timedelta(days=delta)).isoformat()

    # 4. Quarter / month names alone: "в ноябре", "3 квартал"
    for word in re.findall(r"[а-я]+", text):
        month = _month_from_word(word)
        if month:
            last_day = (date(anchor.year, month, 28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
            return last_day.isoformat()

    return None


def _parse_iso_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y"):
        try:
            return datetime.strptime(value, fmt).date()
        except (ValueError, TypeError):
            continue
    return None


def _expand_year(raw: str) -> int:
    year = int(raw)
    if year < 100:
        year += 2000
    return year


def _add_months(anchor: date, months: int) -> date:
    month_index = anchor.month - 1 + months
    year = anchor.year + month_index // 12
    month = month_index % 12 + 1
    day = min(anchor.day, 28)
    return date(year, month, day)


# ============================================================================
# 5. Deterministic protocol parser
# ============================================================================

_HEADING_RE = re.compile(r"^(#{1,4})\s*(.+?)\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\|?[\s:\-|]+\|?$")
_BULLET_RE = re.compile(r"^[-*•]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^\d{1,2}[.)]\s+(.*)$")


def split_sections(protocol_text: str) -> List[Tuple[str, List[str]]]:
    """
    Splits markdown protocol into ``(heading, lines)`` pairs.

    Lines before the first heading get the empty heading.
    """
    sections: List[Tuple[str, List[str]]] = [("", [])]
    for line in (protocol_text or "").splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            sections.append((match.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    return sections


def _parse_pipe_table(lines: List[str]) -> List[List[str]]:
    """Extracts rows of a markdown pipe table (header row included)."""
    rows: List[List[str]] = []
    for line in lines:
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            if rows:
                break
            continue
        if _TABLE_SEPARATOR_RE.match(stripped):
            continue
        cells = [c.strip() for c in stripped.split("|")[1:-1]]
        rows.append(cells)
    return rows


def _column_index(headers: List[str], hints: Tuple[str, ...]) -> Optional[int]:
    for idx, header in enumerate(headers):
        normalized = re.sub(r"[^а-яa-z]", "", header.lower().replace("ё", "е"))
        if any(hint in normalized for hint in hints):
            return idx
    return None


def _clean_cell(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`]", "", value or "")).strip()


def _is_action_heading(heading: str) -> bool:
    h = heading.lower()
    return any(k in h for k in ("поручен", "решения и поручения", "задачи", "action"))


def _is_decision_heading(heading: str) -> bool:
    h = heading.lower().replace("ё", "е")
    if _is_action_heading(heading):
        return False
    # "НЕРЕШЕННЫЕ ВОПРОСЫ" are open questions, not decisions.
    if "нерешен" in h or "неразрешен" in h:
        return False
    return "решен" in h or "итог" in h


def _ground_action_item(transcription: str, task: str, assignee: str) -> Tuple[str, bool]:
    """
    Grounds an action item against the transcript.

    When an assignee is claimed, both the combined evidence check and explicit
    transcript evidence for that assignee must pass; when no assignee is
    claimed, task-only matching is used.
    """
    assignee_key = normalize_assignee(assignee)
    if not assignee_key:
        return find_evidence(transcription, task)

    quote, grounded = find_evidence(transcription, task, assignee)
    if not grounded:
        return quote, False

    assignee_tokens = stems(assignee_key)
    if assignee_tokens:
        has_assignee = bool(assignee_tokens & stems(quote))
    else:
        has_assignee = assignee_key in (quote or "").lower().replace("ё", "е")
    return quote, has_assignee


def _rows_to_action_items(rows: List[List[str]], meeting_date: Optional[str],
                         transcription: str, warnings: List[str]) -> List[ActionItemDraft]:
    if not rows:
        return []
    headers = [_clean_cell(c).lower() for c in rows[0]]
    task_idx = _column_index(headers, ("поручен", "задач", "что"))
    assignee_idx = _column_index(headers, ("ответствен", "исполнител", "кто"))
    deadline_idx = _column_index(headers, ("срок", "дедлайн", "deadline", "дата"))

    if task_idx is None:
        # Header-less table: assume "№ | Поручение | Ответственный | Срок"
        task_idx, assignee_idx, deadline_idx = 1, 2, 3
        data_rows = rows
    else:
        data_rows = rows[1:]

    items: List[ActionItemDraft] = []
    for row in data_rows:
        if len(row) <= task_idx:
            continue
        task = _clean_cell(row[task_idx])
        if not task or re.fullmatch(r"[-\s—–]*", task):
            continue
        assignee = _clean_cell(row[assignee_idx]) if assignee_idx is not None and len(row) > assignee_idx else ""
        deadline_raw = _clean_cell(row[deadline_idx]) if deadline_idx is not None and len(row) > deadline_idx else ""
        if re.fullmatch(r"[-\s—–]*", deadline_raw):
            deadline_raw = ""

        quote, grounded = _ground_action_item(transcription, task, assignee)
        items.append(ActionItemDraft(
            task=task,
            assignee=assignee,
            assignee_key=normalize_assignee(assignee),
            deadline_raw=deadline_raw,
            deadline_date=parse_deadline(deadline_raw, meeting_date),
            evidence_quote=quote,
            grounded=grounded,
            source="table",
        ))
    if not items and data_rows:
        warnings.append("Таблица поручений найдена, но строки не распознаны")
    return items


def _lines_to_decisions(lines: List[str], transcription: str) -> List[DecisionDraft]:
    decisions: List[DecisionDraft] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("|"):
            continue
        match = _BULLET_RE.match(stripped) or _NUMBERED_RE.match(stripped)
        text = match.group(1).strip() if match else ""
        if not text:
            # "Решили: ..." / "Решение: ..." without bullet
            labeled = re.match(r"^(?:решени[ея]|решили|согласовано)\s*[:\-–]\s*(.+)$", stripped, re.IGNORECASE)
            if labeled:
                text = labeled.group(1).strip()
        if not text:
            continue
        text = _clean_cell(text)
        if len(text) < 10:
            continue
        # Section placeholders must never become "decisions".
        if text.lower().strip(" .!") in _EMPTY_CONTENT:
            continue
        quote, grounded = find_evidence(transcription, text)
        decisions.append(DecisionDraft(
            text=text,
            evidence_quote=quote,
            grounded=grounded,
            source="list",
        ))
    return decisions


_DECISION_MARKERS = re.compile(
    r"\b(согласован\w*|утвержд\w*|принят[оы]|решил\w*|постановил\w*|одобрен\w*|"
    r"выделя\w*|выделить|назнач\w*|перенос\w*)\b",
    re.IGNORECASE,
)


def _decision_sentences(lines: List[str], transcription: str) -> List[DecisionDraft]:
    """
    Extracts decision-like sentences from the discussion sections.

    Only sentences containing an explicit decision verb ("согласовано",
    "утвердили", "решили"...) are kept, which keeps precision high: a protocol
    cannot invent a decision out of a neutral discussion line.
    """
    decisions: List[DecisionDraft] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("|") or stripped.startswith("#"):
            continue
        for sentence in re.split(r"(?<=[.!?…])\s+", stripped):
            sentence = _clean_cell(sentence)
            if len(sentence) < 20 or not _DECISION_MARKERS.search(sentence):
                continue
            quote, grounded = find_evidence(transcription, sentence)
            decisions.append(DecisionDraft(
                text=sentence, evidence_quote=quote, grounded=grounded, source="marker",
            ))
    return decisions


def _is_discussion_heading(heading: str) -> bool:
    h = heading.lower().replace("ё", "е")
    if "нерешен" in h or "неразрешен" in h:
        return False
    return any(key in h for key in ("обсужден", "итог", "решен", "ход"))


def extract_from_protocol(
    protocol_text: str,
    transcription: str = "",
    meeting_date: Optional[str] = None,
) -> StructuredArtifact:
    """
    Deterministic, LLM-free extraction of decisions and action items
    from a generated markdown protocol.

    The parser follows the structure the project's own prompt enforces:
    a "ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ" table plus textual decision sections.
    """
    artifact = StructuredArtifact(method="table")
    if not protocol_text:
        artifact.warnings.append("Пустой текст протокола")
        return artifact

    for heading, lines in split_sections(protocol_text):
        rows = _parse_pipe_table(lines)
        if rows and (_is_action_heading(heading) or _column_index([_clean_cell(c).lower() for c in rows[0]], ("ответствен", "срок")) is not None):
            item_rows = rows
            headers = [_clean_cell(c).lower() for c in rows[0]]
            if _column_index(headers, ("поручен", "задач")) is not None:
                item_rows = rows
            artifact.action_items.extend(
                _rows_to_action_items(item_rows, meeting_date, transcription, artifact.warnings)
            )

        if _is_decision_heading(heading) or not heading:
            artifact.decisions.extend(_lines_to_decisions(lines, transcription))
        elif _is_discussion_heading(heading):
            artifact.decisions.extend(_decision_sentences(lines, transcription))

    # Combined "РЕШЕНИЯ И ПОРУЧЕНИЯ" protocols (the format our own prompt
    # enforces) have no separate decision list: the task table *is* the decision
    # set. Derive them so the decisions registry is never silently empty.
    if not artifact.decisions and artifact.action_items:
        artifact.decisions = [
            DecisionDraft(
                text=item.task,
                evidence_quote=item.evidence_quote,
                grounded=item.grounded,
                source="derived",
            )
            for item in artifact.action_items
        ]
        artifact.warnings.append("Решения выведены из таблицы поручений (combined-раздел)")

    if not artifact.action_items:
        artifact.warnings.append("Поручения не найдены в таблице протокола")
    if not artifact.decisions:
        artifact.warnings.append("Решения не найдены в текстовых разделах протокола")

    return artifact


# ============================================================================
# 6. Meeting metadata helpers
# ============================================================================

def extract_participants(protocol_text: str, limit: int = 30) -> str:
    """
    Extracts the participant list from a protocol ("## УЧАСТНИКИ" section or a
    "Участники: ..." line). Returns a comma-separated string.
    """
    if not protocol_text:
        return ""

    names: List[str] = []
    for heading, lines in split_sections(protocol_text):
        is_participants = "участник" in heading.lower()
        for line in lines:
            stripped = re.sub(r"^[-*•\d.)\s]+", "", line.strip())
            if not stripped:
                continue
            labeled = re.match(r"^(?:участники|состав)\s*[:\-–]\s*(.+)$", stripped, re.IGNORECASE)
            if labeled:
                for part in re.split(r"[,;\n]", labeled.group(1)):
                    if part.strip():
                        names.append(_clean_cell(part))
            elif is_participants and ":" in stripped:
                # "Иванов И.И. — генеральный директор"
                names.append(_clean_cell(stripped.split("—")[0].split(":")[0]))
            elif is_participants and re.match(r"^[А-ЯЁ][а-яё]+\s+[А-ЯЁ]", stripped):
                names.append(_clean_cell(stripped.split("—")[0].split(",")[0]))

    seen: List[str] = []
    for name in names:
        name = name.strip(" .;-")
        if 2 < len(name) < 80 and name.lower() not in {n.lower() for n in seen}:
            seen.append(name)
    return ", ".join(seen[:limit])


# ============================================================================
# 7. LLM JSON adapter
# ============================================================================

def extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Extracts the first JSON object from an LLM answer (``\u0060\u0060\u0060json`` or bare)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else None
    if raw is None:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        raw = text[start:end + 1]
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning(f"Could not parse structured extraction JSON: {exc}")
        return None
    return data if isinstance(data, dict) else None


def artifact_from_llm_payload(
    payload: Optional[Dict[str, Any]],
    transcription: str = "",
    meeting_date: Optional[str] = None,
) -> Optional[StructuredArtifact]:
    """
    Validates an LLM JSON payload into :class:`StructuredArtifact`.

    Every item is re-grounded against the transcript, so an LLM cannot smuggle
    unsupported assignments into the registry: ``grounded`` is always
    recomputed locally.
    """
    if not payload:
        return None

    artifact = StructuredArtifact(method="llm")
    for raw in payload.get("decisions") or []:
        if isinstance(raw, str):
            raw = {"text": raw}
        if not isinstance(raw, dict):
            continue
        text = _clean_cell(str(raw.get("text") or raw.get("decision") or ""))
        if len(text) < 5:
            continue
        quote, grounded = find_evidence(transcription, text)
        supplied_quote = _clean_cell(str(raw.get("evidence_quote") or ""))
        if grounded and supplied_quote:
            normalized_transcript = re.sub(r"\s+", " ", transcription or "")
            quote_in_transcript = supplied_quote in normalized_transcript
            _, quote_supports_text = find_evidence(supplied_quote, text)
            if quote_in_transcript and quote_supports_text:
                quote = supplied_quote[:600]
        artifact.decisions.append(DecisionDraft(text=text, evidence_quote=quote, grounded=grounded, source="llm"))

    for raw in payload.get("action_items") or payload.get("tasks") or []:
        if not isinstance(raw, dict):
            continue
        task = _clean_cell(str(raw.get("task") or raw.get("text") or ""))
        if len(task) < 3:
            continue
        assignee = _clean_cell(str(raw.get("assignee") or ""))
        deadline_raw = _clean_cell(str(raw.get("deadline") or raw.get("deadline_raw") or ""))
        quote, grounded = _ground_action_item(transcription, task, assignee)
        artifact.action_items.append(ActionItemDraft(
            task=task,
            assignee=assignee,
            assignee_key=normalize_assignee(assignee),
            deadline_raw=deadline_raw,
            deadline_date=parse_deadline(deadline_raw, meeting_date),
            evidence_quote=quote,
            grounded=grounded,
            source="llm",
        ))

    if artifact.is_empty():
        return None
    return artifact


def merge_artifacts(primary: StructuredArtifact, fallback: StructuredArtifact) -> StructuredArtifact:
    """Merges LLM extraction with the deterministic parser, de-duplicating items."""
    merged = StructuredArtifact(method="hybrid", warnings=list(primary.warnings) + list(fallback.warnings))

    seen_items: List[Tuple[ActionItemDraft, str]] = []
    for item in list(primary.action_items) + list(fallback.action_items):
        assignee_id = item.assignee_key or normalize_assignee(item.assignee)
        match = next(
            (
                existing
                for existing, seen_assignee in seen_items
                if assignee_id == seen_assignee and _is_duplicate(item.task, existing.task)
            ),
            None,
        )
        if match is not None:
            if not match.assignee and item.assignee:
                match.assignee = item.assignee
            if not match.assignee_key and item.assignee_key:
                match.assignee_key = item.assignee_key
            if not match.deadline_raw and item.deadline_raw:
                match.deadline_raw = item.deadline_raw
            if not match.deadline_date and item.deadline_date:
                match.deadline_date = item.deadline_date
            if not match.evidence_quote and item.evidence_quote:
                match.evidence_quote = item.evidence_quote
            if not match.grounded and item.grounded:
                match.grounded = True
            continue
        seen_items.append((item, assignee_id))
        merged.action_items.append(item)

    seen_decisions: List[str] = []
    for decision in list(primary.decisions) + list(fallback.decisions):
        if any(_is_duplicate(decision.text, seen, threshold=0.9) for seen in seen_decisions):
            continue
        seen_decisions.append(decision.text)
        merged.decisions.append(decision)

    return merged


# ============================================================================
# 7. Accumulator stats (used by eval + digest)
# ============================================================================

def artifact_stats(artifact: StructuredArtifact) -> Dict[str, Any]:
    items = artifact.action_items
    return {
        "decisions": len(artifact.decisions),
        "action_items": len(items),
        "grounded_items": sum(1 for i in items if i.grounded),
        "items_with_deadline": sum(1 for i in items if i.deadline_date),
        "items_with_assignee": sum(1 for i in items if i.assignee_key),
        "grounding_rate": (sum(1 for i in items if i.grounded) / len(items) * 100.0) if items else 0.0,
        "method": artifact.method,
    }
