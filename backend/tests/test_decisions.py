"""Unit tests for structured decision/action-item extraction."""

import pytest

from core.decisions import (
    artifact_from_llm_payload,
    artifact_stats,
    extract_from_protocol,
    extract_json_block,
    find_evidence,
    merge_artifacts,
    normalize_assignee,
    parse_deadline,
)

MEETING_DATE = "2026-03-05"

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

## ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ
| № | Поручение | Ответственный | Срок исполнения |
|---|-----------|---------------|------------------|
| 1 | Подготовить спецификацию на серверы | Петров П.П. | к 25.10 |
| 2 | Закупка серверов | Петров | до 15 ноября |
| 3 | Оформить заявку на обучение персонала | Сидорова | до конца недели |

## ХОД ОБСУЖДЕНИЯ
Обсудили бюджет Q4.

## НЕРЕШЕННЫЕ ВОПРОСЫ
Не выявлено
"""


class TestNormalizeAssignee:
    def test_full_name(self):
        assert normalize_assignee("Петров Пётр Петрович") == "петров"

    def test_position_dropped(self):
        assert normalize_assignee("Директор Иванов") == "иванов"
        assert normalize_assignee("Петров (CTO)") == "петров"

    def test_multiple_people(self):
        assert normalize_assignee("Петров / Команда") == "петров"
        assert normalize_assignee("Иванов и Сидоров") == "иванов"

    def test_empty(self):
        assert normalize_assignee("") == ""
        assert normalize_assignee("   ") == ""


class TestParseDeadline:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("25.10", "2026-10-25"),          # no year -> current year (after meeting date)
            ("25.10.2027", "2027-10-25"),
            ("15 ноября", "2026-11-15"),
            ("к 15 ноября 2026", "2026-11-15"),
            ("до 15.11", "2026-11-15"),
            ("не указан", None),
            ("Не указан", None),
            ("-", None),
            ("", None),
        ],
    )
    def test_absolute(self, raw, expected):
        assert parse_deadline(raw, MEETING_DATE) == expected

    def test_end_of_week(self):
        # 2026-03-05 is Thursday -> end of week is Friday 2026-03-06
        assert parse_deadline("до конца недели", MEETING_DATE) == "2026-03-06"

    def test_next_weekday(self):
        # Thursday 2026-03-05 + "к среде" -> 2026-03-11
        assert parse_deadline("к среде", MEETING_DATE) == "2026-03-11"

    def test_relative_days(self):
        assert parse_deadline("через 3 дня", MEETING_DATE) == "2026-03-08"

    def test_deadline_before_meeting_rolls_to_next_year(self):
        assert parse_deadline("10 января", "2026-12-20") == "2027-01-10"

    def test_garbage_is_none(self):
        assert parse_deadline("как получится", MEETING_DATE) is None


class TestDeterministicExtraction:
    def test_extracts_all_items(self):
        artifact = extract_from_protocol(PROTOCOL, TRANSCRIPT, MEETING_DATE)
        assert len(artifact.action_items) == 3
        tasks = " ".join(item.task for item in artifact.action_items)
        assert "спецификацию" in tasks
        assert "Закупка серверов" in tasks

        first = artifact.action_items[0]
        assert first.assignee_key == "петров"
        assert first.deadline_date == "2026-10-25"
        assert first.grounded is True
        assert "спецификац" in first.evidence_quote.lower()
        assert first.source == "table"

    def test_decisions_from_text_section(self):
        protocol = PROTOCOL.replace(
            "## НЕРЕШЕННЫЕ ВОПРОСЫ",
            "## ПРИНЯТЫЕ РЕШЕНИЯ\n- Выделить 3.5 млн рублей на закупку серверов\n"
            "- Выделить 800 тыс рублей на обучение персонала\n\n## НЕРЕШЕННЫЕ ВОПРОСЫ",
        )
        artifact = extract_from_protocol(protocol, TRANSCRIPT, MEETING_DATE)
        assert len(artifact.decisions) == 2
        assert artifact.decisions[0].grounded is True

    def test_no_items_reports_warning(self):
        artifact = extract_from_protocol("Совещание прошло, решений нет.", TRANSCRIPT, MEETING_DATE)
        assert artifact.action_items == []
        assert any("Поручения не найдены" in w for w in artifact.warnings)

    def test_empty_protocol(self):
        artifact = extract_from_protocol("", TRANSCRIPT, MEETING_DATE)
        assert artifact.is_empty()
        assert artifact.warnings

    def test_deadline_not_invented(self):
        protocol = PROTOCOL.replace("к 25.10", "Не указан")
        artifact = extract_from_protocol(protocol, TRANSCRIPT, MEETING_DATE)
        assert artifact.action_items[0].deadline_date is None


class TestGrounding:
    def test_matching_sentence_found(self):
        quote, grounded = find_evidence(TRANSCRIPT, "Петров спецификация")
        assert grounded is True
        assert "Петров" in quote

    def test_hallucinated_item_not_grounded(self):
        quote, grounded = find_evidence(TRANSCRIPT, "уволить Петрова", "Сидоров")
        assert grounded is False

    def test_empty_transcript(self):
        assert find_evidence("", "любая задача") == ("", False)


class TestLlmPayload:
    def test_payload_parsed_and_grounded_locally(self):
        payload = {
            "decisions": [{"text": "Выделить 3.5 млн рублей на закупку серверов"}],
            "action_items": [
                {"task": "Подготовить спецификацию на серверы", "assignee": "Петров", "deadline": "25.10"},
                {"task": "Уволить всех сотрудников", "assignee": "Петров", "deadline": "завтра"},
            ],
        }
        artifact = artifact_from_llm_payload(payload, TRANSCRIPT, MEETING_DATE)
        assert artifact is not None
        assert artifact.method == "llm"
        supported, hallucinated = artifact.action_items
        assert supported.grounded is True
        assert supported.assignee_key == "петров"
        assert supported.deadline_date == "2026-10-25"
        # The LLM cannot mark an unsupported task as grounded.
        assert hallucinated.grounded is False

    def test_invalid_payload(self):
        assert artifact_from_llm_payload(None) is None
        assert artifact_from_llm_payload({"decisions": [], "action_items": []}) is None

    def test_json_block_parsing(self):
        text = 'Вот результат:\n```json\n{"decisions": [{"text": "Тестовое решение"}]}\n```'
        assert extract_json_block(text)["decisions"][0]["text"] == "Тестовое решение"
        assert extract_json_block("no json here") is None


class TestMerge:
    def test_dedupes_similar_items(self):
        from core.decisions import ActionItemDraft, DecisionDraft, StructuredArtifact

        primary = StructuredArtifact(
            method="llm",
            action_items=[ActionItemDraft(task="Подготовить спецификацию", assignee="Петров", grounded=True)],
        )
        fallback = StructuredArtifact(
            method="table",
            action_items=[
                ActionItemDraft(task="Подготовить спецификацию на серверы", assignee="Петров", grounded=True),
                ActionItemDraft(task="Закупка серверов", assignee="Петров"),
            ],
        )
        merged = merge_artifacts(primary, fallback)
        assert merged.method == "hybrid"
        assert len(merged.action_items) == 2

    def test_stats(self):
        artifact = extract_from_protocol(PROTOCOL, TRANSCRIPT, MEETING_DATE)
        stats = artifact_stats(artifact)
        assert stats["action_items"] == 3
        assert stats["items_with_deadline"] == 3
        assert stats["grounding_rate"] > 0
