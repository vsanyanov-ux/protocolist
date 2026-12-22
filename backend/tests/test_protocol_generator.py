import os
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from protocol_generator import generate_docx, _extract_gost_metadata


def test_extract_gost_metadata_from_markdown_and_override():
    md = """
    ## ОБЩАЯ ИНФОРМАЦИЯ
    Организация: ООО «Ромашка»
    Дата: 22.12.2026
    Номер протокола: 42-П
    Место проведения: г. Москва
    Тема: Согласование бюджета
    Председатель: Иванов И.И.
    Секретарь: Петрова А.С.
    """
    meta = _extract_gost_metadata(md)
    assert meta["organization"] == "ООО «Ромашка»"
    assert meta["date"] == "22.12.2026"
    assert meta["reg_number"] == "42-П"
    assert meta["location"] == "г. Москва"
    assert meta["title"] == "Согласование бюджета"
    assert meta["chairperson"] == "Иванов И.И."
    assert meta["secretary"] == "Петрова А.С."

    overridden = _extract_gost_metadata(md, metadata={"reg_number": "99-П", "chairperson": "Сидоров С.С."})
    assert overridden["reg_number"] == "99-П"
    assert overridden["chairperson"] == "Сидоров С.С."
    assert overridden["secretary"] == "Петрова А.С."


def test_generate_docx_gost_r_7_0_97_2016_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    md = """
## ОБЩАЯ ИНФОРМАЦИЯ
Организация: АО «ТехноПром»
Дата: 22.12.2026
Рег. номер: 15/2026
Председатель: Смирнов А.В.
Секретарь: Козлова Е.Н.

## ПРИНЯТЫЕ РЕШЕНИЯ И ПОРУЧЕНИЯ
| № | Поручение | Ответственный | Срок исполнения |
|---|-----------|---------------|------------------|
| 1 | Подготовить отчёт | Смирнов А.В. | 25.12.2026 |
"""
    docx_path = generate_docx(md)
    assert os.path.exists(docx_path)

    doc = Document(docx_path)
    section = doc.sections[0]

    # 1. Margins (ГОСТ Р 7.0.97-2016)
    assert round(section.left_margin.cm, 1) == 3.0
    assert round(section.right_margin.cm, 1) == 1.5
    assert round(section.top_margin.cm, 1) == 2.0
    assert round(section.bottom_margin.cm, 1) == 2.0

    # 2. Top-center page numbering starting from page 2
    assert section.different_first_page_header_footer is True
    header_p = section.header.paragraphs[0]
    assert header_p.alignment == WD_ALIGN_PARAGRAPH.CENTER
    assert "PAGE" in header_p._p.xml

    # 3. Normal style: Times New Roman 14 pt
    normal = doc.styles["Normal"]
    assert normal.font.name == "Times New Roman"
    assert normal.font.size == Pt(14)

    # 4. Paragraphs content & requisites
    para_texts = [p.text for p in doc.paragraphs]
    joined = "\n".join(para_texts)
    assert "АО «ТЕХНОПРОМ»" in joined
    assert "ПРОТОКОЛ СОВЕЩАНИЯ" in joined
    assert "Председатель: Смирнов А.В." in joined
    assert "Секретарь: Козлова Е.Н." in joined

    # 5. Tables: [0] Date + Reg.Number, [1] Action items, [2] Signature block
    assert len(doc.tables) == 3

    header_tbl = doc.tables[0]
    assert "Дата: 22.12.2026" in header_tbl.cell(0, 0).text
    assert "№ 15/2026" in header_tbl.cell(0, 1).text

    action_tbl = doc.tables[1]
    assert action_tbl.cell(1, 1).text == "Подготовить отчёт"
    assert action_tbl.cell(0, 0).paragraphs[0].runs[0].font.size == Pt(12)

    sig_tbl = doc.tables[2]
    assert sig_tbl.cell(0, 0).text == "Председатель"
    assert sig_tbl.cell(0, 2).text == "Смирнов А.В."
    assert sig_tbl.cell(1, 0).text == "Секретарь"
    assert sig_tbl.cell(1, 2).text == "Козлова Е.Н."


def test_generate_docx_placeholders_and_e2e_compatibility(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    md = "## Protocol\nFormat: txt\nProvider: local"
    docx_path = generate_docx(md)
    doc = Document(docx_path)

    full_doc_text = "\n".join([p.text for p in doc.paragraphs])
    assert "Format txt" in full_doc_text
    assert "Provider local" in full_doc_text
    assert "Председатель: ____________________________" in full_doc_text
    assert "Секретарь: ____________________________" in full_doc_text

    # Header table has placeholder for reg number
    assert "№ ______________" in doc.tables[0].cell(0, 1).text
    # Signature table is last table
    sig_tbl = doc.tables[-1]
    assert sig_tbl.cell(0, 0).text == "Председатель"
    assert sig_tbl.cell(1, 0).text == "Секретарь"
