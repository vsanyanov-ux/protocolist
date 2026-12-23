import os
import datetime
import re
from typing import Optional, Dict, Any, List
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BLACK = RGBColor(0, 0, 0)
GRAY_MUTED = RGBColor(90, 90, 90)
DARK_RED = RGBColor(150, 0, 0)
FONT_NAME = "Times New Roman"
BODY_FONT_SIZE_PT = 14
TABLE_FONT_SIZE_PT = 12


def _set_run_font(
    run,
    size_pt: int = BODY_FONT_SIZE_PT,
    bold: bool = False,
    italic: bool = False,
    color: Optional[RGBColor] = BLACK,
    font_name: str = FONT_NAME,
) -> None:
    """Apply consistent Times New Roman typography including OOXML rFonts."""
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color

    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), font_name)


def add_page_number(run) -> None:
    """Helper to add page numbers via OOXML."""
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")

    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"

    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")

    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def _remove_table_borders(table) -> None:
    """Remove all borders from a layout table (used for ГОСТ header/signature blocks)."""
    tblPr = table._tbl.tblPr
    borders = tblPr.find(qn("w:tblBorders"))
    if borders is not None:
        tblPr.remove(borders)
    borders = OxmlElement("w:tblBorders")
    for border_name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement(f"w:{border_name}")
        border.set(qn("w:val"), "none")
        border.set(qn("w:sz"), "0")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), "auto")
        borders.append(border)
    later_tags = {
        qn("w:shd"),
        qn("w:tblLayout"),
        qn("w:tblCellMar"),
        qn("w:tblLook"),
        qn("w:tblCaption"),
        qn("w:tblDescription"),
        qn("w:tblPrChange"),
    }
    insert_idx = next((i for i, child in enumerate(tblPr) if child.tag in later_tags), None)
    if insert_idx is not None:
        tblPr.insert(insert_idx, borders)
    else:
        tblPr.append(borders)


def _extract_gost_metadata(content: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Extract ГОСТ Р 7.0.97-2016 requisites from protocol text and optional metadata dict."""
    meta: Dict[str, str] = {
        "organization": "",
        "date": datetime.datetime.now().strftime("%d.%m.%Y"),
        "reg_number": "",
        "location": "",
        "title": "",
        "chairperson": "",
        "secretary": "",
    }

    patterns = {
        "organization": r"^(?:\*{0,2})(?:организация|учреждение|компания)(?:\*{0,2})\s*[:–-]\s*(.+)$",
        "date": r"^(?:\*{0,2})(?:дата(?:\s+проведения|\s+совещания|\s+документа)?)(?:\*{0,2})\s*[:–-]\s*(.+)$",
        "reg_number": r"^(?:\*{0,2})(?:рег\.?\s*номер|регистрационный\s+номер|номер\s+протокола|№)(?:\*{0,2})\s*[:–-]?\s*(.+)$",
        "location": r"^(?:\*{0,2})(?:место\s+проведения|место\s+составления|город)(?:\*{0,2})\s*[:–-]\s*(.+)$",
        "title": r"^(?:\*{0,2})(?:тема(?:\s+совещания)?|заголовок)(?:\*{0,2})\s*[:–-]\s*(.+)$",
        "chairperson": r"^(?:\*{0,2})(?:председатель(?:ствующий)?)(?:\*{0,2})\s*[:–-]\s*(.+)$",
        "secretary": r"^(?:\*{0,2})(?:секретарь)(?:\*{0,2})\s*[:–-]\s*(.+)$",
    }

    for line in content.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        cleaned_no_bullets = re.sub(r"^[-*•]\s*", "", cleaned)
        for key, pattern in patterns.items():
            if meta[key] and key != "date":
                continue
            m = re.match(pattern, cleaned_no_bullets, re.IGNORECASE)
            if m:
                val = re.sub(r"\*{1,2}", "", m.group(1)).strip()
                if val and val not in ("-", "—", "Не указан", "не указан"):
                    meta[key] = val

    if metadata:
        for key in meta:
            val = metadata.get(key)
            if val is not None and str(val).strip():
                meta[key] = str(val).strip()

    return meta


def extract_protocol_metadata(content: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """
    Public accessor for ГОСТ requisites detection.

    Used by the decision registry to link a meeting to its organization/title,
    so the registry keeps the same metadata as the DOCX document.
    """
    return _extract_gost_metadata(content, metadata=metadata)


def _configure_gost_page_and_styles(doc: Document) -> None:
    """Configure A4 margins, ГОСТ Р 7.0.97-2016 top-center page numbers, and 14 pt Times New Roman."""
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(3.0)   # Под сшивку (ГОСТ Р 7.0.97-2016 п. 3.3)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    # ГОСТ Р 7.0.97-2016 п. 5.1: нумерация страниц посередине верхнего поля начиная со 2-й страницы
    section.different_first_page_header_footer = True

    header = section.header
    header_p = header.paragraphs[0]
    header_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page_run = header_p.add_run()
    _set_run_font(page_run, size_pt=12, color=BLACK)
    add_page_number(page_run)

    # Корпоративная отметка конфиденциальности в нижнем колонтитуле (1-я и последующие страницы)
    for footer in (section.first_page_footer, section.footer):
        footer_p = footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        conf_run = footer_p.add_run("КОНФИДЕНЦИАЛЬНО")
        _set_run_font(conf_run, size_pt=9, bold=True, color=DARK_RED)

    # Базовый стиль документа: Times New Roman 14 pt (ГОСТ Р 7.0.97-2016 п. 3.4-3.5)
    style = doc.styles["Normal"]
    style.font.name = FONT_NAME
    style.font.size = Pt(BODY_FONT_SIZE_PT)
    style.font.color.rgb = BLACK
    rPr = style.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT_NAME)

    paragraph_format = style.paragraph_format
    paragraph_format.line_spacing = 1.15
    paragraph_format.space_after = Pt(6)


def _add_gost_header_block(doc: Document, meta: Dict[str, str]) -> None:
    """Render ГОСТ Р 7.0.97-2016 header requisites: organization, title, date/reg.no, chair/secretary."""
    # Реквизит 05: Наименование организации (если задано)
    if meta["organization"]:
        org_p = doc.add_paragraph()
        org_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        org_p.paragraph_format.space_after = Pt(8)
        run_org = org_p.add_run(meta["organization"].upper())
        _set_run_font(run_org, size_pt=14, bold=True, color=BLACK)

    # Реквизит 09: Наименование вида документа
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before = Pt(4)
    title_p.paragraph_format.space_after = Pt(10)
    run_title = title_p.add_run("ПРОТОКОЛ СОВЕЩАНИЯ")
    _set_run_font(run_title, size_pt=16, bold=True, color=BLACK)

    # Реквизиты 10 (Дата) и 11 (Регистрационный номер) на одной строке
    meta_table = doc.add_table(rows=1, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_table.autofit = False
    _remove_table_borders(meta_table)
    meta_table.columns[0].width = Cm(8.25)
    meta_table.columns[1].width = Cm(8.25)

    left_cell = meta_table.cell(0, 0)
    right_cell = meta_table.cell(0, 1)

    p_date = left_cell.paragraphs[0]
    p_date.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_date.paragraph_format.space_after = Pt(2)
    r_date_lbl = p_date.add_run("Дата: ")
    _set_run_font(r_date_lbl, size_pt=BODY_FONT_SIZE_PT, bold=True)
    r_date_val = p_date.add_run(meta["date"])
    _set_run_font(r_date_val, size_pt=BODY_FONT_SIZE_PT)

    p_reg = right_cell.paragraphs[0]
    p_reg.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_reg.paragraph_format.space_after = Pt(2)
    reg_display = meta["reg_number"] if meta["reg_number"] else "______________"
    r_reg_lbl = p_reg.add_run("№ ")
    _set_run_font(r_reg_lbl, size_pt=BODY_FONT_SIZE_PT, bold=True)
    r_reg_val = p_reg.add_run(reg_display)
    _set_run_font(r_reg_val, size_pt=BODY_FONT_SIZE_PT)

    # Реквизит 13: Место составления (если указано)
    if meta["location"]:
        loc_p = doc.add_paragraph()
        loc_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        loc_p.paragraph_format.space_after = Pt(4)
        r_loc_lbl = loc_p.add_run("Место проведения: ")
        _set_run_font(r_loc_lbl, size_pt=BODY_FONT_SIZE_PT, bold=True)
        r_loc_val = loc_p.add_run(meta["location"])
        _set_run_font(r_loc_val, size_pt=BODY_FONT_SIZE_PT)

    # Реквизит 17: Заголовок к тексту (тема совещания)
    if meta["title"]:
        subj_p = doc.add_paragraph()
        subj_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        subj_p.paragraph_format.space_before = Pt(4)
        subj_p.paragraph_format.space_after = Pt(6)
        r_subj = subj_p.add_run(meta["title"])
        _set_run_font(r_subj, size_pt=BODY_FONT_SIZE_PT, bold=True)

    # Вводная часть протокола: Председатель и Секретарь
    chair_display = meta["chairperson"] if meta["chairperson"] else "____________________________"
    sec_display = meta["secretary"] if meta["secretary"] else "____________________________"

    for label, value in (("Председатель: ", chair_display), ("Секретарь: ", sec_display)):
        p_role = doc.add_paragraph()
        p_role.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_role.paragraph_format.space_after = Pt(3)
        r_lbl = p_role.add_run(label)
        _set_run_font(r_lbl, size_pt=BODY_FONT_SIZE_PT, bold=True)
        r_val = p_role.add_run(value)
        _set_run_font(r_val, size_pt=BODY_FONT_SIZE_PT)

    # Разделитель перед основным текстом
    p_sep = doc.add_paragraph()
    p_sep.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sep.paragraph_format.space_after = Pt(8)
    run_sep = p_sep.add_run("_" * 68)
    _set_run_font(run_sep, size_pt=10, color=GRAY_MUTED)


def _add_gost_signature_block(doc: Document, meta: Dict[str, str]) -> None:
    """Render ГОСТ Р 7.0.97-2016 signature block (Председатель / Секретарь)."""
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(14)
    spacer.paragraph_format.space_after = Pt(4)

    sig_table = doc.add_table(rows=2, cols=3)
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig_table.autofit = False
    _remove_table_borders(sig_table)

    col_widths = (Cm(5.5), Cm(5.0), Cm(6.0))
    for i, width in enumerate(col_widths):
        sig_table.columns[i].width = width

    chair_name = meta["chairperson"] if meta["chairperson"] else "______________________"
    sec_name = meta["secretary"] if meta["secretary"] else "______________________"

    rows_data = [
        ("Председатель", "__________________", chair_name),
        ("Секретарь", "__________________", sec_name),
    ]

    for r_idx, (role, sign_line, full_name) in enumerate(rows_data):
        for c_idx, text_val in enumerate((role, sign_line, full_name)):
            cell = sig_table.cell(r_idx, c_idx)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            if c_idx == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            elif c_idx == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            run = p.add_run(text_val)
            _set_run_font(run, size_pt=BODY_FONT_SIZE_PT, bold=(c_idx == 0))


def _finalize_table(doc_obj: Document, data: List[List[str]]) -> None:
    """Render a 4-column action-item table in ГОСТ style (12 pt Times New Roman)."""
    if not data:
        return
    table = doc_obj.add_table(rows=len(data), cols=4)
    table.style = "Table Grid"
    table.autofit = False

    widths = [Cm(1.2), Cm(8.8), Cm(3.3), Cm(3.2)]
    for i, width in enumerate(widths):
        table.columns[i].width = width

    for r_idx, row_data in enumerate(data):
        for c_idx, cell_data in enumerate(row_data):
            if c_idx >= 4:
                continue
            cell = table.cell(r_idx, c_idx)
            p = cell.paragraphs[0]
            p.clear()
            run = p.add_run(str(cell_data))
            if r_idx == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "E9E9E9")
                tcPr.append(shd)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _set_run_font(run, size_pt=TABLE_FONT_SIZE_PT, bold=True)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                _set_run_font(run, size_pt=TABLE_FONT_SIZE_PT)
    doc_obj.add_paragraph("")


def generate_docx(content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Generate an official DOCX protocol compliant with ГОСТ Р 7.0.97-2016."""
    doc = Document()

    _configure_gost_page_and_styles(doc)
    meta = _extract_gost_metadata(content, metadata=metadata)
    _add_gost_header_block(doc, meta)

    lines = content.split("\n")
    table_data: List[List[str]] = []

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue

        # Skip "Краткий отчет" header (case-insensitive, ignores markdown)
        clean_text_for_skip = re.sub(r"[\*#_]+", "", line_stripped).strip()
        if re.search(r"^краткий отчет$", clean_text_for_skip, re.IGNORECASE):
            continue

        # Table detection
        if line_stripped.startswith("|") and line_stripped.endswith("|"):
            if re.match(r"^[|\-\s:]+$", line_stripped):
                continue

            cols = [col.strip() for col in line_stripped.split("|")[1:-1]]
            if len(cols) > 4:
                cols = cols[:4]
            while len(cols) < 4:
                cols.append("-")
            table_data.append(cols)
            continue

        if table_data:
            _finalize_table(doc, table_data)
            table_data = []

        # Heading detection
        if line_stripped.startswith("##"):
            h_text = line_stripped.replace("#", "").strip().upper()
            h_p = doc.add_paragraph()
            h_p.paragraph_format.space_before = Pt(8)
            h_p.paragraph_format.space_after = Pt(4)
            run_h = h_p.add_run(h_text)
            _set_run_font(run_h, size_pt=BODY_FONT_SIZE_PT, bold=True)
            continue

        # Label / Subheading detection (e.g. "Topic:", "**Topic:**", "Title –")
        match_label = re.match(r"^(\**)([\w\sа-яА-ЯёЁ\(\)\.]+)([:–])(\**)\s*(.*)$", line_stripped)
        if match_label:
            label_text = match_label.group(2).strip()
            remaining_text = match_label.group(5).strip()

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            run_lbl = p.add_run(label_text)
            _set_run_font(run_lbl, size_pt=BODY_FONT_SIZE_PT, bold=True)

            if remaining_text:
                run_rest = p.add_run(" " + remaining_text)
                _set_run_font(run_rest, size_pt=BODY_FONT_SIZE_PT)
        else:
            p_text = re.sub(r"\*\*(.*?)\*\*", r"\1", line_stripped)
            p_text = p_text.replace("__", "").strip()
            if p_text:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.first_line_indent = Cm(1.25)
                run_p = p.add_run(p_text)
                _set_run_font(run_p, size_pt=BODY_FONT_SIZE_PT)

    if table_data:
        _finalize_table(doc, table_data)

    _add_gost_signature_block(doc, meta)

    temp_dir = "temp_protocols"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    # Prefer the pipeline file_id: concurrent runs would otherwise collide on
    # the same second-resolution timestamp.
    file_id = str((metadata or {}).get("file_id") or "").strip()
    if file_id and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", file_id):
        filename = f"Protocol_{file_id}.docx"
    else:
        filename = f"Protocol_Enterprise_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    filepath = os.path.join(temp_dir, filename)
    doc.save(filepath)

    return filepath
