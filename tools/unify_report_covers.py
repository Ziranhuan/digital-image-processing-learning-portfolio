from __future__ import annotations

import os
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Pt


SEMESTER_TEXT = "（2026年1月）"
COLLEGE_LINE = "学    院：际銮书院    系：人工智能"
CLASS_LINE = "专业班级：人工智能实验班2301班"
STUDENT_LINE = "学生姓名：魏焕诚    学号：9109223047"
TEACHER_LINE = "指导教师：万文博、季翔"


def find_reports_dir() -> Path:
    cwd = Path.cwd()
    candidates = []
    for path in cwd.rglob("*"):
        if path.is_dir() and any(x.suffix.lower() == ".docx" for x in path.iterdir()):
            candidates.append(path)

    filtered = [p for p in candidates if "实验报告" in p.name]
    if filtered:
        return sorted(filtered, key=lambda p: len(str(p)))[0]
    if candidates:
        return sorted(candidates, key=lambda p: len(str(p)))[0]
    raise FileNotFoundError("未找到包含 docx 报告的目录")


def delete_paragraph(paragraph) -> None:
    element = paragraph._element
    parent = element.getparent()
    parent.remove(element)
    paragraph._p = paragraph._element = None


def set_run_font(run, size: int, bold: bool = False) -> None:
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def style_cover_paragraph(paragraph, size: int, bold: bool = False, spacing_after: int = 0) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(spacing_after)
    paragraph.paragraph_format.space_before = Pt(0)
    for run in paragraph.runs:
        set_run_font(run, size=size, bold=bold)


def insert_cover(first_paragraph, title: str, exp_date: str) -> None:
    items = [
        {"kind": "page_break"},
        {"text": SEMESTER_TEXT, "size": 14, "bold": False, "spacing_after": 0},
        {"text": "", "size": 12, "bold": False, "spacing_after": 0},
        {"text": f"实验日期：{exp_date}", "size": 14, "bold": False, "spacing_after": 4},
        {"text": TEACHER_LINE, "size": 14, "bold": False, "spacing_after": 4},
        {"text": STUDENT_LINE, "size": 14, "bold": False, "spacing_after": 4},
        {"text": CLASS_LINE, "size": 14, "bold": False, "spacing_after": 4},
        {"text": COLLEGE_LINE, "size": 14, "bold": False, "spacing_after": 10},
        {"text": "", "size": 12, "bold": False, "spacing_after": 0},
        {"text": title, "size": 18, "bold": True, "spacing_after": 10},
        {"text": "", "size": 12, "bold": False, "spacing_after": 0},
        {"text": "实验报告", "size": 22, "bold": True, "spacing_after": 12},
        {"text": "《数字图像处理》", "size": 18, "bold": True, "spacing_after": 8},
        {"text": "NANCHANG UNIVERSITY", "size": 16, "bold": True, "spacing_after": 20},
    ]

    for item in reversed(items):
        if item.get("kind") == "page_break":
            paragraph = first_paragraph.insert_paragraph_before("")
            run = paragraph.add_run()
            run.add_break(WD_BREAK.PAGE)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue

        paragraph = first_paragraph.insert_paragraph_before(item["text"])
        style_cover_paragraph(
            paragraph,
            size=item["size"],
            bold=item["bold"],
            spacing_after=item["spacing_after"],
        )


def extract_date(text: str) -> str:
    match = re.search(r"实验日期：\s*([0-9/]+)", text)
    return match.group(1) if match else ""


def normalize_report(path: Path) -> None:
    document = Document(path)

    title = ""
    exp_date = ""
    first_body_idx = None

    for idx, paragraph in enumerate(document.paragraphs[:12]):
        text = paragraph.text.strip()
        if text.startswith("实验") and " " in text:
            title = text
        if "实验日期：" in text:
            exp_date = extract_date(text)
        if text.startswith("（一）实验目的"):
            first_body_idx = idx
            break

    if not title or first_body_idx is None:
        raise ValueError(f"无法识别报告首页结构：{path}")

    for paragraph in list(document.paragraphs[:first_body_idx]):
        delete_paragraph(paragraph)

    body_first = document.paragraphs[0]
    insert_cover(body_first, title=title, exp_date=exp_date)
    document.save(path)


def main() -> None:
    reports_dir = find_reports_dir()
    for path in sorted(reports_dir.glob("*.docx")):
        normalize_report(path)
        print(f"updated: {path}")


if __name__ == "__main__":
    main()
