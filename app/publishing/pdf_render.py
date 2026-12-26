"""Render the package into three teacher-facing PDFs with ReportLab.

  * Lesson Plan     - the sequence, one page-block per period
  * Teacher Guide   - scripts, board notes, activities, misconceptions
  * Assessment Book - the paper, then the answer key and rubrics
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

from app.schemas.package import TeacherKnowledgePackage

ACCENT = colors.HexColor("#1f4e79")
MUTED = colors.HexColor("#5a6472")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=20,
                                textColor=ACCENT, spaceAfter=4),
        "subtitle": ParagraphStyle("st", parent=base["Normal"], fontSize=10.5,
                                   textColor=MUTED, spaceAfter=14),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontSize=14,
                             textColor=ACCENT, spaceBefore=14, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=11.5,
                             textColor=colors.black, spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontSize=9.8,
                               leading=14, alignment=TA_LEFT),
        "mono": ParagraphStyle("m", parent=base["BodyText"], fontName="Courier",
                               fontSize=8.6, leading=12,
                               backColor=colors.HexColor("#f4f6f8")),
        "cell": ParagraphStyle("c", parent=base["Normal"], fontSize=8.4, leading=10.5),
        "cell_head": ParagraphStyle("ch", parent=base["Normal"], fontSize=8.4,
                                    leading=10.5, textColor=colors.white),
        "note": ParagraphStyle("n", parent=base["BodyText"], fontSize=9,
                               textColor=MUTED, leading=12),
    }


def _esc(text: Any) -> str:
    s = "" if text is None else str(text)
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace("\n", "<br/>"))


def _bullets(items: list[str], st: dict, style: str = "body") -> ListFlowable:
    """Bullets of plain text. Everything is escaped, so nothing in it can be markup."""
    return _markup_bullets([_esc(i) for i in items or []], st, style)


def _markup_bullets(items: list[str], st: dict, style: str = "body") -> ListFlowable:
    """Bullets that carry our own <b>/<br/>. The caller escapes the content inside."""
    return ListFlowable(
        [ListItem(Paragraph(i, st[style]), leftIndent=10) for i in items or ["-"]],
        bulletType="bullet", start="•", leftIndent=12,
    )


def _doc(path: Path, title: str) -> SimpleDocTemplate:
    return SimpleDocTemplate(
        str(path), pagesize=A4, title=title,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
    )


def _header(pkg: TeacherKnowledgePackage, st: dict, doc_title: str) -> list:
    c = pkg.classification
    return [
        Paragraph(_esc(doc_title), st["title"]),
        Paragraph(
            f"{_esc(c.subject)} &nbsp;•&nbsp; {_esc(c.grade)} &nbsp;•&nbsp; "
            f"{_esc(c.topic)} &nbsp;•&nbsp; {_esc(c.difficulty)} &nbsp;•&nbsp; "
            f"source: {_esc(pkg.document.filename)}",
            st["subtitle"],
        ),
    ]


# ---------------------------------------------------------------------------
def lesson_plan_pdf(pkg: TeacherKnowledgePackage, path: Path) -> Path:
    st = _styles()
    story = _header(pkg, st, "Lesson Plan")
    plan = pkg.teaching_plan

    # ReportLab never wraps a plain string in a cell; a Paragraph wraps to the column.
    rows = [[Paragraph(h, st["cell_head"])
             for h in ("#", "Period", "Min", "Bloom", "Concepts")]] + [
        [Paragraph(_esc(value), st["cell"])
         for value in (p.period_number, p.title, p.duration_minutes, p.bloom_focus,
                       ", ".join(p.concepts_covered))]
        for p in plan.periods
    ]
    tbl = Table(rows, colWidths=[10 * mm, 52 * mm, 14 * mm, 22 * mm, 76 * mm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9d2dc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [
        Paragraph(f"{plan.period_count} periods &nbsp;•&nbsp; {plan.total_minutes} "
                  f"minutes total", st["h2"]),
        tbl, Spacer(1, 8),
        Paragraph("Why this sequence", st["h1"]),
        Paragraph(_esc(plan.sequencing_rationale), st["body"]),
    ]
    if plan.pacing_notes:
        story += [Paragraph("Pacing notes", st["h2"]),
                  Paragraph(_esc(plan.pacing_notes), st["body"])]
    if plan.prerequisite_recap_needed:
        story += [Paragraph("Recap before starting", st["h2"]),
                  _bullets(plan.prerequisite_recap_needed, st)]

    story.append(Paragraph("Learning objectives", st["h1"]))
    story.append(_bullets(pkg.knowledge.learning_objectives, st))

    for p in plan.periods:
        block = [
            Paragraph(f"Period {p.period_number}: {_esc(p.title)}", st["h1"]),
            Paragraph(f"{p.duration_minutes} min &nbsp;•&nbsp; Bloom focus: "
                      f"{_esc(p.bloom_focus)}", st["note"]),
            Paragraph("Objectives", st["h2"]), _bullets(p.objectives, st),
            Paragraph("Strategy", st["h2"]),
            Paragraph(_esc(p.pedagogical_strategy or p.rationale), st["body"]),
        ]
        story.append(KeepTogether(block))

    _doc(path, "Lesson Plan").build(story)
    return path


def teacher_guide_pdf(pkg: TeacherKnowledgePackage, path: Path) -> Path:
    st = _styles()
    story = _header(pkg, st, "Teacher Guide")
    acts = {a.activity_id: a for a in pkg.activities.activities}

    for content in pkg.classroom_content:
        period = next((p for p in pkg.teaching_plan.periods
                       if p.period_number == content.period_number), None)
        story.append(Paragraph(
            f"Period {content.period_number}: "
            f"{_esc(period.title if period else '')}", st["h1"]))

        story += [Paragraph("Entry ticket", st["h2"]),
                  Paragraph(_esc(content.entry_ticket), st["body"]),
                  Paragraph("Teacher script", st["h2"]),
                  Paragraph(_esc(content.teacher_script), st["body"]),
                  Paragraph("Blackboard notes", st["h2"]),
                  Paragraph(_esc("\n".join(content.blackboard_notes)), st["mono"])]

        act = acts.get(content.classroom_activity_ref or "")
        if act:
            story += [
                Paragraph(f"Activity: {_esc(act.title)}", st["h2"]),
                Paragraph(f"{_esc(act.kind)} &nbsp;•&nbsp; {act.duration_minutes} min "
                          f"&nbsp;•&nbsp; {_esc(act.grouping)}", st["note"]),
                Paragraph(f"<b>Materials:</b> {_esc(', '.join(act.materials_needed))}",
                          st["body"]),
                _bullets(act.teacher_instructions, st),
                Paragraph(f"<b>Student task:</b> {_esc(act.student_task)}", st["body"]),
                Paragraph(f"<b>Success criteria:</b> "
                          f"{_esc('; '.join(act.success_criteria))}", st["body"]),
            ]
            if act.low_resource_variant:
                story.append(Paragraph(f"<b>Low-resource variant:</b> "
                                       f"{_esc(act.low_resource_variant)}", st["note"]))

        if content.checkpoint_questions:
            story.append(Paragraph("Checkpoint questions", st["h2"]))
            story.append(_markup_bullets(
                [f"<b>{_esc(q.question)}</b><br/>Expected: {_esc(q.expected_answer)}"
                 + (f"<br/><i>If they struggle:</i> {_esc(q.if_students_struggle)}"
                    if q.if_students_struggle else "")
                 for q in content.checkpoint_questions], st))

        story += [Paragraph("Exit ticket", st["h2"]),
                  Paragraph(_esc(content.exit_ticket), st["body"]),
                  Paragraph("Homework", st["h2"]),
                  Paragraph(_esc(content.homework), st["body"]),
                  Paragraph("Mentor moment", st["h2"]),
                  Paragraph(_esc(content.mentor_moment), st["note"]),
                  PageBreak()]

    story.append(Paragraph("Anticipated learning gaps", st["h1"]))
    for g in pkg.gap_analysis.gaps:
        story.append(KeepTogether([
            Paragraph(f"[{g.severity.upper()}] {_esc(g.misconception)}", st["h2"]),
            Paragraph(f"<b>Why it forms:</b> {_esc(g.why_it_happens)}", st["body"]),
            Paragraph(f"<b>Diagnostic:</b> {_esc(g.diagnostic_question)}<br/>"
                      f"<b>Correct response:</b> {_esc(g.diagnostic_answer)}", st["body"]),
            Paragraph(f"<b>Remedy ({g.remediation_time_minutes} min):</b> "
                      f"{_esc(g.remedial_action)}", st["body"]),
        ]))

    _doc(path, "Teacher Guide").build(story)
    return path


def assessment_book_pdf(pkg: TeacherKnowledgePackage, path: Path) -> Path:
    st = _styles()
    a = pkg.assessment
    story = _header(pkg, st, "Assessment Book")
    story.append(Paragraph(
        f"{_esc(a.title)} &nbsp;•&nbsp; {a.total_marks} marks &nbsp;•&nbsp; "
        f"{a.suggested_duration_minutes} minutes", st["h2"]))

    story.append(Paragraph("Question paper", st["h1"]))
    for i, item in enumerate(a.items, start=1):
        block = [Paragraph(
            f"<b>Q{i}.</b> ({item.marks} mark{'s' if item.marks != 1 else ''}) "
            f"{_esc(item.question)}", st["body"])]
        if item.options:
            block.append(_bullets(
                [f"({chr(97 + j)}) {_esc(o)}" for j, o in enumerate(item.options)], st))
        story.append(KeepTogether(block))
        story.append(Spacer(1, 4))

    story += [PageBreak(), Paragraph("Answer key and rubrics", st["h1"])]
    for i, item in enumerate(a.items, start=1):
        block = [
            Paragraph(f"<b>Q{i}</b> &nbsp;<font color='#5a6472'>"
                      f"{_esc(item.item_type)} / {_esc(item.bloom_level)} / "
                      f"{_esc(item.difficulty)} / tests: "
                      f"{_esc(', '.join(item.concepts_tested))}</font>", st["note"]),
            Paragraph(f"<b>Answer:</b> {_esc(item.answer_key)}", st["body"]),
        ]
        if item.solution_steps:
            block.append(Paragraph(f"<b>Working:</b> {_esc(item.solution_steps)}",
                                   st["mono"]))
        if item.rubric:
            block.append(Paragraph("<b>Rubric</b>", st["body"]))
            block.append(_bullets(item.rubric, st))
        story.append(KeepTogether(block))
        story.append(Spacer(1, 6))

    if a.marking_guidance:
        story += [Paragraph("Marking guidance", st["h1"]),
                  Paragraph(_esc(a.marking_guidance), st["body"])]

    if a.formative_items:
        story += [PageBreak(), Paragraph("Formative in-class checks", st["h1"])]
        for item in a.formative_items:
            story.append(Paragraph(
                f"<b>{_esc(item.item_id)}.</b> {_esc(item.question)}<br/>"
                f"<i>Expected:</i> {_esc(item.answer_key)}", st["body"]))
            story.append(Spacer(1, 3))

    _doc(path, "Assessment Book").build(story)
    return path


def render_all(pkg: TeacherKnowledgePackage, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "lesson_plan": lesson_plan_pdf(pkg, out_dir / "LessonPlan.pdf"),
        "teacher_guide": teacher_guide_pdf(pkg, out_dir / "TeacherGuide.pdf"),
        "assessment_book": assessment_book_pdf(pkg, out_dir / "AssessmentBook.pdf"),
    }
