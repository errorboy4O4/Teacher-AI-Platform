"""Generate the NCERT-style test fixture PDF used by test_parsing.py.

Run once:  python scripts/generate_test_pdf.py
Creates:   tests/fixtures/ncert_style_chapter.pdf
Requires:  reportlab (pip install reportlab)
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table as RLTable, TableStyle,
)

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ncert_style_chapter.pdf"


def main() -> None:
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=16, spaceAfter=10)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=13, spaceAfter=8)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14, spaceAfter=6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                            leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm)
    story = []

    story.append(Paragraph("11.1 Force - A Push or a Pull", h1))
    story.append(Paragraph(
        "We often say that a force is a push or a pull acting upon an object. "
        "When you push a door to open it, or pull a drawer out of a table, you are applying force. "
        "A force can change the state of motion of an object. If an object is at rest, a force can "
        "make it move; if it is moving, a force can change its speed or its direction of motion.", body))
    story.append(Paragraph(
        "Forces are due to an interaction between two objects. In a game of tug of war, "
        "both teams pull the rope in opposite directions. The rope moves towards the team that applies "
        "a larger force. This shows that force has both magnitude and direction.", body))

    story.append(Paragraph("11.2 Types of Forces", h1))
    story.append(Paragraph(
        "Broadly, forces are of two kinds: contact forces and non-contact forces. "
        "Contact forces act only when two objects are physically touching each other. Muscular force "
        "and friction are examples of contact forces.", body))

    story.append(Paragraph("11.2.1 Muscular Force", h2))
    story.append(Paragraph(
        "The force resulting from the action of muscles is called muscular force. "
        "Animals use muscular force to carry out their physical activities. We use it to lift buckets, "
        "pedal bicycles and push carts.", body))

    story.append(Paragraph("11.2.2 Friction", h2))
    story.append(Paragraph(
        "The force that opposes the relative motion between two surfaces in contact "
        "is called friction. Friction acts in the direction opposite to the motion of the object. "
        "It is because of friction that a rolling ball eventually comes to rest.", body))

    story.append(Paragraph("11.3 Non-contact Forces", h1))
    story.append(Paragraph(
        "Some forces can act on an object without touching it. The force exerted by a "
        "magnet on a piece of iron is a non-contact force. Similarly, electrostatic force and the "
        "gravitational force of the Earth act from a distance.", body))

    story.append(Paragraph("Activity 11.1", h2))
    story.append(Paragraph(
        "Take a plastic comb and rub it on dry hair. Bring it near small pieces of paper. "
        "Observe what happens. The comb attracts the paper pieces because it has acquired an electric "
        "charge. This is an example of electrostatic force.", body))

    story.append(Paragraph("Table 11.1 Comparing forces", h2))
    tbl = RLTable([
        ["Force", "Contact?", "Example"],
        ["Muscular", "Yes", "Lifting a bucket"],
        ["Friction", "Yes", "Ball stopping"],
        ["Magnetic", "No", "Magnet and iron"],
        ["Gravitational", "No", "Falling apple"],
    ])
    tbl.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 12))

    story.append(Paragraph("WHAT YOU HAVE LEARNT", h1))
    story.append(Paragraph(
        "Force is a push or a pull on an object. Forces can change the state of motion. "
        "Contact forces need physical contact; non-contact forces act from a distance. Friction opposes "
        "motion between surfaces in contact.", body))

    story.append(Paragraph("Exercises", h1))
    story.append(Paragraph(
        "1. Give two examples each of situations in which you push or pull to change "
        "the state of motion of objects. 2. Name the forces acting on a plastic bucket containing water "
        "held above the ground level. 3. Why does a ball rolling on the ground stop after some time?", body))

    doc.build(story)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()