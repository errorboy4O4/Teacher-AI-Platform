"""Streamlit UI.

Deliberately calls ``run_pipeline`` in-process rather than through the HTTP API:
Streamlit Cloud gives one process, and running both a uvicorn server and the UI
inside it to make loopback calls would be theatre. The FastAPI gateway is the
real integration surface and is deployed separately; this UI exists so an
evaluator can upload a chapter and read the output in one place.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings                       # noqa: E402
from app.limits import UploadTooLarge, check_upload_size  # noqa: E402
from app.orchestrator.events import ProgressBus       # noqa: E402
from app.orchestrator.graph import run_pipeline       # noqa: E402
from app.orchestrator.state import TeachingPreferences  # noqa: E402

st.set_page_config(page_title="Teacher AI Platform", page_icon="📘", layout="wide")

PROFILES = {
    "I'm not sure (let the system decide)": "unknown",
    "Mostly text": "mostly_text",
    "Text with tables": "text_with_tables",
    "Text with diagrams / figures": "text_with_figures",
    "Text with equations": "text_with_equations",
    "Scanned PDF": "scanned",
}


def _run_in_thread(path: str, prefs: TeachingPreferences, profile: str, sink: queue.Queue):
    """Run the async pipeline in a worker thread, mirroring events into a Queue."""
    async def main():
        bus = ProgressBus("ui")

        async def pump():
            async for ev in bus.stream():
                sink.put(("event", ev))
        task = asyncio.create_task(pump())
        try:
            state = await run_pipeline(path, prefs=prefs, declared_profile=profile, bus=bus)
            sink.put(("done", state))
        except Exception as exc:  # noqa: BLE001
            sink.put(("error", exc))
        finally:
            await asyncio.sleep(0.05)
            task.cancel()

    asyncio.run(main())


# ---------------------------------------------------------------------------
st.title("📘 Teacher AI Platform")
st.caption("Upload a chapter — get a classroom-ready Teacher Knowledge Package.")

if settings.use_mock:
    st.warning(
        "**No LLM API key configured.** Running the deterministic mock provider: "
        "output will be structurally valid but the content is placeholder text. "
        "Set `LLM_API_KEY` to generate real materials.",
        icon="⚠️",
    )

with st.sidebar:
    st.header("Teaching context")
    st.caption("All optional — anything left blank is inferred from the document.")
    grade = st.text_input("Grade override", placeholder="e.g. Class 9")
    period_length = st.number_input("Period length (min)", 0, 120, 0, step=5,
                                    help="0 = let the planner decide")
    max_periods = st.number_input("Max periods available", 0, 20, 0,
                                  help="0 = no cap")
    style = st.selectbox("Teaching style", ["", "activity-first", "lecture-led",
                                            "inquiry-based", "discussion-heavy"])
    resources = st.select_slider("Classroom resources",
                                 ["low", "standard", "well_equipped"], "standard")
    board = st.selectbox("Curriculum board", ["generic", "CBSE", "ICSE", "State", "Common Core"])
    focus = st.text_area("Focus note for the planner", placeholder="e.g. weak on algebra")
    st.divider()
    st.caption(f"Model: `{'mock:deterministic' if settings.use_mock else settings.resolve_model('strong')}`")

uploaded = st.file_uploader("Chapter or lecture notes",
                            type=["pdf", "docx", "pptx", "txt", "md"],
                            help=f"Up to {settings.max_upload_mb} MB and "
                                 f"{settings.max_document_words:,} words - about one chapter.")
profile_label = st.selectbox("What does this document mostly contain?", list(PROFILES))
st.caption("This routes parsing effort — cheap parsers for plain text, "
           "heavier ones only when the layout needs it.")

if uploaded:
    try:
        check_upload_size(uploaded.size)
    except UploadTooLarge as exc:
        st.error(str(exc))
        uploaded = None

if uploaded and st.button("Generate Teacher Knowledge Package", type="primary"):
    tmp = Path("uploads"); tmp.mkdir(exist_ok=True)
    src = tmp / Path(uploaded.name).name   # the name is client-supplied
    src.write_bytes(uploaded.getbuffer())

    prefs = TeachingPreferences(
        grade_override=grade or None,
        period_length_minutes=int(period_length) or None,
        max_periods=int(max_periods) or None,
        teaching_style=style or None,
        resource_level=resources,
        curriculum_board=board,
        focus_note=focus or None,
    )

    sink: queue.Queue = queue.Queue()
    worker = threading.Thread(
        target=_run_in_thread,
        args=(str(src), prefs, PROFILES[profile_label], sink), daemon=True,
    )
    worker.start()

    bar = st.progress(0, text="Starting…")
    log_area = st.empty()
    lines: list[str] = []
    state = None
    while True:
        kind, payload = sink.get()
        if kind == "event":
            bar.progress(min(payload.progress, 100),
                         text=f"{payload.stage} — {payload.message}")
            if payload.kind in {"stage_end", "error"}:
                lines.append(f"{'✅' if payload.kind == 'stage_end' else '❌'} "
                             f"**{payload.stage}** — {payload.message}")
                log_area.markdown("\n\n".join(lines[-12:]))
        elif kind == "error":
            st.error(f"Pipeline failed: {payload}")
            break
        else:
            state = payload
            bar.progress(100, text="Complete")
            break
    st.session_state["state"] = state

state = st.session_state.get("state")
if state is not None:
    pkg = state.artifacts["package"]
    c, v = state.classification, state.validation

    st.success(f"**{c.subject} · {c.grade} · {c.topic}** — {state.plan.period_count} periods, "
               f"{state.plan.total_minutes} minutes")

    m = st.columns(5)
    m[0].metric("Concepts", len(state.knowledge.concepts))
    m[1].metric("Activities", len(state.activities.activities))
    m[2].metric("Assessment items", len(state.assessment.items))
    m[3].metric("Topical grounding", f"{v.topical_grounding_score:.2f}",
                help="Mean similarity of generated statements to the source text. "
                     "Measures topic overlap, not factual correctness.")
    m[4].metric("Validation", "PASS" if v.passed else "FAIL")

    tabs = st.tabs(["Plan", "Periods", "Activities", "Assessment", "Gaps",
                    "Validation", "Sources", "JSON"])

    with tabs[0]:
        st.markdown(f"**Why this sequence:** {state.plan.sequencing_rationale}")
        if state.plan.pacing_notes:
            st.info(state.plan.pacing_notes)
        for p in state.plan.periods:
            with st.expander(f"Period {p.period_number}: {p.title} "
                             f"({p.duration_minutes} min · {p.bloom_focus})"):
                st.write("**Objectives**"); st.write(p.objectives)
                st.write("**Concepts**"); st.write(", ".join(p.concepts_covered))
                st.caption(p.pedagogical_strategy or p.rationale)

    with tabs[1]:
        for content in state.classroom_content:
            with st.expander(f"Period {content.period_number}", expanded=False):
                st.markdown("**Entry ticket**"); st.write(content.entry_ticket)
                st.markdown("**Teacher script**"); st.write(content.teacher_script)
                st.markdown("**Blackboard notes**")
                st.code("\n".join(content.blackboard_notes))
                st.markdown("**Checkpoint questions**")
                for q in content.checkpoint_questions:
                    st.write(f"- {q.question}  \n  _expected:_ {q.expected_answer}")
                st.markdown("**Exit ticket**"); st.write(content.exit_ticket)
                st.markdown("**Homework**"); st.write(content.homework)
                st.markdown("**Mentor moment**"); st.info(content.mentor_moment)

    with tabs[2]:
        for a in state.activities.activities:
            with st.expander(f"P{a.period_number} · {a.title} ({a.kind}, {a.duration_minutes} min)"):
                st.write(f"**Grouping:** {a.grouping}")
                st.write(f"**Materials:** {', '.join(a.materials_needed)}")
                st.write("**Teacher instructions**"); st.write(a.teacher_instructions)
                st.write(f"**Student task:** {a.student_task}")
                st.write("**Success criteria**"); st.write(a.success_criteria)
                if a.low_resource_variant:
                    st.caption(f"Low-resource variant: {a.low_resource_variant}")

    with tabs[3]:
        a = state.assessment
        st.write(f"**{a.title}** — {a.total_marks} marks, {a.suggested_duration_minutes} min")
        for item in a.items:
            with st.expander(f"{item.item_id} · {item.item_type} · {item.marks} mark(s)"):
                st.write(item.question)
                if item.options:
                    for j, o in enumerate(item.options):
                        st.write(f"{chr(97 + j)}) {o}")
                st.success(f"Answer: {item.answer_key}")
                if item.solution_steps:
                    st.code(item.solution_steps)
                if item.rubric:
                    st.write("**Rubric**"); st.write(item.rubric)
        if a.formative_items:
            st.subheader("Formative checks")
            for item in a.formative_items:
                st.write(f"- **{item.question}** — _{item.answer_key}_")

    with tabs[4]:
        for g in state.gaps.gaps:
            icon = {"high": "🔴", "medium": "🟠", "low": "🟡"}.get(g.severity, "⚪")
            with st.expander(f"{icon} {g.misconception}"):
                st.write(f"**Why it forms:** {g.why_it_happens}")
                st.write(f"**Diagnostic:** {g.diagnostic_question}")
                st.write(f"**Correct response:** {g.diagnostic_answer}")
                st.write(f"**Remedy ({g.remediation_time_minutes} min):** {g.remedial_action}")

    with tabs[5]:
        st.metric("Topical grounding (mean similarity)", f"{v.topical_grounding_score:.3f}")
        st.caption("Topic overlap with the source, not a fact check: a wrong statement "
                   "written in the chapter's own vocabulary can still score high.")
        st.write("**Coverage**"); st.json(v.coverage)
        if v.issues:
            st.write("**Issues**")
            for i in v.issues:
                fn = {"error": st.error, "warning": st.warning}.get(i.severity, st.info)
                fn(f"[{i.check}] {i.message}" + (f"  ·  {i.location}" if i.location else ""))
        if v.flagged_claims:
            st.write("**Statements with low topical similarity** (review before classroom use)")
            st.dataframe(v.flagged_claims, use_container_width=True)

    with tabs[6]:
        st.caption("Every generated artifact records the source chunks that grounded it.")
        for key, cites in pkg.citations.items():
            with st.expander(f"{key} — {len(cites)} sources"):
                for c in cites:
                    st.write(f"`{c.chunk_id}` · **{c.section_title}** "
                             f"(p{c.page}) · relevance {c.relevance:.2f}")
                    st.caption(c.quote)

    with tabs[7]:
        blob = json.dumps(pkg.model_dump(mode="json"), indent=2, ensure_ascii=False)
        st.download_button("Download TeacherKnowledgePackage.json", blob,
                           "TeacherKnowledgePackage.json", "application/json",
                           type="primary")
        cols = st.columns(3)
        for col, (kind, path) in zip(cols, state.artifacts.get("pdfs", {}).items()):
            p = Path(path)
            if p.exists():
                col.download_button(f"⬇ {kind.replace('_', ' ').title()}",
                                    p.read_bytes(), p.name, "application/pdf")
        st.json(pkg.model_dump(mode="json"), expanded=False)
