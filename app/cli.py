"""Command line entry point.

    python -m app.cli path/to/chapter.pdf --period-length 40 --out samples/

Prints stage progress to stderr as it runs; the same ProgressBus that feeds SSE.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
from pathlib import Path

from app.config import settings
from app.orchestrator.events import ProgressBus
from app.orchestrator.graph import run_pipeline
from app.orchestrator.state import TeachingPreferences


def _slug(text: str, fallback: str = "package") -> str:
    """Filesystem-safe slug. Subjects can contain '/', '&', accents, etc."""
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug[:60] or fallback


async def _drain(bus: ProgressBus) -> None:
    async for ev in bus.stream():
        bar = "#" * (ev.progress // 4)
        print(f"\r[{bar:<25}] {ev.progress:3d}%  {ev.stage:<24} {ev.message[:70]}",
              file=sys.stderr, flush=True)
        if ev.kind in {"stage_end", "error"}:
            print(file=sys.stderr)


async def _main(args: argparse.Namespace) -> int:
    prefs = TeachingPreferences(
        grade_override=args.grade,
        period_length_minutes=args.period_length,
        max_periods=args.max_periods,
        teaching_style=args.style,
        resource_level=args.resources,
        language=args.language,
        curriculum_board=args.board,
        focus_note=args.focus,
    )
    bus = ProgressBus("cli")
    drain = asyncio.create_task(_drain(bus))
    try:
        state = await run_pipeline(args.document, prefs=prefs,
                                   declared_profile=args.profile, bus=bus)
    except Exception as exc:  # noqa: BLE001
        print(f"\npipeline failed: {exc}", file=sys.stderr)
        return 1
    finally:
        await asyncio.sleep(0)
        drain.cancel()

    pkg = state.artifacts["package"]
    out = Path(args.out) if args.out else Path(state.artifacts["package_json"]).parent
    out.mkdir(parents=True, exist_ok=True)
    # Subjects legitimately contain slashes and punctuation ("Social Science /
    # History"), so the auto-generated filename must be slugified rather than
    # string-substituted, or it silently becomes a nested path.
    name = args.name or f"{_slug(state.classification.subject)}_tkp.json"
    target = out / Path(name).name
    target.write_text(json.dumps(pkg.model_dump(mode="json"), indent=2, ensure_ascii=False),
                      encoding="utf-8")

    v = state.validation
    print(f"\n{'=' * 72}")
    print(f"  {state.classification.subject} / {state.classification.grade} / "
          f"{state.classification.topic}")
    print(f"  periods={state.plan.period_count}  "
          f"concepts={len(state.knowledge.concepts)}  "
          f"activities={len(state.activities.activities)}  "
          f"items={len(state.assessment.items)}  gaps={len(state.gaps.gaps)}")
    print(f"  validation: {'PASS' if v.passed else 'FAIL'}  "
          f"topical_grounding={v.topical_grounding_score:.3f}  "
          f"errors={v.error_count} warnings={v.warning_count}")
    cost = state.manifest.estimated_cost_usd
    print(f"  time={state.manifest.total_seconds}s  "
          f"cost={'not computed (set LLM_PRICE_IN/OUT)' if cost is None else f'${cost:.4f}'}  "
          f"model={state.manifest.model}")
    print(f"  package -> {target}")
    for kind, path in state.artifacts.get("pdfs", {}).items():
        print(f"  {kind:<16} -> {path}")
    print("=" * 72)
    return 0 if v.passed else 2


def main() -> int:
    p = argparse.ArgumentParser(description="Generate a Teacher Knowledge Package.")
    p.add_argument("document", help="PDF / DOCX / PPTX / TXT / MD")
    p.add_argument("--profile", default="unknown",
                   choices=["unknown", "mostly_text", "text_with_tables",
                            "text_with_figures", "text_with_equations", "scanned"])
    p.add_argument("--grade", help="override the detected grade, e.g. 'Class 9'")
    p.add_argument("--period-length", type=int, help="minutes per period")
    p.add_argument("--max-periods", type=int)
    p.add_argument("--style", help="e.g. 'activity-first'")
    p.add_argument("--resources", default="standard",
                   choices=["low", "standard", "well_equipped"])
    p.add_argument("--language", default="en")
    p.add_argument("--board", default="generic")
    p.add_argument("--focus", help="free-text note for the planner")
    p.add_argument("--out", help="directory for the JSON package")
    p.add_argument("--name", help="filename for the JSON package")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)-7s %(name)s | %(message)s",
    )
    return asyncio.run(_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
