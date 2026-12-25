"""Schema-constrained generation with a bounded self-repair loop.

Flow:
    1. Ask the model for JSON, embedding the Pydantic JSON Schema in the prompt.
    2. Strip fences, parse.
    3. Validate against the model.
    4. On failure, feed the validation errors back and retry (bounded).

This is the single choke point through which *all* generated content enters the
system, which is what makes Stage 9 meaningful: by the time validation runs,
schema conformance is already guaranteed, so the report can focus on the
interesting question (topical grounding) rather than on parse errors.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar
from json_repair import repair_json
from pydantic import BaseModel, ValidationError

from app.llm.client import LLMClient, LLMError

log = logging.getLogger("tkp.structured")

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

SCHEMA_PREAMBLE = """
Return ONLY a single JSON object. No prose, no markdown fences, no commentary.
It must validate against this JSON Schema:

{schema}
""".strip()


def extract_json(raw: str) -> dict[str, Any]:
    """Parse normal, fenced, double-encoded, and malformed JSON."""
    raw = (raw or "").strip()

    if not raw:
        raise ValueError("empty response")

    # A valid lesson may itself contain a fenced JSON code example.
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        match = _FENCE.search(raw)
        if match:
            raw = match.group(1).strip()
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start:end + 1]
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = json.loads(repair_json(raw))

    # Some providers return JSON encoded inside a string.
    if isinstance(parsed, str):
        try:
            parsed = json.loads(parsed)
        except json.JSONDecodeError:
            parsed = json.loads(repair_json(parsed))

    # Others wrap the one object in a list.
    if isinstance(parsed, list) and len(parsed) == 1:
        parsed = parsed[0]

    if not isinstance(parsed, dict):
        raise ValueError("model response is not a JSON object")

    return parsed


def compact_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Trim the schema so it does not dominate the prompt budget."""
    schema = model_cls.model_json_schema()
    schema.pop("title", None)

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            node.pop("default", None)
            return {k: strip(v) for k, v in node.items()}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    return strip(schema)


async def generate_structured(
    llm: LLMClient,
    model_cls: type[T],
    *,
    system: str,
    user: str,
    tag: str,
    tier: str = "fast",
    temperature: float | None = None,
    max_repairs: int = 2,
) -> T:
    schema = compact_schema(model_cls)
    schema_block = SCHEMA_PREAMBLE.format(schema=json.dumps(schema, ensure_ascii=False))
    full_user = f"{user}\n\n---\n{schema_block}"

    # Offline path: synthesise directly from the schema.
    mock = getattr(llm, "_mock", None)
    if mock is not None:
        raw = mock.synthesize(schema, context=user, tag=tag)
        llm.usage.calls += 1
        return model_cls.model_validate(extract_json(raw))

    errors: str | None = None
    for attempt in range(max_repairs + 1):
        prompt = full_user
        if errors:
            prompt = (
                f"{full_user}\n\n---\nYour previous reply was rejected by the "
                f"validator with these errors:\n{errors}\n"
                "Fix them and return corrected JSON only."
            )
        raw = await llm.complete(
            system=system, user=prompt, tier=tier,
            temperature=temperature, tag=f"{tag}#r{attempt}" if attempt else tag,
        )
        try:
            return model_cls.model_validate(extract_json(raw))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            errors = str(exc)[:1500]
            log.warning("structured repair %d/%d for tag=%s: %s",
                        attempt + 1, max_repairs, tag, errors[:200])

    raise LLMError(f"could not obtain schema-valid output for tag={tag!r}: {errors}")
