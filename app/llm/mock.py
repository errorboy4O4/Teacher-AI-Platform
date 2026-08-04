"""Deterministic offline provider.

Purpose: the whole 10-stage pipeline must be runnable in CI and by a reviewer
who has not set an API key. The mock walks the *real* JSON schema of the target
Pydantic model and synthesises a structurally valid instance, seeding strings
with tokens lifted from the actual prompt so the output is traceable to its
input rather than being pure lorem ipsum.

It is emphatically NOT a quality substitute for a real model - the run manifest
records ``model="mock:deterministic"`` and the Streamlit UI shows a banner.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "have",
    "you", "your", "must", "json", "return", "output", "only", "each", "into",
    "document", "source", "text", "given", "based", "should", "will", "not",
}


def _salient_terms(text: str, limit: int = 12) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w in _STOP:
            continue
        freq[w] = freq.get(w, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ranked[:limit]] or ["concept"]


class MockProvider:
    """Schema-walking synthesiser."""

    def __init__(self) -> None:
        self._terms: list[str] = ["concept"]
        self._seed = 0

    # -- used by LLMClient.complete when no schema is supplied -----------
    def generate(self, *, system: str, user: str, tag: str = "") -> str:
        self._terms = _salient_terms(user + " " + system)
        return json.dumps({"result": f"[mock:{tag}] " + ", ".join(self._terms[:5])})

    # -- used by app.llm.structured --------------------------------------
    def synthesize(self, schema: dict[str, Any], context: str, tag: str = "") -> str:
        self._terms = _salient_terms(context)
        self._seed = int(hashlib.md5((tag + context[:400]).encode()).hexdigest()[:6], 16)
        defs = schema.get("$defs", {})
        return json.dumps(self._build(schema, defs, path=tag or "root"), ensure_ascii=False)

    # ------------------------------------------------------------------
    def _pick(self, path: str, offset: int = 0) -> str:
        idx = (self._seed + len(path) + offset) % len(self._terms)
        return self._terms[idx]

    def _resolve(self, node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            key = node["$ref"].split("/")[-1]
            return defs.get(key, {})
        for combiner in ("anyOf", "oneOf", "allOf"):
            if combiner in node:
                options = [o for o in node[combiner] if o.get("type") != "null"]
                if options:
                    merged = dict(node)
                    merged.pop(combiner)
                    merged.update(self._resolve(options[0], defs))
                    return merged
        return node

    def _build(self, node: dict[str, Any], defs: dict[str, Any], path: str) -> Any:
        node = self._resolve(node, defs)

        if "const" in node:
            return node["const"]
        if "enum" in node:
            return node["enum"][self._seed % len(node["enum"])]

        jtype = node.get("type")
        if jtype is None and "properties" in node:
            jtype = "object"

        if jtype == "object":
            props: dict[str, Any] = node.get("properties", {})
            out: dict[str, Any] = {}
            for name, sub in props.items():
                if sub.get("readOnly"):        # computed fields
                    continue
                out[name] = self._build(sub, defs, f"{path}.{name}")
            return out

        if jtype == "array":
            item_schema = node.get("items", {"type": "string"})
            n = max(int(node.get("minItems", 2)), 2)
            return [self._build(item_schema, defs, f"{path}[{i}]") for i in range(n)]

        if jtype == "integer":
            lo = node.get("minimum", node.get("ge", 1))
            hi = node.get("maximum", node.get("le", max(lo + 4, 5)))
            return int(lo + (self._seed % max(1, int(hi) - int(lo) + 1)))

        if jtype == "number":
            lo, hi = node.get("minimum", 0.0), node.get("maximum", 1.0)
            return round(lo + ((self._seed % 100) / 100.0) * (hi - lo), 3)

        if jtype == "boolean":
            return bool(self._seed % 2)

        if jtype == "null":
            return None

        # string
        desc = node.get("description", "")
        leaf = path.split(".")[-1].split("[")[0]
        term_a, term_b = self._pick(path), self._pick(path, 3)
        base = f"[mock] {leaf.replace('_', ' ')}: {term_a} / {term_b}"
        if desc:
            base += f" -- {desc[:80]}"
        return base
