"""Shared base model.

Every stage in the pipeline emits a Pydantic v2 model. Two consequences that
matter for the assessment:

1. The LLM is always asked for JSON that must validate against a real schema,
   so a malformed generation is a *caught* error, not silent corruption.
2. Stage 9 (Validation) can walk any package generically, because every node
   inherits the same base.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class TKPModel(BaseModel):
    """Base for all Teacher Knowledge Package models."""

    model_config = ConfigDict(
        extra="ignore",           # LLMs love adding keys; drop them rather than crash
        validate_assignment=True,
        populate_by_name=True,
        str_strip_whitespace=True,
    )
